"""仅在魔搭运行。检查 NEU-DET 原图和 VOC 框，生成独立的 8:1:1 数据集。"""

import csv
import hashlib
import json
import os
import random
import statistics
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT / "datasets/NEU-DET/raw/NEU-DET"
DATA = ROOT / "datasets/neu_x811"
SEED = 42
NAMES = ("crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches")
SIZES = {"train": 240, "val": 30, "test": 30}


def require_cloud():
    if os.name != "posix" or not any(
        Path(p).resolve() in ROOT.parents for p in ("/mnt/workspace", "/workspace")
    ):
        raise SystemExit("仅在魔搭的 /mnt/workspace 或 /workspace 项目目录中执行。")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_boxes(xml, size):
    """沿用原工程的 VOC 边界坐标约定。只去掉同图、同类、同坐标的重复框。"""
    root = ET.parse(xml).getroot()
    w, h = size
    declared = tuple(int(root.findtext("size/" + k)) for k in ("width", "height"))
    check(declared == size, f"{xml.name} 标注尺寸与原图不一致")
    rows, removed = [], []
    for obj in root.findall("object"):
        name = obj.findtext("name", "").strip()
        check(name in NAMES, f"{xml.name} 未知类别 {name}")
        x1, y1, x2, y2 = (float(obj.findtext("bndbox/" + k))
                          for k in ("xmin", "ymin", "xmax", "ymax"))
        check(0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h, f"{xml.name} 框坐标错误")
        row = (NAMES.index(name), (x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h)
        if row in rows:
            removed.append(xml.stem)
        else:
            rows.append(row)
    check(rows, f"{xml.name} 缺少目标框")
    return rows, removed


def split(items):
    """每类从旧验证集和测试集各取 30 张，避免旧训练图进入新的评估集。"""
    pools = {key: set((HERE / f"previous_{key}.txt").read_text().splitlines())
             for key in ("val", "test")}
    check(not pools["val"] & pools["test"], "原验证、测试名单有交叉")
    for pool in pools.values():
        check(len(pool) == 270 and pool <= items.keys(), "原始文件名与历史名单不一致")

    groups = defaultdict(list)
    for stem, item in items.items():
        groups[item["pixels"]].append(stem)
    duplicated = [sorted(names) for names in groups.values() if len(names) > 1]
    only_train = {stem for names in duplicated for stem in names}
    rng = random.Random(SEED)
    assignment = dict.fromkeys(items, "train")
    for name in NAMES:
        members = {s for s in items if items[s]["category"] == name}
        check(len(members) == 300, f"{name} 文件名分组数量异常")
        for subset, pool in pools.items():
            candidates = sorted((members & pool) - only_train)
            check(len(candidates) >= SIZES[subset], f"{name} 可用于 {subset} 的独立图片不足")
            for s in rng.sample(candidates, SIZES[subset]):
                assignment[s] = subset
        check(Counter(assignment[s] for s in members) == SIZES, f"{name} 划分失败")
    for names in groups.values():
        check(len({assignment[s] for s in names}) == 1, "相同图片跨集合")
    return assignment, duplicated


def prepare():
    require_cloud()
    from PIL import Image, ImageStat

    images = {p.stem: p for p in (RAW / "IMAGES").glob("*.jpg")}
    xmls = {p.stem: p for p in (RAW / "ANNOTATIONS").glob("*.xml")}
    check(len(images) == 1800 and images.keys() == xmls.keys(), "应有 1800 对同名 JPG 与 XML")
    items, removed = {}, []
    for stem in sorted(images):
        with Image.open(images[stem]) as source:
            gray = source.convert("L")
        check(gray.size == (200, 200), f"{stem} 图片尺寸异常")
        rows, redundant = read_boxes(xmls[stem], gray.size)
        removed.extend(redundant)
        items[stem] = dict(category=stem.rsplit("_", 1)[0], boxes=rows,
                           pixels=hashlib.sha256(gray.tobytes()).hexdigest(),
                           brightness=round(ImageStat.Stat(gray).mean[0], 2))

    assignment, duplicates = split(items)
    report = {
        "seed": SEED, "input_images": len(items), "unique_grayscale_images": len(set(
            item["pixels"] for item in items.values())),
        "duplicate_images_kept_in_train": duplicates, "removed_box_rows": removed,
        "boxes_before": sum(len(i["boxes"]) for i in items.values()) + len(removed),
        "boxes_after": sum(len(i["boxes"]) for i in items.values()),
    }
    for subset in SIZES:
        members = [i for s, i in items.items() if assignment[s] == subset]
        report[subset] = {
            "images": len(members), "filename_classes": dict(Counter(i["category"] for i in members)),
            "box_classes": dict(Counter(NAMES[b[0]] for i in members for b in i["boxes"])),
        }
    # 仅用训练集分析亮度与目标尺寸。AutoAnchor 在训练时按实际输入尺寸检查。
    train = [i for s, i in items.items() if assignment[s] == "train"]
    levels = [i["brightness"] for i in train]
    report["train_brightness_min_median_max"] = [min(levels), statistics.median(levels), max(levels)]
    report["train_box_medians_px"] = {}
    for idx, name in enumerate(NAMES):
        boxes = [b for i in train for b in i["boxes"] if b[0] == idx]
        report["train_box_medians_px"][name] = [
            round(statistics.median(b[j] * 200 for b in boxes), 2) for j in (3, 4)]

    # 先写入临时目录。中断不会留下看似可用的不完整划分，原图与 XML 始终只读。
    with tempfile.TemporaryDirectory(dir=DATA.parent, prefix="x811_build_") as tmp:
        out = Path(tmp) / "ready"
        for subset in SIZES:
            for kind in ("images", "labels"):
                (out / kind / subset).mkdir(parents=True)
        with (out / "split.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["stem", "subset", "filename_class", "boxes", "gray_mean",
                             "pixel_sha256", "label_sha256"])
            for stem, item in items.items():
                subset = assignment[stem]
                with Image.open(images[stem]) as source:
                    source.convert("L").save(out / "images" / subset / f"{stem}.png")
                lines = [f"{idx} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n"
                         for idx, x, y, w, h in item["boxes"]]
                labels = "".join(lines).encode("ascii")
                (out / "labels" / subset / f"{stem}.txt").write_bytes(labels)
                writer.writerow([stem, subset, item["category"], len(item["boxes"]),
                                 item["brightness"], item["pixels"], hashlib.sha256(labels).hexdigest()])
        report["split_sha256"] = hashlib.sha256((out / "split.csv").read_bytes()).hexdigest()
        (out / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / "data.yaml").write_text(
            json.dumps(dict(path=str(DATA), train="images/train", val="images/val",
                            test="images/test", nc=len(NAMES), names=NAMES), indent=2),
            encoding="utf-8")
        # 从训练集每类抽取两张图及其原始 XML，方便按课程要求在标注工具中复核。
        with ZipFile(out / "annotation_review.zip", "w", ZIP_DEFLATED) as z:
            z.writestr("classes.txt", "\n".join(NAMES) + "\n")
            for category in NAMES:
                examples = [s for s, i in items.items()
                            if i["category"] == category and assignment[s] == "train"]
                for stem in examples[:2]:
                    z.write(images[stem], f"images/{stem}.jpg")
                    z.write(xmls[stem], f"annotations/{stem}.xml")
        verify(out)
        check(not DATA.exists(), f"{DATA} 已存在，若要替换源标注请在新实验目录中重建")
        out.rename(DATA)
    return report


def verify(folder=DATA):
    """新训练和续训都必须使用同一份完整、无跨集合副本的清单。"""
    require_cloud()
    from PIL import Image
    report = json.loads((folder / "audit.json").read_text())
    digest = hashlib.sha256((folder / "split.csv").read_bytes()).hexdigest()
    check(digest == report["split_sha256"], "划分文件被修改")
    config = json.loads((folder / "data.yaml").read_text())
    check(config["path"] == str(DATA) and config["names"] == list(NAMES), "数据集路径或类别已改变")
    with (folder / "split.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == len({r["stem"] for r in rows}) == 1800, "清单有缺失或重复")
    seen = set()
    for section, n in SIZES.items():
        subset = [r for r in rows if r["subset"] == section]
        stems = {r["stem"] for r in subset}
        hashes = {r["pixel_sha256"] for r in subset}
        check(not hashes & seen, "清单存在跨集合重复图片")
        seen.update(hashes)
        check(Counter(r["filename_class"] for r in subset) == dict.fromkeys(NAMES, n),
              f"{section} 类别不均衡")
        for kind, suffix in (("images", ".png"), ("labels", ".txt")):
            actual = {p.name for p in (folder / kind / section).iterdir() if p.is_file()}
            check(actual == {s + suffix for s in stems}, f"{section} 的 {kind} 与清单不一致")
        for row in subset:
            stem = row["stem"]
            with Image.open(folder / "images" / section / f"{stem}.png") as im:
                check(hashlib.sha256(im.tobytes()).hexdigest() == row["pixel_sha256"],
                      f"{stem} 图片像素发生变化")
            content = (folder / "labels" / section / f"{stem}.txt").read_bytes()
            check(hashlib.sha256(content).hexdigest() == row["label_sha256"],
                  f"{stem} 标签内容发生变化")
    print("划分核验通过", {s: report[s]["images"] for s in SIZES}, "有效框", report["boxes_after"])
    return report


if __name__ == "__main__":
    require_cloud()
    print(json.dumps(verify() if DATA.exists() else prepare(), indent=2))
