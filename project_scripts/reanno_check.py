#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""② 龟裂重标小样本验证：先花 1~2 小时判断"旧 GT 是否偏松"，再决定要不要重标。

三个子命令（都在项目根目录执行，Windows 本机）:
  prepare  : 从验证集挑 N 张龟裂图 -> reanno_crazing/images/ + labels_orig/（不预填旧框，避免锚定）
  annotate : OpenCV 交互标注，只标 crazing 框，保存为 YOLO txt 到 labels_new/
  compare  : 逐框对比 labels_new 与 labels_orig 的 IoU / 面积比 / 偏移，给出结论

判读规则（compare 自动输出）:
  - IoU 中位 >= 0.85              -> 标注稳定、旧框不松，重标收益有限
  - IoU 中位 < 0.85 且新/旧面积比 <= 0.82 -> 旧框偏松，重标可提升 AP75/AP90（需 train+val+test 一起重标）
  - IoU 中位 < 0.85 且面积比 ~1    -> 龟裂边界本身有歧义，重标收益有限

示例:
  D:/Aicbl/envs/CV_Project/python.exe project_scripts/reanno_check.py prepare --n 20
  D:/Aicbl/envs/CV_Project/python.exe project_scripts/reanno_check.py annotate
  D:/Aicbl/envs/CV_Project/python.exe project_scripts/reanno_check.py compare
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLIT_CSV = ROOT / "data/split.csv"
IMAGES_DIR = ROOT / "datasets/NEU-DET/raw/NEU-DET/IMAGES"
LABELS_DIR = ROOT / "datasets/NEU-DET/processed/yolo/labels_all"
WORK_DIR = ROOT / "reanno_crazing"
CRAZING = 0
CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


# ---------------------------------------------------------------- 基础工具
def read_yolo(path):
    """返回 [(cls, cx, cy, w, h)]，坐标归一化。"""
    out = []
    p = Path(path)
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        out.append((int(float(parts[0])), *map(float, parts[1:5])))
    return out


def write_yolo(path, boxes_px, w, h):
    """boxes_px: [[x1,y1,x2,y2], ...]，只写 crazing 类。"""
    lines = []
    for x1, y1, x2, y2 in boxes_px:
        cx = (x1 + x2) / 2 / w
        cy = (y1 + y2) / 2 / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        lines.append(f"{CRAZING} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def yolo_to_px(entries, cls, w, h):
    out = []
    for c, cx, cy, bw, bh in entries:
        if cls is not None and c != cls:
            continue
        out.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_meta():
    f = WORK_DIR / "meta.json"
    if not f.is_file():
        sys.exit(f"缺少 {f}，请先执行 prepare")
    return json.loads(f.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- prepare
def cmd_prepare(args):
    rows = list(csv.DictReader(open(SPLIT_CSV, encoding="utf-8-sig")))
    stems = [r["stem"] for r in rows if r["subset"] == args.split and r["filename_class"] == "crazing"]
    if args.stems:
        stems = [s.strip() for s in args.stems.split(",") if s.strip()]
    elif args.n and args.n < len(stems):
        # 等间隔抽样，覆盖不同图，避免只取前 N 张（前 N 张偏简单/固定）
        idx = np.linspace(0, len(stems) - 1, args.n).round().astype(int)
        stems = [stems[i] for i in sorted(set(idx))]
    (WORK_DIR / "images").mkdir(parents=True, exist_ok=True)
    (WORK_DIR / "labels_orig").mkdir(parents=True, exist_ok=True)
    (WORK_DIR / "labels_new").mkdir(parents=True, exist_ok=True)

    meta = []
    for stem in stems:
        src_img = IMAGES_DIR / f"{stem}.jpg"
        if not src_img.is_file():
            print(f"[skip] 找不到图片 {src_img}")
            continue
        im = cv2.imread(str(src_img))
        h, w = im.shape[:2]
        dst_img = WORK_DIR / "images" / f"{stem}.jpg"
        if not dst_img.is_file():
            shutil.copyfile(src_img, dst_img)
        src_lab = LABELS_DIR / f"{stem}.txt"
        dst_lab = WORK_DIR / "labels_orig" / f"{stem}.txt"
        shutil.copyfile(src_lab, dst_lab)
        orig = yolo_to_px(read_yolo(src_lab), CRAZING, w, h)
        meta.append({"stem": stem, "w": w, "h": h, "n_orig": len(orig)})

    (WORK_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"准备完成: {len(meta)} 张 -> {WORK_DIR}/images/  (原标签在 labels_orig/)")
    print("每张原 GT 龟裂框数:", {m["stem"]: m["n_orig"] for m in meta})
    print("\n下一步: 执行 annotate 开始标注（不要先看 labels_orig 里的旧框）")


# ---------------------------------------------------------------- annotate
def cmd_annotate(args):
    meta = load_meta()
    missing = [m for m in meta if not (WORK_DIR / "labels_new" / f"{m['stem']}.txt").is_file()]
    todo = missing if args.resume else meta
    if not todo:
        print("所有图片都已标注完成，直接执行 compare")
        return
    if args.resume:
        print(f"从第 {len(meta) - len(missing) + 1} 张继续，剩余 {len(missing)} 张")

    SCALE = args.scale
    for m in todo:
        stem, w, h = m["stem"], m["w"], m["h"]
        img = cv2.imread(str(WORK_DIR / "images" / f"{stem}.jpg"))
        if img is None:
            print(f"[skip] 读不到 {stem}")
            continue
        orig = yolo_to_px(read_yolo(WORK_DIR / "labels_orig" / f"{stem}.txt"), CRAZING, w, h)
        boxes = []          # px 坐标
        drag = {"on": False, "p0": None, "p1": None}
        show_orig = {"on": False}
        undo_stack = []

        def to_img(x, y):
            return min(max(x / SCALE, 0), w), min(max(y / SCALE, 0), h)

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                drag.update(on=True, p0=to_img(x, y), p1=to_img(x, y))
            elif event == cv2.EVENT_MOUSEMOVE and drag["on"]:
                drag["p1"] = to_img(x, y)
            elif event == cv2.EVENT_LBUTTONUP and drag["on"]:
                drag["on"] = False
                x1, y1 = drag["p0"]
                x2, y2 = drag["p1"]
                x1, x2 = sorted((x1, x2))
                y1, y2 = sorted((y1, y2))
                if x2 - x1 >= 3 and y2 - y1 >= 3:
                    boxes.append([x1, y1, x2, y2])
            elif event == cv2.EVENT_RBUTTONDOWN:
                px, py = to_img(x, y)
                hit = [i for i, b in enumerate(boxes) if b[0] <= px <= b[2] and b[1] <= py <= b[3]]
                if hit:
                    boxes.pop(hit[-1])

        win = f"reanno 1-{len(todo)}  {stem}"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, on_mouse)
        action = "next"
        while True:
            canvas = cv2.resize(img, (w * SCALE, h * SCALE), interpolation=cv2.INTER_LINEAR)
            if show_orig["on"]:
                for b in orig:
                    cv2.rectangle(canvas, (int(b[0] * SCALE), int(b[1] * SCALE)),
                                  (int(b[2] * SCALE), int(b[3] * SCALE)), (0, 0, 255), 1)
            for i, b in enumerate(boxes):
                cv2.rectangle(canvas, (int(b[0] * SCALE), int(b[1] * SCALE)),
                              (int(b[2] * SCALE), int(b[3] * SCALE)), (0, 255, 0), 2)
                cv2.putText(canvas, str(i + 1), (int(b[0] * SCALE) + 2, int(b[1] * SCALE) + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
            if drag["on"]:
                p0, p1 = drag["p0"], drag["p1"]
                cv2.rectangle(canvas, (int(p0[0] * SCALE), int(p0[1] * SCALE)),
                              (int(p1[0] * SCALE), int(p1[1] * SCALE)), (255, 255, 0), 1)
            cv2.putText(canvas, "L-drag: add   R-click: del   s: save+next   n: skip   u: undo   o: show old   q: quit",
                        (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, "L-drag: add   R-click: del   s: save+next   n: skip   u: undo   o: show old   q: quit",
                        (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"{stem}   boxes: {len(boxes)}   old-GT: {'ON' if show_orig['on'] else 'off'}",
                        (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(win, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("s"):
                write_yolo(WORK_DIR / "labels_new" / f"{stem}.txt", boxes, w, h)
                action = "next"
                break
            if key == ord("n"):
                action = "next"
                break
            if key == ord("u") and boxes:
                boxes.pop()
            if key == ord("o"):
                show_orig["on"] = not show_orig["on"]
            if key == ord("q"):
                action = "quit"
                break
        cv2.destroyWindow(win)
        if action == "quit":
            print("已退出（未保存的当前图请重新标注）")
            return

    done = len([m for m in meta if (WORK_DIR / "labels_new" / f"{m['stem']}.txt").is_file()])
    print(f"标注结束：{done}/{len(meta)} 张已保存 -> {WORK_DIR}/labels_new/")
    if done:
        print("下一步: 执行 compare 查看对比结论")


# ---------------------------------------------------------------- compare
def cmd_compare(args):
    meta = load_meta()
    rows = []
    per_img = []
    missing = []
    for m in meta:
        stem, w, h = m["stem"], m["w"], m["h"]
        new_file = WORK_DIR / "labels_new" / f"{stem}.txt"
        if not new_file.is_file():
            missing.append(stem)
            continue
        orig = yolo_to_px(read_yolo(WORK_DIR / "labels_orig" / f"{stem}.txt"), CRAZING, w, h)
        new = yolo_to_px(read_yolo(new_file), None, w, h)  # 新标注全部视为 crazing
        # 贪心 1-1 匹配（IoU 降序）
        pairs = sorted(((iou(o, n), i, j) for i, o in enumerate(orig) for j, n in enumerate(new)),
                       key=lambda t: -t[0])
        used_o, used_n = set(), set()
        ious = []
        for v, i, j in pairs:
            if i in used_o or j in used_n:
                continue
            used_o.add(i)
            used_n.add(j)
            o, n = orig[i], new[j]
            ao = max(1e-6, (o[2] - o[0]) * (o[3] - o[1]))
            an = max(1e-6, (n[2] - n[0]) * (n[3] - n[1]))
            dx = (n[0] + n[2]) / 2 - (o[0] + o[2]) / 2
            dy = (n[1] + n[3]) / 2 - (o[1] + o[3]) / 2
            rows.append(dict(stem=stem, orig_idx=i + 1, iou=round(v, 3),
                             area_ratio=round(an / ao, 3),
                             shift_px=round(float(np.hypot(dx, dy)), 1),
                             orig_w=round(o[2] - o[0], 1), orig_h=round(o[3] - o[1], 1),
                             new_w=round(n[2] - n[0], 1), new_h=round(n[3] - n[1], 1)))
            ious.append(v)
        # 未匹配的旧框
        for i, o in enumerate(orig):
            if i not in used_o:
                rows.append(dict(stem=stem, orig_idx=i + 1, iou=0.0, area_ratio=0.0, shift_px=-1,
                                 orig_w=round(o[2] - o[0], 1), orig_h=round(o[3] - o[1], 1),
                                 new_w=0.0, new_h=0.0))
                ious.append(0.0)
        per_img.append(dict(stem=stem, n_orig=len(orig), n_new=len(new),
                            n_matched=len(used_o), n_new_extra=len(new) - len(used_n),
                            iou_med=round(float(np.median(ious)), 3) if ious else 0.0))

    if not rows:
        sys.exit("没有可比较的新标注，请先执行 annotate")

    out_dir = WORK_DIR / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_box.csv", "w", encoding="utf-8-sig", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)

    ious = np.array([r["iou"] for r in rows])
    ratios = np.array([r["area_ratio"] for r in rows if r["area_ratio"] > 0])
    shifts = np.array([r["shift_px"] for r in rows if r["shift_px"] >= 0])
    med_iou = float(np.median(ious))
    med_ratio = float(np.median(ratios)) if len(ratios) else 0.0
    n = len(rows)
    ge85 = float((ious >= 0.85).mean() * 100)
    mid = float(((ious >= 0.5) & (ious < 0.85)).mean() * 100)
    low = float((ious < 0.5).mean() * 100)

    if med_iou >= 0.85:
        verdict = ("标注稳定：两次独立标注高度一致（IoU 中位 %.2f），旧框并不松，"
                   "重标对 AP75/AP90 的提升有限，不建议投入。" % med_iou)
    elif med_ratio <= 0.82:
        verdict = ("旧框偏松：新框面积中位只有旧框的 %.0f%%，且 IoU 中位 %.2f < 0.85。"
                   "重标可提升 AP75/AP90，但必须 train(689 框)+val(71)+test(69) 一起重标，"
                   "旧报告数字将不可比。" % (med_ratio * 100, med_iou))
    elif med_ratio <= 1.25:
        verdict = ("边界歧义：新框与旧框大小相近（面积比 %.2f）但位置/形状不一致（IoU 中位 %.2f）。"
                   "属于龟裂弥散纹理的固有主观性，重标收益有限，优先做 ①③。" % (med_ratio, med_iou))
    else:
        verdict = ("新框反而更大（面积比 %.2f），请检查标注尺度（是否标了整片区域）或换人重标。" % med_ratio)

    lines = []
    lines.append("# 龟裂重标小样本对比（②）\n")
    lines.append(f"- 参与图片：{len(per_img)} 张（缺标注 {len(missing)} 张）；旧 GT 龟裂框 {n} 个，匹配 {int((ious > 0).sum())} 个")
    lines.append(f"- IoU：中位 **{med_iou:.2f}**，≥0.85 占 {ge85:.0f}%，0.50~0.85 占 {mid:.0f}%，<0.50 占 {low:.0f}%")
    lines.append(f"- 新/旧面积比：中位 **{med_ratio:.2f}**；中心偏移中位 {float(np.median(shifts)) if len(shifts) else 0:.1f} px（图 200px）")
    lines.append(f"\n**结论：{verdict}**\n")
    lines.append("## 逐图\n")
    lines.append("| 图 | 旧框 | 新框 | 匹配 | 新多出 | 图中位IoU |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for p in per_img:
        lines.append(f"| {p['stem']} | {p['n_orig']} | {p['n_new']} | {p['n_matched']} | {p['n_new_extra']} | {p['iou_med']:.2f} |")
    lines.append("\n## 逐框（前 60 行）\n")
    lines.append("| 图 | 旧框# | IoU | 面积比(新/旧) | 中心偏移px | 旧w×h | 新w×h |")
    lines.append("|---|---:|---:|---:|---:|---|---|")
    for r in rows[:60]:
        lines.append(f"| {r['stem']} | {r['orig_idx']} | {r['iou']:.2f} | {r['area_ratio']:.2f} | {r['shift_px']:.1f} | "
                     f"{r['orig_w']:.0f}×{r['orig_h']:.0f} | {r['new_w']:.0f}×{r['new_h']:.0f} |")
    lines.append("\n- 判读：IoU 高且面积比≈1 → 标注稳定；面积比明显<1 → 旧框偏松；面积比≈1 但 IoU 中等 → 边界歧义。")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 叠加图：红=旧 GT，绿=新标注
    for m in meta:
        stem = m["stem"]
        if stem in missing:
            continue
        img = cv2.imread(str(WORK_DIR / "images" / f"{stem}.jpg"))
        if img is None:
            continue
        orig = yolo_to_px(read_yolo(WORK_DIR / "labels_orig" / f"{stem}.txt"), CRAZING, m["w"], m["h"])
        new = yolo_to_px(read_yolo(WORK_DIR / "labels_new" / f"{stem}.txt"), None, m["w"], m["h"])
        vis = cv2.resize(img, (m["w"] * 2, m["h"] * 2), interpolation=cv2.INTER_LINEAR)
        for b in orig:
            cv2.rectangle(vis, (int(b[0] * 2), int(b[1] * 2)), (int(b[2] * 2), int(b[3] * 2)), (0, 0, 255), 1)
        for b in new:
            cv2.rectangle(vis, (int(b[0] * 2), int(b[1] * 2)), (int(b[2] * 2), int(b[3] * 2)), (0, 255, 0), 2)
        cv2.imwrite(str(out_dir / f"{stem}_cmp.jpg"), vis)

    print("\n".join(lines[:8]))
    print(f"\n报告: {out_dir}/report.md\n逐框表: {out_dir}/per_box.csv\n叠加图(红=旧GT, 绿=新标注): {out_dir}/*_cmp.jpg")


def main():
    ap = argparse.ArgumentParser(description="龟裂重标小样本验证 (②)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="挑选验证集龟裂图并拷贝到工作目录")
    p.add_argument("--n", type=int, default=20, help="挑几张（默认 20，等间隔抽样）")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--stems", default=None, help="指定图名，逗号分隔（覆盖 --n）")
    p.set_defaults(func=cmd_prepare)

    a = sub.add_parser("annotate", help="OpenCV 交互标注")
    a.add_argument("--scale", type=int, default=3, help="显示放大倍数（默认 3 → 600×600）")
    a.add_argument("--resume", action="store_true", help="跳过已保存的图，从第一张未标注的继续")
    a.set_defaults(func=cmd_annotate)

    c = sub.add_parser("compare", help="对比新旧标注并给结论")
    c.set_defaults(func=cmd_compare)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
