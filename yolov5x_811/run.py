"""在魔搭 CPU 或 GPU 上训练和评估六类 YOLOv5x。用 start.sh 进入配套环境。"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

from prepare import DATA, HERE, NAMES, ROOT, SEED, check, prepare, require_cloud, verify


YOLO = ROOT / "yolov5"
WEIGHTS = ROOT / "weights/yolov5x.pt"
CFG = YOLO / "models/yolov5x.yaml"
HYP = HERE / "hyp.neu.yaml"


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def ensure_pretrained():
    """只接受官方 v7.0 的 X 检测权重。不会自动改用小模型或随机初始化。"""
    expected_size = 174114333
    if not WEIGHTS.exists():
        import requests
        WEIGHTS.parent.mkdir(exist_ok=True)
        partial = WEIGHTS.with_suffix(".part")
        for url in (
            "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5x.pt",
            "https://api.github.com/repos/ultralytics/yolov5/releases/assets/85490278",
        ):
            try:
                print("正在获取官方 yolov5x.pt", url)
                with requests.get(url, stream=True, timeout=(15, 60),
                                  headers={"Accept": "application/octet-stream"}) as response:
                    response.raise_for_status()
                    with partial.open("wb") as f:
                        for block in response.iter_content(1024 * 1024):
                            f.write(block)
                if partial.stat().st_size == expected_size:
                    partial.replace(WEIGHTS)
                    break
            except requests.RequestException as exc:
                print("下载失败", type(exc).__name__)
    check(WEIGHTS.is_file() and WEIGHTS.stat().st_size == expected_size,
          f"缺少完整权重。请上传 Ultralytics v7.0 的 yolov5x.pt 至 {WEIGHTS}")
    with ZipFile(WEIGHTS) as z:
        check(z.testzip() is None, "权重压缩内容不完整")
    digest = hashlib.sha256()
    with WEIGHTS.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(part)
    known = HERE / "yolov5x.sha256"
    if known.exists():
        check(digest.hexdigest() == known.read_text().split()[0].lower(), "权重校验不符")
    return digest.hexdigest()


def cpu_threads():
    """容器可见的逻辑核可能远多于实例配额。"""
    cores = min(8, len(os.sched_getaffinity(0)))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cores = min(cores, int(quota) // int(period))
    except OSError:
        base = Path("/sys/fs/cgroup/cpu")
        if (base / "cpu.cfs_quota_us").is_file():
            quota = int((base / "cpu.cfs_quota_us").read_text())
            if quota > 0:
                cores = min(cores, quota // int((base / "cpu.cfs_period_us").read_text()))
    return max(1, cores)


def configure(requested):
    # 不修改原 YOLOv5 源文件。禁用可选的外部实验跟踪，仅写本次云工作区。
    os.environ.update(MPLBACKEND="Agg", YOLOv5_AUTOINSTALL="false",
                      TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    for module in ("wandb", "clearml", "comet_ml", "albumentations"):
        sys.modules[module] = None
    import matplotlib
    import numpy as np
    from PIL import ImageFont
    import torch
    import torchvision

    cuda = requested != "cpu" and torch.cuda.is_available() and bool(torch.version.cuda)
    check(requested != "0" or cuda, "当前镜像没有可用的 CUDA 设备，请改用 --device cpu")
    device = "cuda:0" if cuda else "cpu"
    hardware = dict(device="0" if cuda else "cpu", python=sys.version.split()[0],
                    torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                    cuda=torch.version.cuda)
    if cuda:
        gpu = torch.cuda.get_device_properties(0)
        hardware.update(gpu=gpu.name, vram_GiB=round(gpu.total_memory / 2**30, 2))
    else:
        torch.set_num_threads(cpu_threads())
        info = Path("/proc/cpuinfo").read_text().splitlines()
        name = next((s.split(":", 1)[1].strip() for s in info if s.startswith("model name")), "CPU")
        hardware.update(cpu=name, threads=torch.get_num_threads())
    torchvision.ops.nms(torch.tensor([[0., 0., 1., 1.]], device=device),
                        torch.ones(1, device=device), 0.5)
    if not hasattr(np, "trapz"):
        np.trapz = np.trapezoid  # v7.0 的 AP 计算使用旧名称
    # YOLOv5 v7.0 的绘图接口仍使用旧版 Pillow 的 getsize。
    if not hasattr(ImageFont.FreeTypeFont, "getsize"):
        def getsize(font, text):
            left, _, right, bottom = font.getbbox(text)
            return right - left, bottom
        ImageFont.FreeTypeFont.getsize = getsize
    fonts = ROOT / ".yolo_config"
    fonts.mkdir(exist_ok=True)
    shutil.copyfile(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf", fonts / "Arial.ttf")
    os.environ["YOLOV5_CONFIG_DIR"] = str(fonts)
    sys.path.insert(0, str(YOLO))
    os.chdir(YOLO)
    return hardware


def evaluate(run, section, hardware, size):
    """单张 FP32 评估，按 YOLOv5 实际计时返回分阶段耗时与吞吐量。"""
    import val
    import torch
    import thop
    from models.experimental import attempt_load
    from utils.callbacks import Callbacks

    best = run / "weights/best.pt"
    check(best.is_file(), f"找不到本次实验的 best.pt，路径为 {best}")
    weights = attempt_load(str(best), device=torch.device("cpu"), fuse=False)
    check(weights.nc == len(NAMES) and weights.yaml["width_multiple"] == 1.25
          and weights.yaml["depth_multiple"] == 1.33, "检查点并非六类 YOLOv5x")
    params = sum(p.numel() for p in weights.parameters())
    # 与 YOLOv5 model_info 相同的面积换算，按两次浮点运算计一个乘加。
    with torch.inference_mode():
        macs, _ = thop.profile(weights, inputs=(torch.zeros(1, 3, 64, 64),), verbose=False)
    gflops = 2 * macs * (size / 64) ** 2 / 1e9
    del weights
    detail = []

    def on_val_end(nt, tp, fp, p, r, f1, ap, ap50, classes, confusion_matrix):
        if not len(classes) and sum(nt):
            # 初期模型可能没有任何匹配框，v7.0 此时跳过 ap_per_class。
            detail.extend([name, int(nt[i]), 0., 0., 0., 0.] for i, name in enumerate(NAMES))
            return
        for i, cls in enumerate(classes):
            detail.append([NAMES[int(cls)], int(nt[cls]), float(p[i]), float(r[i]),
                           float(ap50[i]), float(ap[i])])

    callbacks = Callbacks()
    callbacks.register_action("on_val_end", callback=on_val_end)
    # 同名重复评估保留早先输出。val.run 内部会再次检查目标目录。
    folder = run / f"{section}_{time.time_ns()}"
    results, _, timing = val.run(
        data=str(DATA / "data.yaml"), weights=str(best), task=section, imgsz=size,
        batch_size=1, device=hardware["device"], half=False, workers=0, plots=True, callbacks=callbacks,
        project=str(run), name=folder.name, verbose=True,
    )
    check(len(detail) == len(NAMES), "未提取全部类别指标，请检查评估日志")
    all_metrics = [float(x) for x in results[:4]]
    with (folder / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        table = csv.writer(f)
        table.writerow(["class", "instances", "precision", "recall", "mAP50", "mAP50_95"])
        table.writerow(["all", sum(row[1] for row in detail), *all_metrics])
        table.writerows(detail)
    total = sum(timing)
    summary = dict(hardware=hardware, section=section, batch=1, fp16=False, imgsz=size,
                   params=params, estimated_GFLOPs=gflops, preprocess_ms=timing[0],
                   inference_ms=timing[1], nms_ms=timing[2], inference_fps=1000/timing[1],
                   three_stage_fps=1000/total, over_30fps=1000/total > 30,
                   precision=all_metrics[0], recall=all_metrics[1],
                   map50=all_metrics[2], map50_95=all_metrics[3])
    write_json(folder / "summary.json", summary)
    make_report(run, folder, summary, detail)
    print("评估完成", folder, json.dumps(summary, ensure_ascii=False, indent=2))


def device_label(hardware):
    if hardware.get("device") == "cpu":
        return f"CPU {hardware['cpu']}，PyTorch 使用 {hardware['threads']} 个线程"
    return f"{hardware['gpu']}，显存 {hardware['vram_GiB']} GiB"


def make_report(run, folder, metrics, detail):
    """将本次观测值与实验设置分开写入中文讲解材料，保留逐类明细。"""
    audit = json.loads((DATA / "audit.json").read_text())
    plan = json.loads((run / "experiment.json").read_text())
    section = "验证集" if metrics["section"] == "val" else "测试集"
    size = metrics["imgsz"]
    freeze = plan.get("freeze", 0)
    tuning = f"冻结前 {freeze} 个模块的参数" if freeze else "全模型微调"
    fps = metrics["three_stage_fps"]
    verdict = "超过" if fps > 30 else "未超过"
    lines = [
        f"# NEU-DET · YOLOv5x {section}实验记录", "",
        "## 数据与增强", "",
        f"原始 PASCAL VOC 标注共 {audit['boxes_before']} 个框，去掉完全相同的重复行后保留 "
        f"{audit['boxes_after']} 个。1,800 张图片包含 {audit['unique_grayscale_images']} 份不同灰度像素内容。",
        "按文件名主类分层，每类训练 240 张、验证 30 张、测试 30 张。相同灰度像素的样本只放入训练集。",
        "原图统一转灰度，训练时使用 Mosaic、随机裁切、缩放和平移、HSV 亮度扰动及水平翻转。",
        f"训练图平均灰度值的最小值、中位数、最大值为 {audit['train_brightness_min_median_max']}。",
        "", "## 模型和运行设备", "",
        f"从 YOLOv5x v7.0 预训练权重开始，{tuning}，输入边长 {size}，训练批量 {plan['batch']}，"
        f"计划最多 {plan['epochs']} 轮。训练设备为 {device_label(plan['hardware'])}。",
        f"评估使用 {device_label(metrics['hardware'])}。"
        f"六类模型参数量 {metrics['params']:,}，按 {size} × {size} 估算 {metrics['estimated_GFLOPs']:.1f} GFLOPs。",
        "", f"## {section}结果", "",
        f"mAP@0.5 为 {metrics['map50']:.2%}，mAP@0.5:0.95 为 {metrics['map50_95']:.2%}。",
        "", "| 缺陷类别 | 目标数 | 精确率 | 召回率 | AP50 | AP50-95 | 训练框宽高中位数（像素） |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, count, p, r, ap50, ap in detail:
        w, h = audit["train_box_medians_px"][name]
        lines.append(f"| {name} | {count} | {p:.2%} | {r:.2%} | {ap50:.2%} | {ap:.2%} | {w} × {h} |")
    lines.extend(["", "## 单张速度", "",
                  f"FP32、批量 1，纯前向平均 {metrics['inference_ms']:.2f} ms。"
                  f"预处理、模型前向与非极大值抑制三阶段折算 {fps:.1f} FPS，{verdict} 30 FPS。",
                  "按 YOLOv5 验证计时，包含验证时的图像补边，不含文件读取、解码、绘图或写盘。"
                  "实时部署仍需按实际视频输入测试。",
                  "", "当前划分与旧版 YOLOv5n 不同，历史指标仅供参考。"
                  "若比较模型规模，需要在同一划分、输入尺寸和评估设置下重新对照。"])
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export(run):
    """生成可下载的模型、数据清单、配置、源代码和讲解证据。"""
    package = ROOT / f"{run.name}_results.zip"
    temporary = package.with_suffix(".zip.part")
    with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=1) as z:
        for root in (HERE, run, YOLO):
            for p in sorted(root.rglob("*")):
                if not p.is_file() or "__pycache__" in p.parts or ".git" in p.parts:
                    continue
                if p.suffix == ".pt" and p.name != "best.pt":
                    continue
                if p.name.startswith("events.out."):
                    continue
                z.write(p, p.relative_to(ROOT))
        for name in ("data.yaml", "audit.json", "split.csv", "annotation_review.zip"):
            z.write(DATA / name, (DATA / name).relative_to(ROOT))
        for log in (run / "log_files.txt").read_text().splitlines():
            path = ROOT / "logs" / Path(log).name
            if path.is_file():
                z.write(path, path.relative_to(ROOT))
    temporary.replace(package)
    print("可下载结果包", package)


class CheckpointPause(Exception):
    """在 YOLOv5 写完检查点后暂停，保留续训所需的优化器状态。"""


def progress_callbacks(run, record, pause_after):
    from utils.callbacks import Callbacks
    callbacks = Callbacks()
    completed = batches = 0
    epoch_start = sample_start = 0.0

    def start_epoch():
        nonlocal epoch_start
        epoch_start = time.monotonic()

    def batch_done(*_):
        nonlocal batches, sample_start
        batches += 1
        if batches == 5:
            sample_start = time.monotonic()
        elif batches == 20:
            seconds = (time.monotonic() - sample_start) / 15
            steps = (record["train_images"] + record["batch"] - 1) // record["batch"]
            print(f"\n速度估计（第 6 至 20 批）每批 {seconds:.2f} 秒，"
                  f"每轮 {steps} 批约 {seconds * steps / 60:.1f} 分钟，不含验证和保存。"
                  "预热期间的速度可能与后续有差异。")

    def saved(last, epoch, final_epoch, best_fitness, fi):
        nonlocal completed
        completed += 1
        elapsed = time.monotonic() - epoch_start
        remaining = record["epochs"] - epoch - 1
        print(f"\n第 {epoch + 1}/{record['epochs']} 轮已保存，含验证和写盘耗时 {elapsed/60:.1f} 分钟。"
              f"按本轮速度估算，余下训练约 {remaining * elapsed/3600:.2f} 小时。")
        with (run / "epoch_times.csv").open("a", encoding="utf-8") as f:
            if f.tell() == 0:
                print("epoch_1based,train_val_save_seconds", file=f)
            print(f"{epoch + 1},{elapsed:.3f}", file=f)
        if pause_after == completed and remaining > 0 and not final_epoch:
            check(last.is_file() and last.stat().st_size > 0, "未找到续训检查点")
            raise CheckpointPause

    callbacks.register_action("on_train_epoch_start", callback=start_epoch)
    callbacks.register_action("on_train_batch_end", callback=batch_done)
    callbacks.register_action("on_model_save", callback=saved)
    return callbacks


def main():
    require_cloud()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="check",
                        choices=["check", "train", "resume", "val", "test", "pack"])
    parser.add_argument("--device", choices=["auto", "cpu", "0"], default="auto")
    parser.add_argument("--name")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--freeze", type=int, choices=[0, 10])
    parser.add_argument("--pause-after", type=int, help="本次执行多少轮后保存并暂停，可用 resume 继续")
    args = parser.parse_args()
    check(all(x is None or x > 0 for x in (args.epochs, args.batch, args.pause_after)),
          "轮数和批量必须为正数")
    check(args.imgsz is None or (args.imgsz >= 64 and args.imgsz % 32 == 0),
          "输入边长至少 64 且必须为 32 的倍数")
    if args.task != "train":
        check(all(x is None for x in (args.epochs, args.batch, args.imgsz, args.freeze)),
              "仅新建训练时可设置轮数、批量、边长和冻结模块")
    if args.pause_after:
        check(args.task in ("train", "resume"), "仅训练或续训时可设置暂停轮数")
    # 不让 YOLOv5 的参数解析器重复解释本入口的参数。
    sys.argv = sys.argv[:1]
    hardware = configure(args.device)
    device = hardware["device"]
    cpu = device == "cpu"
    args.name = args.name or ("x320_cpu" if cpu else "x640")
    check(re.fullmatch(r"[A-Za-z0-9_-]+", args.name), "实验名只允许英文、数字、下划线与连字符")
    print("本次云端环境", hardware)
    audit = verify() if DATA.exists() else prepare()
    run = ROOT / "runs" / args.name
    if args.task in ("check", "train"):
        weight_hash = ensure_pretrained()
        if args.task == "check":
            print("环境、划分与官方权重检查通过", weight_hash)
            return
        check(not run.exists(), f"{run} 已存在。中断续训用 resume，新实验请换 --name")
        run.mkdir(parents=True)
        batch = args.batch or (4 if hardware.get("vram_GiB", 0) >= 15 else 2)
        freeze = args.freeze if args.freeze is not None else (10 if cpu else 0)
        record = dict(hardware=hardware, split=audit["split_sha256"], pretrained_sha256=weight_hash,
                      model="YOLOv5x v7.0", epochs=args.epochs or (10 if cpu else 100),
                      batch=batch, seed=SEED, imgsz=args.imgsz or (320 if cpu else 640),
                      freeze=freeze, workers=0 if cpu else 2, train_images=audit["train"]["images"])
        write_json(run / "experiment.json", record)
    else:
        check((run / "experiment.json").is_file(), f"找不到实验 {run}，请核对 --name")
        record = json.loads((run / "experiment.json").read_text())
        record.setdefault("train_images", audit["train"]["images"])
        check(record["split"] == audit["split_sha256"], "当前划分与训练时不同，请恢复原实验清单")

    with (run / "log_files.txt").open("a", encoding="utf-8") as files:
        if os.getenv("X811_LOG"):
            print(Path(os.environ["X811_LOG"]).name, file=files)
    if args.task in ("train", "resume"):
        import train
        import torch
        tic = time.monotonic()
        opt = train.parse_opt(known=True)
        if args.task == "resume":
            last = run / "weights/last.pt"
            check(last.is_file() and not (run / "completed.json").exists(),
                  "未找到可继续的 last.pt，或该训练已结束")
            check(str(run) in (run / "opt.yaml").read_text(), "请在原来的云端路径续训")
            check(record["hardware"].get("device", "0") == device, "请使用原训练实验的设备类型续训")
            opt.resume = str(last)
        else:
            vars(opt).update(data=str(DATA / "data.yaml"), cfg=str(CFG), weights=str(WEIGHTS),
                             hyp=str(HYP), epochs=record["epochs"], imgsz=record["imgsz"],
                             batch_size=record["batch"], device=device, workers=record["workers"],
                             freeze=[record["freeze"]], seed=SEED, optimizer="SGD", patience=30,
                             project=str(run.parent), name=run.name, exist_ok=True, save_period=-1)
        try:
            train.main(opt, callbacks=progress_callbacks(run, record, args.pause_after))
        except CheckpointPause:
            print(f"已按计划暂停，保留 {run / 'weights/last.pt'}。在项目根目录继续执行")
            print(f"bash yolov5x_811/start.sh resume --device {device} --name {run.name}")
            return
        check((run / "weights/best.pt").is_file(), "训练未产生 best.pt，请检查日志")
        completed = dict(last_session_seconds=time.monotonic()-tic)
        if not cpu:
            completed["peak_allocated_GiB"] = torch.cuda.max_memory_allocated(0)/2**30
            torch.cuda.empty_cache()
        write_json(run / "completed.json", completed)
    if args.task != "pack":
        check((run / "completed.json").is_file(), "训练尚未结束，请先续训")
        evaluate(run, "test" if args.task == "test" else "val", hardware, record["imgsz"])
    export(run)


if __name__ == "__main__":
    main()
