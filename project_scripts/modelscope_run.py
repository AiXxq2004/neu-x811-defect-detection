"""NEU-DET 魔搭入口。所有模型计算都在云端完成，输出独立保存。"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime
from zipfile import ZipFile, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[1]
YOLO = ROOT / "yolov5"
DATA = ROOT / "project_configs/NEU-DET.yaml"
VAL_IMAGES = ROOT / "datasets/NEU-DET/processed/yolo/images/val"
BEST = ROOT / "runs/train/neu_yolov5n_baseline/weights/best.pt"
PRETRAINED = ROOT / "weights/yolov5n.pt"
OUTPUT = ROOT / "runs/modelscope"


def demo_images(directory):
    """按文件名前缀从验证集各取一张。样例只用于展示，不参与指标计算。"""
    directory.mkdir()
    for name in ("crazing", "inclusion", "patches", "pitted_surface",
                 "rolled-in_scale", "scratches"):
        image = next(iter(sorted(VAL_IMAGES.glob(f"{name}_*.jpg"))), None)
        if image is None:
            raise SystemExit(f"验证集缺少 {name} 图片，请检查上传包是否解压完整。")
        shutil.copyfile(image, directory / image.name)


def save_bundle(folder):
    """把本次运行的输出和对应代码放在一起，不重复打包训练集和中间权重。"""
    archive = folder.with_suffix(".zip")
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as bundle:
        for file in folder.rglob("*"):
            if file.is_file() and not file.name.startswith(("epoch", "events.out.")):
                bundle.write(file, file.relative_to(ROOT))
        for source in ("project_scripts", "project_configs", "yolov5"):
            for file in (ROOT / source).rglob("*"):
                if file.is_file() and file.suffix in {".py", ".yaml"}:
                    bundle.write(file, file.relative_to(ROOT))
        for name in ("yolov5/LICENSE", "yolov5/requirements.txt",
                     "docs/ModelScope.md", "docs/ProjectWalkthrough.md"):
            bundle.write(ROOT / name, name)
    print(f"下载此文件到本机保存本次实验及对应源码\n{archive}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["demo", "val", "test", "train"])
    parser.add_argument("--weights", type=Path, help="演示或评估时使用的可信项目权重")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数")
    args = parser.parse_args()

    # 仅在截图所示的云工作目录或其别名下执行，避免误点本机 PyCharm 的运行按钮。
    if os.name != "posix" or not any(
        Path(p).resolve() in ROOT.parents for p in ("/mnt/workspace", "/workspace")
    ):
        parser.error("请在魔搭终端中解压到 /mnt/workspace/CV_Project 后运行。")
    if args.task == "train" and args.weights is not None:
        parser.error("基线训练使用 weights/yolov5n.pt。--weights 用于演示和评估。")
    if args.epochs < 1:
        parser.error("训练轮数至少为 1。")

    import torch
    from matplotlib import get_data_path

    device = "0" if torch.cuda.is_available() else "cpu"
    if args.task == "train" and device == "cpu":
        parser.error("当前云实例没有可用 GPU。请切换到带 CUDA 的 PyTorch GPU 实例。")
    weights = PRETRAINED if args.task == "train" else (args.weights or BEST).resolve()
    if not weights.is_file():
        parser.error(f"未找到权重 {weights}")

    # 与原始训练脚本保持一致，只加载项目自有的可信旧版 PyTorch 检查点。
    env = os.environ.copy()
    config = ROOT / ".modelscope_yolo"
    config.mkdir(exist_ok=True)
    # 复用 Matplotlib 自带字体，避免 YOLOv5 首次评估时联网下载 Arial。
    shutil.copyfile(Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf", config / "Arial.ttf")
    env.update(TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", MPLBACKEND="Agg",
               YOLOV5_CONFIG_DIR=str(config), YOLOv5_AUTOINSTALL="false",
               WANDB_MODE="disabled", COMET_MODE="DISABLED", CLEARML_OFFLINE_MODE="1")

    folder = OUTPUT / f"{args.task}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True)
    common = ["--weights", str(weights), "--data", str(DATA), "--device", device,
              "--imgsz", "640", "--project", str(folder), "--name", "output"]
    if args.task == "demo":
        demo_images(folder / "inputs")
        command = ["detect.py", "--source", str(folder / "inputs"),
                   "--conf-thres", "0.25", "--save-txt", "--save-conf"]
    elif args.task == "train":
        command = ["train.py", "--epochs", str(args.epochs), "--batch-size", "8",
                   "--workers", "0", "--patience", "30", "--seed", "42",
                   "--save-period", "10"]
    else:
        command = ["val.py", "--task", args.task, "--batch-size", "8", "--workers", "0"]

    # 用相同的 Python 环境调用原版 YOLOv5，终端输出同步保存为日志。
    cmd = [sys.executable, "-u", *command, *common]
    hardware = torch.cuda.get_device_name(0) if device == "0" else "CPU"
    with (folder / "run.log").open("w", encoding="utf-8") as log:
        info = f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | {hardware}"
        for line in (info, f"工作目录 {YOLO}", " ".join(cmd)):
            print(line, flush=True)
            print(line, file=log, flush=True)
        with subprocess.Popen(cmd, cwd=YOLO, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
            if proc.wait():
                raise SystemExit(f"运行失败。请查看 {folder / 'run.log'}")
    print(f"结果目录 {folder / 'output'}")
    save_bundle(folder)


if __name__ == "__main__":
    main()
