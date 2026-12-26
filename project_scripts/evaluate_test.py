"""
项目名称：NEU-DET 工业表面缺陷检测
文件名称：evaluate_test.py

功能：
1. 加载训练完成的 YOLOv5n 最佳权重 best.pt
2. 使用独立 TEST 测试集进行评估
3. 计算 Precision、Recall、mAP@0.5、mAP@0.5:0.95
4. 生成混淆矩阵、PR 曲线、F1 曲线等
5. 保存测试结果
"""

import os
import sys
import subprocess

from pathlib import Path

import torch

# ==================================================
# 一、项目路径
# ==================================================

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# YOLOv5 源码目录
YOLOV5_DIR = PROJECT_ROOT / "yolov5"

# 最佳模型权重
WEIGHTS_PATH = (
        PROJECT_ROOT
        / "runs"
        / "train"
        / "neu_yolov5n_baseline"
        / "weights"
        / "best.pt"
)

# 数据集配置文件
DATA_PATH = (
        PROJECT_ROOT
        / "project_configs"
        / "NEU-DET.yaml"
)

# 测试结果保存目录
TEST_PROJECT = PROJECT_ROOT / "runs" / "test"

# 实验名称
TEST_NAME = "neu_yolov5n_test"

# ==================================================
# 二、测试参数
# ==================================================

IMAGE_SIZE = 640

BATCH_SIZE = 8

DEVICE = "0"

WORKERS = 0


# ==================================================
# 三、检查文件
# ==================================================

def check_files():
    print("\n" + "=" * 55)
    print("第一步：检查测试所需文件")
    print("=" * 55)

    required_files = {
        "YOLOv5验证程序": YOLOV5_DIR / "val.py",
        "最佳模型权重": WEIGHTS_PATH,
        "数据集配置": DATA_PATH
    }

    for name, path in required_files.items():

        if not path.exists():
            raise FileNotFoundError(
                f"{name}不存在：{path}"
            )

        print(f"[正常] {name}: {path}")

    TEST_PROJECT.mkdir(
        parents=True,
        exist_ok=True
    )


# ==================================================
# 四、检查运行环境
# ==================================================

def check_environment():
    print("\n" + "=" * 55)
    print("第二步：检查运行环境")
    print("=" * 55)

    print("Python:", sys.executable)

    print("PyTorch:", torch.__version__)

    print("CUDA:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA 不可用，请检查 CV_Project 环境"
        )

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print("[正常] GPU 环境检查通过")


# ==================================================
# 五、构建测试命令
# ==================================================

def build_test_command():
    command = [

        sys.executable,

        str(YOLOV5_DIR / "val.py"),

        # 加载最佳模型
        "--weights",
        str(WEIGHTS_PATH),

        # 数据集配置
        "--data",
        str(DATA_PATH),

        # 输入图片尺寸
        "--imgsz",
        str(IMAGE_SIZE),

        # Batch Size
        "--batch-size",
        str(BATCH_SIZE),

        # GPU
        "--device",
        DEVICE,

        # 数据加载线程
        "--workers",
        str(WORKERS),

        # 使用独立测试集
        "--task",
        "test",

        # 结果保存位置
        "--project",
        str(TEST_PROJECT),

        "--name",
        TEST_NAME

    ]

    return command


# ==================================================
# 六、执行 TEST 独立评估
# ==================================================

def evaluate():
    print("\n" + "=" * 55)
    print("第三步：开始 TEST 独立测试")
    print("=" * 55)

    print("模型：YOLOv5n")

    print("版本：YOLOv5 v7.0")

    print("测试集：NEU-DET TEST")

    print("测试图片：270 张")

    print("类别数量：6")

    print("图片尺寸：", IMAGE_SIZE)

    print("Batch Size：", BATCH_SIZE)

    print("GPU：", DEVICE)

    print("\n加载权重：")

    print(WEIGHTS_PATH)

    print("\n开始测试，请稍等...")

    command = build_test_command()

    # 兼容 PyTorch 2.6+ 的旧版模型权重加载方式
    env = os.environ.copy()

    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    subprocess.run(
        command,
        cwd=str(YOLOV5_DIR),
        env=env,
        check=True
    )

    print("\n[正常] TEST 测试完成！")


# ==================================================
# 七、主程序
# ==================================================

def main():
    print("=" * 55)
    print("NEU-DET YOLOv5n 独立测试程序")
    print("=" * 55)

    check_files()

    check_environment()

    evaluate()

    print("\n" + "=" * 55)
    print("TEST 独立评估全部完成！")
    print("=" * 55)

    print("\n结果保存位置：")

    print(TEST_PROJECT / TEST_NAME)


if __name__ == "__main__":
    main()
