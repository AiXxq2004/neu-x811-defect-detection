
"""
项目名称：基于 YOLOv5 v7.0 的工业表面缺陷检测
文件名称：train_baseline.py

主要功能：
1. 检查项目文件
2. 检查 PyTorch 和 GPU
3. 启动 YOLOv5n 基线模型训练
4. 每隔指定 Epoch 保存模型
5. 读取 YOLOv5 训练结果 results.csv
6. 绘制不同 Epoch 的 mAP 性能柱状图
7. 标记最佳模型性能
"""

import os
import sys
import csv
import subprocess

from pathlib import Path

# 兼容 PyTorch 2.6+ 与 YOLOv5 v7.0 的可信旧版权重
# 仅用于官方权重及本项目自产检查点
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import torch
import matplotlib.pyplot as plt


# ==================================================
# 一、项目路径配置
# ==================================================

# 自动获取项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# YOLOv5 源码目录
YOLOV5_DIR = PROJECT_ROOT / "yolov5"

# 预训练权重
WEIGHTS_PATH = (
    PROJECT_ROOT / "weights" / "yolov5n.pt"
)

# 数据集配置文件
DATA_PATH = (
    PROJECT_ROOT / "project_configs" / "NEU-DET.yaml"
)

# 训练结果根目录
RUNS_DIR = PROJECT_ROOT / "runs" / "train"

# 性能图保存目录
PLOT_DIR = (
    PROJECT_ROOT / "results" / "training_performance"
)


# ==================================================
# 二、训练参数配置
# ==================================================

EPOCHS = 100

BATCH_SIZE = 8

IMAGE_SIZE = 640

DEVICE = "0"

WORKERS = 0

PATIENCE = 30

SEED = 42

# 每隔多少轮保存一次模型
SAVE_PERIOD = 10

# 实验名称
EXPERIMENT_NAME = "neu_yolov5n_baseline"


# ==================================================
# 三、运行模式
# ==================================================

# True：执行完整训练，训练结束后绘图
# False：不训练，只读取已有 results.csv 并绘图

TRAIN_MODEL = True

# 仅绘图模式下使用，填写已有训练结果文件夹名称
EXISTING_RUN_NAME = "neu_yolov5n_baseline"


# ==================================================
# 四、检查项目文件
# ==================================================

def check_files():

    print("\n" + "=" * 55)
    print("第一步：检查项目文件")
    print("=" * 55)

    required_files = {
        "YOLOv5训练程序": YOLOV5_DIR / "train.py",
        "预训练权重": WEIGHTS_PATH,
        "数据集配置": DATA_PATH
    }

    for name, path in required_files.items():

        if not path.exists():

            raise FileNotFoundError(
                f"{name}不存在：{path}"
            )

        print(f"[正常] {name}: {path}")

    RUNS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ==================================================
# 五、检查 GPU 环境
# ==================================================

def check_gpu():

    print("\n" + "=" * 55)
    print("第二步：检查 GPU 环境")
    print("=" * 55)

    print("Python:", sys.version.split()[0])

    print("PyTorch:", torch.__version__)

    print("CUDA:", torch.cuda.is_available())

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA 不可用，请检查 CV_Project 虚拟环境"
        )

    gpu_name = torch.cuda.get_device_name(0)

    gpu_memory = (
        torch.cuda.get_device_properties(0).total_memory
        / 1024 ** 3
    )

    print("GPU:", gpu_name)

    print("GPU显存:", round(gpu_memory, 2), "GB")

    print("[正常] GPU 检查通过")


# ==================================================
# 六、自动选择实验目录
# ==================================================

def get_unique_run_name():

    """
    防止新训练覆盖之前的实验结果。
    如果目录已存在，自动增加编号。
    """

    run_name = EXPERIMENT_NAME

    index = 2

    while (RUNS_DIR / run_name).exists():

        run_name = f"{EXPERIMENT_NAME}_{index}"

        index += 1

    return run_name


# ==================================================
# 七、构建 YOLOv5 训练命令
# ==================================================

def build_train_command(run_name):

    command = [

        sys.executable,

        str(YOLOV5_DIR / "train.py"),

        "--weights", str(WEIGHTS_PATH),

        "--data", str(DATA_PATH),

        "--epochs", str(EPOCHS),

        "--batch-size", str(BATCH_SIZE),

        "--img", str(IMAGE_SIZE),

        "--device", DEVICE,

        "--workers", str(WORKERS),

        "--patience", str(PATIENCE),

        "--seed", str(SEED),

        "--save-period", str(SAVE_PERIOD),

        "--project", str(RUNS_DIR),

        "--name", run_name

    ]

    return command


# ==================================================
# 八、启动 YOLOv5 训练
# ==================================================

def train(run_name):

    print("\n" + "=" * 55)
    print("第三步：YOLOv5n 基线模型训练")
    print("=" * 55)

    print("模型：YOLOv5n")

    print("版本：v7.0")

    print("数据集：NEU-DET")

    print("类别数量：6")

    print("Epochs:", EPOCHS)

    print("Batch Size:", BATCH_SIZE)

    print("Image Size:", IMAGE_SIZE)

    print("GPU:", DEVICE)

    print("Workers:", WORKERS)

    print("保存间隔:", SAVE_PERIOD)

    print("\n实验名称:", run_name)

    print(
        "训练结果:",
        RUNS_DIR / run_name
    )

    # 构建训练命令
    command = build_train_command(run_name)

    # 传递权重加载兼容设置
    env = os.environ.copy()

    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    print("\n开始训练 YOLOv5n...")
    print("=" * 55)

    # 调用 YOLOv5 v7.0 的 train.py
    subprocess.run(
        command,
        cwd=str(YOLOV5_DIR),
        env=env,
        check=True
    )

    print("\n[正常] 模型训练完成！")


# ==================================================
# 九、读取 YOLOv5 results.csv
# ==================================================

def read_training_results(run_name):

    csv_path = (
        RUNS_DIR / run_name / "results.csv"
    )

    if not csv_path.exists():

        raise FileNotFoundError(
            f"训练结果文件不存在：{csv_path}"
        )

    epochs = []

    map50_values = []

    map5095_values = []

    with csv_path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for raw_row in reader:

            # 去除 CSV 列名和数据两侧的空格
            row = {
                str(k).strip(): str(v).strip()
                for k, v in raw_row.items()
                if k is not None and v is not None
            }

            required_columns = [
                "epoch",
                "metrics/mAP_0.5",
                "metrics/mAP_0.5:0.95"
            ]

            if not all(
                column in row
                for column in required_columns
            ):

                raise ValueError(
                    "results.csv 缺少必要指标，当前列名："
                    + str(list(row.keys()))
                )

            try:

                # YOLOv5 的 Epoch 记录从 0 开始
                epoch = int(float(row["epoch"])) + 1

                map50 = float(
                    row["metrics/mAP_0.5"]
                )

                map5095 = float(
                    row["metrics/mAP_0.5:0.95"]
                )

            except ValueError:

                continue

            if not (
                0 <= map50 <= 1
                and 0 <= map5095 <= 1
            ):

                continue

            epochs.append(epoch)

            map50_values.append(map50)

            map5095_values.append(map5095)

    if not epochs:

        raise ValueError(
            "results.csv 中没有有效的性能记录"
        )

    return epochs, map50_values, map5095_values


# ==================================================
# 十、绘制训练性能柱状图
# ==================================================

def plot_training_performance(run_name):

    print("\n" + "=" * 55)
    print("第四步：绘制训练性能柱状图")
    print("=" * 55)

    epochs, map50, map5095 = read_training_results(
        run_name
    )

    # 中文字体设置
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans"
    ]

    plt.rcParams["axes.unicode_minus"] = False

    # 创建画布
    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    # 绘制 mAP@0.5 柱状图
    ax.bar(
        epochs,
        map50,
        width=0.75,
        label="mAP@0.5"
    )

    # 绘制 mAP@0.5:0.95 折线
    ax.plot(
        epochs,
        map5095,
        marker="o",
        markersize=3,
        linewidth=1.5,
        label="mAP@0.5:0.95"
    )

    # 标题
    ax.set_title(
        "YOLOv5n 不同训练轮数的模型性能变化",
        fontsize=16
    )

    # 横轴
    ax.set_xlabel(
        "训练轮数（Epoch）",
        fontsize=13
    )

    # 纵轴
    ax.set_ylabel(
        "模型性能（mAP）",
        fontsize=13
    )

    # mAP 范围
    ax.set_ylim(0, 1.05)

    ax.set_xlim(
        min(epochs) - 1,
        max(epochs) + 1
    )

    # 横轴最多显示约20个刻度
    step = max(
        1,
        len(epochs) // 20
    )

    ax.set_xticks(
        epochs[::step]
    )

    # 网格
    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    # 图例
    ax.legend(
        loc="upper left",
        fontsize=11
    )

    # 找出 mAP@0.5 最好的 Epoch
    best_index = max(
        range(len(map50)),
        key=lambda i: map50[i]
    )

    best_epoch = epochs[best_index]

    best_map50 = map50[best_index]

    # 找出 mAP@0.5:0.95 最好的 Epoch
    best_map95_index = max(
        range(len(map5095)),
        key=lambda i: map5095[i]
    )

    best_map95 = map5095[best_map95_index]

    best_map95_epoch = epochs[best_map95_index]

    # 标记最佳性能
    ax.annotate(
        f"最佳 mAP@0.5: {best_map50:.4f}\n"
        f"Epoch: {best_epoch}",
        xy=(best_epoch, best_map50),
        xytext=(15, 20),
        textcoords="offset points",
        arrowprops={
            "arrowstyle": "->"
        },
        fontsize=10
    )

    # 图表保存目录
    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PLOT_DIR
        / f"{run_name}_epoch_performance.png"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    # 打印性能统计
    print("\n========== 性能统计 ==========")

    print("实际训练轮数:", len(epochs))

    print(
        "最佳 mAP@0.5:",
        round(best_map50, 4)
    )

    print(
        "最佳 mAP@0.5 对应 Epoch:",
        best_epoch
    )

    print(
        "最佳 mAP@0.5:0.95:",
        round(best_map95, 4)
    )

    print(
        "最佳 mAP@0.5:0.95 对应 Epoch:",
        best_map95_epoch
    )

    print("\n图表保存位置:")

    print(output_path)

    # 弹出 Matplotlib 图表窗口
    plt.show()

    plt.close(fig)


# ==================================================
# 十一、主程序
# ==================================================

def main():

    print("=" * 55)
    print("NEU-DET YOLOv5n 基线训练程序")
    print("=" * 55)

    check_files()

    if TRAIN_MODEL:

        # 检查 GPU
        check_gpu()

        # 自动生成独立实验目录
        run_name = get_unique_run_name()

        # 启动训练
        train(run_name)

    else:

        # 只绘制已有训练记录，不重新训练
        run_name = EXISTING_RUN_NAME

        print("\n当前为仅绘图模式")

    # 绘制性能图
    plot_training_performance(run_name)

    print("\n" + "=" * 55)
    print("程序执行完成！")
    print("=" * 55)


if __name__ == "__main__":

    main()
