
"""
项目名称：基于 YOLOv5 v7.0 的工业表面缺陷检测
文件名称：split_dataset.py

功能：
1. 读取原始 JPG 图片和 YOLO TXT 标签
2. 按照六种缺陷类别分层随机划分
3. 按照 70% / 15% / 15% 划分数据集
4. 图片与标签同步复制
5. 检查划分结果
6. 统计每个数据集的图片数量和目标框数量
7. 生成数据集划分报告

注意：
- 不删除原始图片
- 不删除 labels_all
- 使用固定随机种子，保证划分结果可复现
- 不需要安装 PyTorch
"""

from pathlib import Path
from collections import Counter, defaultdict
import random
import shutil
import math
import csv


# ==========================================
# 一、项目路径配置
# ==========================================

# 自动获取项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 原始图片目录
IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "NEU-DET"
    / "raw"
    / "NEU-DET"
    / "IMAGES"
)

# 全部 YOLO 标签目录
LABEL_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "NEU-DET"
    / "processed"
    / "yolo"
    / "labels_all"
)

# 划分后的图片保存目录
OUTPUT_IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "NEU-DET"
    / "processed"
    / "yolo"
    / "images"
)

# 划分后的标签保存目录
OUTPUT_LABEL_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "NEU-DET"
    / "processed"
    / "yolo"
    / "labels"
)

# 划分报告保存目录
REPORT_DIR = (
    PROJECT_ROOT
    / "results"
    / "dataset_split"
)


# ==========================================
# 二、类别配置
# ==========================================

CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]

CLASS_TO_ID = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}


# ==========================================
# 三、划分参数
# ==========================================

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# 固定随机种子，保证每次划分结果一致
RANDOM_SEED = 42

IMAGE_SUFFIXES = [".jpg", ".jpeg"]


# ==========================================
# 四、根据文件名获取缺陷类别
# ==========================================

def get_image_class(image_path):
    """
    根据 NEU-DET 图片名称识别类别。

    例如：
    crazing_1.jpg       -> crazing
    inclusion_10.jpg    -> inclusion
    scratches_20.jpg   -> scratches
    """

    filename = image_path.stem.lower()

    for class_name in CLASS_NAMES:

        if filename.startswith(class_name.lower() + "_"):
            return class_name

    raise ValueError(
        f"无法识别图片类别：{image_path.name}"
    )


# ==========================================
# 五、检查 YOLO 标签
# ==========================================

def validate_label(label_path):
    """
    检查 YOLO TXT 文件格式和坐标。

    每一行格式：
    class_id x_center y_center width height

    返回：
    当前 TXT 中各类别的目标框数量。
    """

    class_counter = Counter()

    lines = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    if not lines or not any(line.strip() for line in lines):
        raise ValueError(
            f"标签文件为空：{label_path.name}"
        )

    for line_number, line in enumerate(lines, start=1):

        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"{label_path.name} 第 {line_number} 行格式错误"
            )

        try:

            class_id = int(parts[0])

            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])

        except ValueError:

            raise ValueError(
                f"{label_path.name} 第 {line_number} 行数据无法解析"
            )

        if not 0 <= class_id < len(CLASS_NAMES):
            raise ValueError(
                f"{label_path.name} 类别编号异常：{class_id}"
            )

        values = [
            x_center,
            y_center,
            width,
            height
        ]

        if not all(math.isfinite(v) for v in values):
            raise ValueError(
                f"{label_path.name} 存在非有限坐标"
            )

        if not all(0 <= v <= 1 for v in values):
            raise ValueError(
                f"{label_path.name} 存在归一化坐标异常"
            )

        if width <= 0 or height <= 0:
            raise ValueError(
                f"{label_path.name} 边界框宽高异常"
            )

        class_counter[class_id] += 1

    return class_counter


# ==========================================
# 六、读取并检查全部数据
# ==========================================

def load_dataset():

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"找不到图片目录：{IMAGE_DIR}"
        )

    if not LABEL_DIR.exists():
        raise FileNotFoundError(
            f"找不到标签目录：{LABEL_DIR}"
        )

    image_files = sorted([
        p for p in IMAGE_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_SUFFIXES
    ])

    label_files = sorted(
        LABEL_DIR.glob("*.txt")
    )

    image_stems = [p.stem.lower() for p in image_files]
    label_stems = [p.stem.lower() for p in label_files]

    # 检查重复文件名
    if len(image_stems) != len(set(image_stems)):
        raise ValueError("图片目录存在重复文件名")

    if len(label_stems) != len(set(label_stems)):
        raise ValueError("标签目录存在重复文件名")

    image_map = {
        p.stem.lower(): p
        for p in image_files
    }

    label_map = {
        p.stem.lower(): p
        for p in label_files
    }

    # 检查图片和标签是否一一对应
    missing_labels = set(image_map) - set(label_map)

    missing_images = set(label_map) - set(image_map)

    if missing_labels or missing_images:

        raise ValueError(
            f"图片缺少标签：{len(missing_labels)}，"
            f"标签缺少图片：{len(missing_images)}"
        )

    dataset = defaultdict(list)

    object_statistics = {}

    print(f"发现图片：{len(image_files)}")
    print(f"发现标签：{len(label_files)}")

    # 按图片类别分组
    for index, image_path in enumerate(image_files, start=1):

        class_name = get_image_class(image_path)

        label_path = label_map[image_path.stem.lower()]

        # 检查标签
        object_counter = validate_label(label_path)

        dataset[class_name].append(
            (image_path, label_path)
        )

        object_statistics[image_path.stem.lower()] = object_counter

        if index % 300 == 0:
            print(
                f"数据检查进度：{index}/{len(image_files)}"
            )

    # 检查六种类别是否齐全
    for class_name in CLASS_NAMES:

        if not dataset[class_name]:
            raise ValueError(
                f"数据集中缺少类别：{class_name}"
            )

    return dataset, object_statistics


# ==========================================
# 七、分层随机划分
# ==========================================

def split_by_class(dataset):

    rng = random.Random(RANDOM_SEED)

    split_data = {
        "train": [],
        "val": [],
        "test": []
    }

    print("\n开始分层随机划分...")
    print("-" * 50)

    for class_name in CLASS_NAMES:

        samples = list(dataset[class_name])

        # 对每个类别单独随机打乱
        rng.shuffle(samples)

        total = len(samples)

        train_count = round(total * TRAIN_RATIO)

        val_count = round(total * VAL_RATIO)

        test_count = total - train_count - val_count

        # 分别切分
        train_samples = samples[:train_count]

        val_samples = samples[
            train_count:train_count + val_count
        ]

        test_samples = samples[
            train_count + val_count:
        ]

        split_data["train"].extend(train_samples)

        split_data["val"].extend(val_samples)

        split_data["test"].extend(test_samples)

        print(
            f"{class_name:<18} "
            f"总数：{total:<4} "
            f"训练：{len(train_samples):<4} "
            f"验证：{len(val_samples):<4} "
            f"测试：{len(test_samples)}"
        )

    # 再分别打乱每个数据集的顺序
    for split_name in split_data:

        rng.shuffle(split_data[split_name])

    return split_data


# ==========================================
# 八、检查输出目录，防止覆盖旧数据
# ==========================================

def check_output_directory():

    output_dirs = [
        OUTPUT_IMAGE_DIR,
        OUTPUT_LABEL_DIR
    ]

    for directory in output_dirs:

        if directory.exists():

            existing_files = [
                p for p in directory.rglob("*")
                if p.is_file()
            ]

            if existing_files:

                raise FileExistsError(
                    f"输出目录已经存在文件：{directory}\n"
                    "为防止覆盖旧数据，请先检查并清理旧的划分结果。"
                )


# ==========================================
# 九、复制图片和标签
# ==========================================

def copy_dataset(split_data):

    image_statistics = Counter()

    object_statistics = {
        split: Counter()
        for split in split_data
    }

    total_copied = 0

    for split_name, samples in split_data.items():

        image_output = (
            OUTPUT_IMAGE_DIR / split_name
        )

        label_output = (
            OUTPUT_LABEL_DIR / split_name
        )

        image_output.mkdir(
            parents=True,
            exist_ok=True
        )

        label_output.mkdir(
            parents=True,
            exist_ok=True
        )

        print(f"\n正在复制 {split_name} 数据集...")

        for image_path, label_path in samples:

            # 复制图片
            shutil.copy2(
                image_path,
                image_output / image_path.name
            )

            # 复制对应标签
            shutil.copy2(
                label_path,
                label_output / label_path.name
            )

            image_class = get_image_class(image_path)

            image_statistics[split_name] += 1

            # 统计实际目标框类别数量
            label_counter = validate_label(label_path)

            object_statistics[split_name].update(
                label_counter
            )

            total_copied += 1

        print(
            f"{split_name} 复制完成：{len(samples)} 张"
        )

    print(
        f"\n图片和标签复制完成，总计：{total_copied} 张"
    )

    return image_statistics, object_statistics


# ==========================================
# 十、生成划分报告
# ==========================================

def save_report(
    split_data,
    image_statistics,
    object_statistics
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    lines = []

    lines.append("NEU-DET 数据集划分报告")
    lines.append("=" * 60)

    lines.append(f"随机种子：{RANDOM_SEED}")

    lines.append(
        f"划分比例：{TRAIN_RATIO:.0%} / "
        f"{VAL_RATIO:.0%} / {TEST_RATIO:.0%}"
    )

    lines.append("")
    lines.append("一、数据集划分统计")
    lines.append("-" * 60)

    for split_name in ["train", "val", "test"]:

        lines.append(
            f"{split_name.upper()}："
            f"{image_statistics[split_name]} 张图片"
        )

    total_images = sum(image_statistics.values())

    total_objects = sum(
        sum(counter.values())
        for counter in object_statistics.values()
    )

    lines.append(f"\n图片总数：{total_images}")
    lines.append(f"目标框总数：{total_objects}")

    lines.append("")
    lines.append("二、各类别图片分布")
    lines.append("-" * 60)

    csv_rows = []

    for class_name in CLASS_NAMES:

        class_counts = {
            "train": 0,
            "val": 0,
            "test": 0
        }

        for split_name, samples in split_data.items():

            for image_path, label_path in samples:

                if get_image_class(image_path) == class_name:

                    class_counts[split_name] += 1

        lines.append(
            f"{class_name:<18} "
            f"Train：{class_counts['train']:<4} "
            f"Val：{class_counts['val']:<4} "
            f"Test：{class_counts['test']}"
        )

        for split_name in ["train", "val", "test"]:

            csv_rows.append([
                split_name,
                class_name,
                class_counts[split_name],
                object_statistics[split_name][
                    CLASS_TO_ID[class_name]
                ]
            ])

    lines.append("")
    lines.append("三、各数据集目标框分布")
    lines.append("-" * 60)

    for split_name in ["train", "val", "test"]:

        lines.append(f"\n{split_name.upper()}：")

        for class_id, class_name in enumerate(CLASS_NAMES):

            lines.append(
                f"  {class_name}: "
                f"{object_statistics[split_name][class_id]}"
            )

        lines.append(
            f"  目标框总数："
            f"{sum(object_statistics[split_name].values())}"
        )

    lines.append("")
    lines.append("四、检查结论")
    lines.append("-" * 60)

    # 检查总数量
    if (
        total_images == 1800
        and total_objects == 4189
        and sum(image_statistics.values()) == sum(
            len(samples)
            for samples in split_data.values()
        )
    ):

        lines.append("数据集划分数量检查通过！")

    else:

        lines.append("数据集划分数量异常，请检查！")

    # 保存 TXT 报告
    report_path = (
        REPORT_DIR / "split_report.txt"
    )

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    # 保存 CSV 报告
    csv_path = (
        REPORT_DIR / "split_distribution.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "数据集",
            "缺陷类别",
            "图片数量",
            "目标框数量"
        ])

        writer.writerows(csv_rows)

    print("\n" + "\n".join(lines))

    print("\n报告保存位置：")
    print(report_path)
    print(csv_path)


# ==========================================
# 十一、主程序
# ==========================================

def main():

    print("=" * 60)
    print("NEU-DET 数据集分层随机划分程序")
    print("=" * 60)

    # 1. 检查数据
    dataset, object_statistics = load_dataset()

    total_images = sum(
        len(samples)
        for samples in dataset.values()
    )

    print(f"\n数据集总图片数量：{total_images}")

    # 2. 分层随机划分
    split_data = split_by_class(dataset)

    # 3. 防止覆盖原有数据
    check_output_directory()

    # 4. 复制图片和标签
    image_statistics, object_statistics = copy_dataset(
        split_data
    )

    # 5. 保存报告
    save_report(
        split_data,
        image_statistics,
        object_statistics
    )

    print("\n" + "=" * 60)
    print("NEU-DET 数据集划分完成！")
    print("=" * 60)


if __name__ == "__main__":

    main()
