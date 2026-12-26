
"""
项目名称：基于 YOLOv5 v7.0 的工业表面缺陷检测
文件名称：visualize_labels.py

功能：
1. 随机抽取 NEU-DET 图片
2. 读取对应的 YOLO TXT 标签
3. 将归一化坐标还原为像素坐标
4. 绘制缺陷边界框
5. 显示类别编号和类别名称
6. 保存单张可视化图片
7. 生成图片总览
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import random
import math


# ==========================================
# 一、路径配置
# ==========================================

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

# YOLO 标签目录
LABEL_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "NEU-DET"
    / "processed"
    / "yolo"
    / "labels_all"
)

# 可视化结果保存目录
OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "label_visualization"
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

# 每种类别使用不同颜色
CLASS_COLORS = [
    (255, 60, 60),
    (60, 200, 255),
    (60, 220, 100),
    (255, 200, 40),
    (200, 80, 255),
    (255, 130, 40)
]

# 随机抽取图片数量
SAMPLE_COUNT = 12

# 固定随机种子，保证每次抽取结果一致
RANDOM_SEED = 42


# ==========================================
# 三、字体配置
# ==========================================

def get_font(size=12):

    # 优先使用 Windows Arial 字体
    font_path = Path("C:/Windows/Fonts/arial.ttf")

    if font_path.exists():

        return ImageFont.truetype(
            str(font_path),
            size
        )

    return ImageFont.load_default()


# ==========================================
# 四、读取 YOLO TXT 标签
# ==========================================

def read_yolo_labels(label_path):

    """
    读取 YOLO TXT 文件。

    每一行格式：
    类别编号 x_center y_center width height

    返回：
    labels = [
        (class_id, x_center, y_center, width, height)
    ]
    """

    labels = []

    lines = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    for line_number, line in enumerate(lines, start=1):

        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:

            raise ValueError(
                f"{label_path.name} 第 {line_number} 行格式错误"
            )

        class_id = int(parts[0])

        x_center = float(parts[1])
        y_center = float(parts[2])
        width = float(parts[3])
        height = float(parts[4])

        if not 0 <= class_id < len(CLASS_NAMES):

            raise ValueError(
                f"类别编号异常：{class_id}"
            )

        values = [
            x_center,
            y_center,
            width,
            height
        ]

        if not all(0 <= value <= 1 for value in values):

            raise ValueError(
                f"{label_path.name} 存在归一化坐标异常"
            )

        if width <= 0 or height <= 0:

            raise ValueError(
                f"{label_path.name} 存在无效边界框"
            )

        labels.append(
            (
                class_id,
                x_center,
                y_center,
                width,
                height
            )
        )

    return labels


# ==========================================
# 五、绘制目标检测框
# ==========================================

def draw_boxes(image, labels):

    """
    将 YOLO 归一化坐标还原为图片像素坐标。
    """

    image = image.convert("RGB")

    draw = ImageDraw.Draw(image)

    image_width, image_height = image.size

    font = get_font(12)

    for label in labels:

        (
            class_id,
            x_center,
            y_center,
            box_width,
            box_height
        ) = label

        # 1. YOLO 中心点坐标还原为像素坐标
        x_center *= image_width
        y_center *= image_height

        box_width *= image_width
        box_height *= image_height

        # 2. 计算左上角和右下角
        xmin = x_center - box_width / 2
        ymin = y_center - box_height / 2

        xmax = x_center + box_width / 2
        ymax = y_center + box_height / 2

        # 3. 限制在图片范围内
        xmin = max(0, min(xmin, image_width - 1))
        ymin = max(0, min(ymin, image_height - 1))

        xmax = max(0, min(xmax, image_width - 1))
        ymax = max(0, min(ymax, image_height - 1))

        # 4. 获取类别名称和颜色
        class_name = CLASS_NAMES[class_id]

        color = CLASS_COLORS[class_id]

        # 5. 绘制矩形框
        draw.rectangle(
            [
                xmin,
                ymin,
                xmax,
                ymax
            ],
            outline=color,
            width=2
        )

        # 6. 绘制类别名称
        text = f"{class_id}: {class_name}"

        text_bbox = draw.textbbox(
            (0, 0),
            text,
            font=font
        )

        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        text_y = max(0, ymin - text_height - 5)

        # 标签背景
        draw.rectangle(
            [
                xmin,
                text_y,
                xmin + text_width + 6,
                text_y + text_height + 4
            ],
            fill=color
        )

        draw.text(
            (xmin + 3, text_y + 2),
            text,
            fill=(0, 0, 0),
            font=font
        )

    return image


# ==========================================
# 六、生成总览图
# ==========================================

def create_contact_sheet(image_paths):

    """
    将多张检测结果拼接成一张总览图。
    """

    columns = 4

    rows = math.ceil(len(image_paths) / columns)

    cell_width = 400
    cell_height = 440

    sheet = Image.new(
        "RGB",
        (
            columns * cell_width,
            rows * cell_height
        ),
        (235, 235, 235)
    )

    draw = ImageDraw.Draw(sheet)

    title_font = get_font(18)

    for index, image_path in enumerate(image_paths):

        image = Image.open(image_path).convert("RGB")

        image = image.resize(
            (400, 400),
            Image.Resampling.NEAREST
        )

        x = (index % columns) * cell_width
        y = (index // columns) * cell_height

        sheet.paste(
            image,
            (x, y + 35)
        )

        draw.text(
            (x + 5, y + 8),
            image_path.name,
            fill=(0, 0, 0),
            font=title_font
        )

    return sheet


# ==========================================
# 七、主程序
# ==========================================

def main():

    print("=" * 50)
    print("NEU-DET YOLO 标签可视化检查")
    print("=" * 50)

    # 检查目录
    if not IMAGE_DIR.exists():

        raise FileNotFoundError(
            f"图片目录不存在：{IMAGE_DIR}"
        )

    if not LABEL_DIR.exists():

        raise FileNotFoundError(
            f"标签目录不存在：{LABEL_DIR}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 获取所有 JPG 图片
    image_files = sorted([
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg"]
    ])

    # 检查图片与标签是否对应
    valid_pairs = []

    missing_labels = []

    for image_path in image_files:

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if label_path.exists():

            valid_pairs.append(
                (image_path, label_path)
            )

        else:

            missing_labels.append(
                image_path.name
            )

    print(f"\n图片总数：{len(image_files)}")

    print(f"匹配成功：{len(valid_pairs)}")

    print(f"缺少标签：{len(missing_labels)}")

    # 随机抽取图片
    random.seed(RANDOM_SEED)

    sample_count = min(
        SAMPLE_COUNT,
        len(valid_pairs)
    )

    samples = random.sample(
        valid_pairs,
        sample_count
    )

    saved_images = []

    error_count = 0

    # 逐张绘制
    for index, (image_path, label_path) in enumerate(
        samples,
        start=1
    ):

        try:

            labels = read_yolo_labels(
                label_path
            )

            image = Image.open(
                image_path
            )

            result = draw_boxes(
                image,
                labels
            )

            # 保存单张图片
            output_path = (
                OUTPUT_DIR
                / f"result_{index:02d}_{image_path.name}"
            )

            result.save(output_path)

            saved_images.append(
                output_path
            )

            print(
                f"[{index}/{sample_count}] "
                f"{image_path.name} "
                f"目标数量：{len(labels)}"
            )

        except (OSError, ValueError) as e:

            error_count += 1

            print(
                f"处理失败：{image_path.name}，原因：{e}"
            )

    # 生成总览图
    if saved_images:

        contact_sheet = create_contact_sheet(
            saved_images
        )

        sheet_path = (
            OUTPUT_DIR
            / "contact_sheet.jpg"
        )

        contact_sheet.save(
            sheet_path,
            quality=95
        )

        print("\n总览图已保存：")
        print(sheet_path)

    print("\n" + "=" * 50)

    print("可视化检查完成！")

    print(f"成功生成：{len(saved_images)} 张")

    print(f"处理失败：{error_count} 张")

    print(f"输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":

    main()
