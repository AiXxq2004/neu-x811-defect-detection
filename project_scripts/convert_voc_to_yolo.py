
"""
项目名称：基于 YOLOv5 v7.0 的工业表面缺陷检测
文件名称：convert_voc_to_yolo.py

功能：
1. 读取 NEU-DET 的 VOC XML 标注
2. 将六种缺陷转换成 YOLO 类别编号
3. 将 VOC 坐标转换成 YOLO 归一化坐标
4. 为每个 XML 生成一个 TXT 文件
5. 检查转换过程中的异常
6. 生成转换统计报告

注意：
本程序只转换标签，不复制图片，不进行数据集划分。
"""

from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET


# ==========================================
# 一、项目路径配置
# ==========================================

# 自动获取项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 原始数据集路径
DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "NEU-DET"
    / "raw"
    / "NEU-DET"
)

# XML 标注目录
ANNOTATION_DIR = DATASET_ROOT / "ANNOTATIONS"

# 原始图片目录
IMAGE_DIR = DATASET_ROOT / "IMAGES"

# YOLO 标签输出目录
OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "NEU-DET"
    / "processed"
    / "yolo"
    / "labels_all"
)

# 转换报告目录
REPORT_DIR = (
    PROJECT_ROOT
    / "results"
    / "dataset_conversion"
)


# ==========================================
# 二、类别配置
# ==========================================

# 类别顺序必须与后续 data.yaml 保持一致
CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]

# 类别名称与编号的映射关系
CLASS_TO_ID = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}


# ==========================================
# 三、读取 XML 并转换坐标
# ==========================================

def convert_xml(xml_path):
    """
    读取一个 XML 文件，并转换成 YOLO 标签。

    返回：
        labels：YOLO 格式标签列表
        class_counter：当前 XML 中各类别目标数量
    """

    tree = ET.parse(xml_path)
    root = tree.getroot()

    # 读取图片尺寸
    size = root.find("size")

    if size is None:
        raise ValueError("XML 缺少 size 节点")

    width = float(size.findtext("width"))
    height = float(size.findtext("height"))

    if width <= 0 or height <= 0:
        raise ValueError("图片宽度或高度无效")

    labels = []
    class_counter = Counter()

    # 遍历 XML 中的所有目标
    for obj in root.findall("object"):

        # 1. 读取类别名称
        class_name = obj.findtext("name", "").strip()

        # 2. 查询类别编号
        if class_name not in CLASS_TO_ID:
            raise ValueError(
                f"未知类别：{class_name}"
            )

        class_id = CLASS_TO_ID[class_name]

        # 3. 读取边界框
        bndbox = obj.find("bndbox")

        if bndbox is None:
            raise ValueError("缺少 bndbox 节点")

        xmin = float(bndbox.findtext("xmin"))
        ymin = float(bndbox.findtext("ymin"))
        xmax = float(bndbox.findtext("xmax"))
        ymax = float(bndbox.findtext("ymax"))

        # 4. 检查边界框是否合法
        if xmax <= xmin or ymax <= ymin:
            raise ValueError("边界框宽度或高度异常")

        if (
            xmin < 0
            or ymin < 0
            or xmax > width
            or ymax > height
        ):
            raise ValueError("边界框超出图片范围")

        # 5. VOC 坐标转换为 YOLO 中心点坐标
        x_center = (xmin + xmax) / 2.0 / width
        y_center = (ymin + ymax) / 2.0 / height

        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height

        # 6. 检查归一化坐标
        values = [
            x_center,
            y_center,
            box_width,
            box_height
        ]

        if not all(0 <= value <= 1 for value in values):
            raise ValueError("YOLO 归一化坐标异常")

        # 7. 拼接 YOLO 标签
        label = (
            f"{class_id} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{box_width:.6f} "
            f"{box_height:.6f}"
        )

        labels.append(label)

        class_counter[class_name] += 1

    return labels, class_counter


# ==========================================
# 四、检查图片与 XML 是否匹配
# ==========================================

def check_matching(xml_files):

    image_stems = {
        image.stem.lower()
        for image in IMAGE_DIR.iterdir()
        if image.is_file()
        and image.suffix.lower() in [".jpg", ".jpeg"]
    }

    missing_images = []

    for xml in xml_files:

        if xml.stem.lower() not in image_stems:
            missing_images.append(xml.name)

    return missing_images


# ==========================================
# 五、生成转换报告
# ==========================================

def save_report(
    xml_count,
    label_count,
    total_objects,
    class_counter,
    errors,
    missing_images
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    lines = []

    lines.append("NEU-DET VOC 转 YOLO 转换报告")
    lines.append("=" * 50)

    lines.append(f"XML 文件数量：{xml_count}")
    lines.append(f"成功生成 TXT：{label_count}")
    lines.append(f"目标框总数量：{total_objects}")

    lines.append("")
    lines.append("一、六种缺陷目标数量")
    lines.append("-" * 50)

    for index, name in enumerate(CLASS_NAMES):

        lines.append(
            f"类别 {index} | {name}: "
            f"{class_counter[name]}"
        )

    lines.append("")
    lines.append("二、异常统计")
    lines.append("-" * 50)

    lines.append(
        f"缺少对应图片：{len(missing_images)}"
    )

    lines.append(
        f"转换异常：{len(errors)}"
    )

    for error in missing_images:
        lines.append(f"缺少图片：{error}")

    for error in errors:
        lines.append(f"转换失败：{error}")

    lines.append("")
    lines.append("三、转换结论")
    lines.append("-" * 50)

    if (
        xml_count == 1800
        and label_count == 1800
        and total_objects == 4189
        and not errors
        and not missing_images
        and all(class_counter[name] > 0 for name in CLASS_NAMES)
    ):

        lines.append("VOC 转 YOLO 转换通过！")

    else:

        lines.append("转换存在异常，请检查报告。")

    report_path = (
        REPORT_DIR / "conversion_report.txt"
    )

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\n" + "\n".join(lines))

    print("\n转换报告已保存：")
    print(report_path)


# ==========================================
# 六、主程序
# ==========================================

def main():

    print("=" * 50)
    print("NEU-DET VOC XML 转 YOLO TXT")
    print("=" * 50)

    # 检查目录
    if not ANNOTATION_DIR.exists():
        raise FileNotFoundError(
            f"找不到 XML 目录：{ANNOTATION_DIR}"
        )

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"找不到图片目录：{IMAGE_DIR}"
        )

    # 创建输出目录
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 获取全部 XML
    xml_files = sorted(
        ANNOTATION_DIR.glob("*.xml")
    )

    print(f"\n发现 XML 文件：{len(xml_files)}")

    # 检查图片匹配情况
    missing_images = check_matching(xml_files)

    print(
        f"缺少对应图片：{len(missing_images)}"
    )

    # 初始化统计
    class_counter = Counter()
    errors = []
    label_count = 0
    total_objects = 0

    # 逐个 XML 进行转换
    for index, xml_path in enumerate(xml_files):

        try:

            # 转换当前 XML
            labels, current_counter = convert_xml(
                xml_path
            )

            # 生成对应 TXT 文件名
            txt_path = (
                OUTPUT_DIR
                / f"{xml_path.stem}.txt"
            )

            # 写入 YOLO 标签
            txt_path.write_text(
                "\n".join(labels),
                encoding="utf-8"
            )

            label_count += 1

            total_objects += len(labels)

            class_counter.update(current_counter)

        except (ET.ParseError, OSError, ValueError) as e:

            errors.append(
                f"{xml_path.name}: {e}"
            )

        # 显示转换进度
        if (index + 1) % 300 == 0:

            print(
                f"转换进度：{index + 1}/{len(xml_files)}"
            )

    # 保存转换报告
    save_report(
        len(xml_files),
        label_count,
        total_objects,
        class_counter,
        errors,
        missing_images
    )


if __name__ == "__main__":

    main()
