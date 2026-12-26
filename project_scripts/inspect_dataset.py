
"""
项目名称：基于 YOLOv5 v7.0 的工业表面缺陷检测
文件名称：inspect_dataset.py

功能：
1. 统计 JPG 图片和 XML 标注数量
2. 检查图片与 XML 是否一一对应
3. 解析 XML 标注文件
4. 统计六种缺陷类别
5. 检查边界框坐标是否合法
6. 检查图片文件是否损坏
7. 生成数据集检查报告
"""

from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET
import csv


# ==========================================
# 一、路径配置
# ==========================================

# 当前项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 原始数据集目录
DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "NEU-DET"
    / "raw"
    / "NEU-DET"
)

# 图片目录
IMAGE_DIR = DATASET_ROOT / "IMAGES"

# XML 标注目录
ANNOTATION_DIR = DATASET_ROOT / "ANNOTATIONS"

# 检查报告保存目录
REPORT_DIR = PROJECT_ROOT / "results" / "dataset_inspection"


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


def normalize_class_name(name):
    """统一类别名称，方便比较"""

    return (
        name.strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


CLASS_MAP = {
    normalize_class_name(name): name
    for name in CLASS_NAMES
}


# ==========================================
# 三、检查数据集目录
# ==========================================

def check_directories():

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"找不到图片目录：{IMAGE_DIR}"
        )

    if not ANNOTATION_DIR.exists():
        raise FileNotFoundError(
            f"找不到 XML 目录：{ANNOTATION_DIR}"
        )

    print("数据集目录检查通过！")


# ==========================================
# 四、读取图片和 XML 文件
# ==========================================

def get_dataset_files():

    images = [
        p for p in IMAGE_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() in [".jpg", ".jpeg"]
    ]

    xml_files = [
        p for p in ANNOTATION_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".xml"
    ]

    return images, xml_files


# ==========================================
# 五、检查图片文件
# ==========================================

def check_images(images):

    invalid_images = []

    for image in images:

        try:
            if image.stat().st_size == 0:
                invalid_images.append(
                    (image.name, "文件为空")
                )
                continue

            with image.open("rb") as f:
                header = f.read(3)

            # JPG 文件通常以 FF D8 FF 开头
            if header != b"\xff\xd8\xff":
                invalid_images.append(
                    (image.name, "JPG 文件头异常")
                )

        except OSError as e:
            invalid_images.append(
                (image.name, str(e))
            )

    return invalid_images


# ==========================================
# 六、检查 XML 标注
# ==========================================

def inspect_xml(xml_path, class_counter):

    result = {
        "object_count": 0,
        "issues": [],
        "unknown_classes": [],
        "image_classes": set()
    }

    try:

        tree = ET.parse(xml_path)
        root = tree.getroot()

    except (ET.ParseError, OSError) as e:

        result["issues"].append(
            f"{xml_path.name}: XML 解析失败：{e}"
        )

        return result

    # 读取图片尺寸
    size = root.find("size")

    if size is None:

        width = None
        height = None

        result["issues"].append(
            f"{xml_path.name}: 缺少图片尺寸信息"
        )

    else:

        try:
            width = float(size.findtext("width"))
            height = float(size.findtext("height"))

            if width <= 0 or height <= 0:
                raise ValueError("图片宽高必须大于 0")

        except (TypeError, ValueError):

            width = None
            height = None

            result["issues"].append(
                f"{xml_path.name}: 图片尺寸无效"
            )

    # 读取所有目标
    objects = root.findall("object")

    if not objects:

        result["issues"].append(
            f"{xml_path.name}: 没有 object 标注"
        )

    for obj in objects:

        result["object_count"] += 1

        # 1. 读取类别
        class_name = obj.findtext("name", "")

        class_name = normalize_class_name(class_name)

        if class_name not in CLASS_MAP:

            result["unknown_classes"].append(
                f"{xml_path.name}: 未知类别 {class_name}"
            )

        else:

            display_name = CLASS_MAP[class_name]

            class_counter[display_name] += 1

            result["image_classes"].add(display_name)

        # 2. 读取边界框
        box = obj.find("bndbox")

        if box is None:

            result["issues"].append(
                f"{xml_path.name}: 缺少 bndbox"
            )

            continue

        try:

            xmin = float(box.findtext("xmin"))
            ymin = float(box.findtext("ymin"))
            xmax = float(box.findtext("xmax"))
            ymax = float(box.findtext("ymax"))

        except (TypeError, ValueError):

            result["issues"].append(
                f"{xml_path.name}: 边界框坐标缺失或无效"
            )

            continue

        # 3. 检查边界框宽高
        if xmax <= xmin or ymax <= ymin:

            result["issues"].append(
                f"{xml_path.name}: 边界框宽高异常"
            )

            continue

        # 4. 检查坐标是否超出图片范围
        if width is not None and height is not None:

            if (
                xmin < 0
                or ymin < 0
                or xmax > width
                or ymax > height
            ):

                result["issues"].append(
                    f"{xml_path.name}: 边界框超出图片范围"
                )

    return result


# ==========================================
# 七、检查图片与 XML 是否对应
# ==========================================

def check_file_matching(images, xml_files):

    image_stems = [
        image.stem.lower()
        for image in images
    ]

    xml_stems = [
        xml.stem.lower()
        for xml in xml_files
    ]

    image_set = set(image_stems)
    xml_set = set(xml_stems)

    missing_xml = sorted(image_set - xml_set)

    missing_images = sorted(xml_set - image_set)

    duplicate_images = [
        name for name, count in Counter(image_stems).items()
        if count > 1
    ]

    duplicate_xml = [
        name for name, count in Counter(xml_stems).items()
        if count > 1
    ]

    return (
        missing_xml,
        missing_images,
        duplicate_images,
        duplicate_xml
    )


# ==========================================
# 八、生成检查报告
# ==========================================

def save_report(
    images,
    xml_files,
    invalid_images,
    class_counter,
    total_objects,
    xml_issues,
    unknown_classes,
    matching_result
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        missing_xml,
        missing_images,
        duplicate_images,
        duplicate_xml
    ) = matching_result

    report = []

    report.append("NEU-DET 数据集检查报告")
    report.append("=" * 50)

    report.append(
        f"图片数量：{len(images)}"
    )

    report.append(
        f"XML 数量：{len(xml_files)}"
    )

    report.append(
        f"目标标注总数：{total_objects}"
    )

    report.append("")
    report.append("一、类别分布")
    report.append("-" * 50)

    for name in CLASS_NAMES:

        report.append(
            f"{name}: {class_counter[name]}"
        )

    report.append("")
    report.append("二、文件匹配检查")
    report.append("-" * 50)

    report.append(
        f"图片缺少 XML：{len(missing_xml)}"
    )

    report.append(
        f"XML 缺少图片：{len(missing_images)}"
    )

    report.append(
        f"重复图片文件名：{len(duplicate_images)}"
    )

    report.append(
        f"重复 XML 文件名：{len(duplicate_xml)}"
    )

    report.append("")
    report.append("三、文件和标注异常")
    report.append("-" * 50)

    report.append(
        f"异常 JPG 文件：{len(invalid_images)}"
    )

    report.append(
        f"XML 标注异常：{len(xml_issues)}"
    )

    report.append(
        f"未知类别数量：{len(unknown_classes)}"
    )

    report.extend(
        f"  {name}: {reason}"
        for name, reason in invalid_images
    )

    report.extend(
        f"  {issue}"
        for issue in xml_issues
    )

    report.extend(
        f"  {issue}"
        for issue in unknown_classes
    )

    report.append("")
    report.append("四、检查结论")
    report.append("-" * 50)

    if (
        len(images) == 1800
        and len(xml_files) == 1800
        and not missing_xml
        and not missing_images
        and not duplicate_images
        and not duplicate_xml
        and not invalid_images
        and not xml_issues
        and not unknown_classes
        and all(class_counter[name] > 0 for name in CLASS_NAMES)
    ):

        report.append("数据集基础检查通过！")

    else:

        report.append(
            "发现异常，请根据上面的报告进一步检查。"
        )

    # 保存 TXT 报告
    report_path = REPORT_DIR / "dataset_report.txt"

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    # 保存类别统计 CSV
    csv_path = REPORT_DIR / "class_distribution.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "类别编号",
            "类别名称",
            "目标标注数量"
        ])

        for index, name in enumerate(CLASS_NAMES):

            writer.writerow([
                index,
                name,
                class_counter[name]
            ])

    print("\n检查报告已保存：")
    print(report_path)

    print("类别统计已保存：")
    print(csv_path)

    print("\n" + "\n".join(report))


# ==========================================
# 九、主程序
# ==========================================

def main():

    print("=" * 50)
    print("NEU-DET 数据集检查程序")
    print("=" * 50)

    check_directories()

    images, xml_files = get_dataset_files()

    print(f"\nJPG 图片数量：{len(images)}")
    print(f"XML 标注数量：{len(xml_files)}")

    # 检查图片
    invalid_images = check_images(images)

    print(
        f"异常图片数量：{len(invalid_images)}"
    )

    # 检查图片和 XML 匹配关系
    matching_result = check_file_matching(
        images,
        xml_files
    )

    # 统计类别
    class_counter = Counter()

    total_objects = 0
    xml_issues = []
    unknown_classes = []

    for index, xml_path in enumerate(xml_files):

        result = inspect_xml(
            xml_path,
            class_counter
        )

        total_objects += result["object_count"]

        xml_issues.extend(result["issues"])

        unknown_classes.extend(
            result["unknown_classes"]
        )

        if (index + 1) % 300 == 0:

            print(
                f"XML 检查进度：{index + 1}/{len(xml_files)}"
            )

    # 保存报告
    save_report(
        images,
        xml_files,
        invalid_images,
        class_counter,
        total_objects,
        xml_issues,
        unknown_classes,
        matching_result
    )


if __name__ == "__main__":

    main()
