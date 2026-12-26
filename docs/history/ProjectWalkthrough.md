# NEU-DET 钢材表面缺陷检测讲解提纲

本次课程实验使用 **YOLOv5x、8∶1∶1 划分、魔搭 CPU**。现场可直接打开[离线讲解页](../cloud_results/YOLOv5x_811/验证讲解.html)，技术细节见[实验分析与后续对照方案](../cloud_results/YOLOv5x_811/验证记录.md)。讲代码时可依次查看[标注转换与分层划分](../yolov5x_811/prepare.py)、[增强配置](../yolov5x_811/hyp.neu.yaml)、[训练与评估入口](../yolov5x_811/run.py)以及[检测网络结构](../yolov5/models/yolov5x.yaml)。

## 历史对照 · YOLOv5n

在本机用 PyCharm 或 VS Code 打开项目。下方文件链接指向原项目中已经保存的材料，打开 Markdown 预览即可讲解，无需运行模型。云端下载的实验要单独标注实验名，避免将基线指标误作新模型的结果。

## 1. 任务和数据

模型需要找出钢材表面的缺陷区域，并判断它属于龟裂、夹杂物、斑块、麻点表面、轧入氧化皮还是划痕。同一张图可以有多个目标。打开[类别配置](../project_configs/NEU-DET.yaml)说明类别编号由 0 到 5。

原始数据包含 1,800 张 200 × 200 图片。先用[检查脚本](../project_scripts/inspect_dataset.py)检查图像与 XML 的对应关系，再用[转换脚本](../project_scripts/convert_voc_to_yolo.py)将框的四个边界换成归一化的中心坐标和宽高。

以 [crazing_1.xml](../datasets/NEU-DET/raw/NEU-DET/ANNOTATIONS/crazing_1.xml) 为例，左上角是 (2, 2)，右下角是 (193, 194)。横向中心为 (2 + 193) ÷ 2 ÷ 200 = 0.4875，宽为 (193 − 2) ÷ 200 = 0.955。对照[转换后的 TXT](../datasets/NEU-DET/processed/yolo/labels_all/crazing_1.txt)即可说明五列的意义。

[查看标签总览](../results/label_visualization/contact_sheet.jpg)时说明这些框来自人工标注。[可视化脚本](../project_scripts/visualize_labels.py)把归一化坐标还原到图片上，便于检查转换。

## 2. 如何划分、训练和选择模型

- [划分脚本](../project_scripts/split_dataset.py)按文件名前缀分层，固定随机种子 42。训练、验证、测试分别有 1,260、270、270 张图片。详见[划分报告](../results/dataset_split/split_report.txt)。
- [基线训练脚本](../project_scripts/train_baseline.py)用预训练的 YOLOv5n 微调六类检测器。基线输入尺寸为 640，批量为 8，共训练 100 轮。可打开[模型结构](../yolov5/models/yolov5n.yaml)指出 P3、P4、P5 三个尺度的检测头。
- [训练曲线](../results/training_performance/neu_yolov5n_baseline_epoch_performance.png)标出了 mAP@0.5 的峰值，出现在第 100 轮。YOLOv5 根据[综合评分](../yolov5/utils/metrics.py)选出权重，mAP@0.5 占 10%，mAP@0.5:0.95 占 90%。按[逐轮记录](../runs/train/neu_yolov5n_baseline/results.csv)计算，第 98 轮综合评分最高。CSV 的 epoch 从 0 开始。

## 3. 如何解释结果

打开[测试集标注](../runs/test/neu_yolov5n_test/val_batch0_labels.jpg)和[预测结果](../runs/test/neu_yolov5n_test/val_batch0_pred.jpg)并排比较，再展示 [PR 曲线](../runs/test/neu_yolov5n_test/PR_curve.png)和[混淆矩阵](../runs/test/neu_yolov5n_test/confusion_matrix.png)。YOLOv5 的预览文件统一用 val_batch 命名，这组文件来自 `runs/test`。

本机既有基线的测试集复测结果为 mAP@0.5 75.10%，mAP@0.5:0.95 40.35%。前者在 IoU 为 0.5 时计算六类平均 AP，后者还纳入更严格的定位标准。划痕 AP@0.5 为 92.79%，龟裂只有 42.80%。下一步需要重点分析龟裂漏检和轧入氧化皮误报。

现有数据的 4,189 条框记录中有 3 条重复，YOLOv5 加载时会去重。训练集的 patches_101 和验证集的 patches_105 图像内容相同，打包保留了原始划分，便于复现。后续严谨对比实验应先修正划分并重新建立基线。现有数据没有无缺陷样本，暂时无法据此判断正常钢材的误报率。

## 4. 代码与云端实验怎样对应

打开[魔搭入口](../project_scripts/modelscope_run.py)。`demo` 调用 `detect.py`，`val` 与 `test` 调用 `val.py` 并传入不同数据分区，`train` 调用 `train.py`。可对照[原测试脚本](../project_scripts/evaluate_test.py)解释云端如何指定新的检查点。每个结果包中的 `run.log` 记录了设备、权重和实际命令。现场网络不稳定时，直接展示已经下载的图片和日志。
