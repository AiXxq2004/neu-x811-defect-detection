# NEU-DET 钢材缺陷检测 · YOLOv5x

本机只保存文件、查看图表和讲解。所有命令都在 **魔搭 Code Editor 的终端** 执行。新实验的云端目录为 `/mnt/workspace/NEU_X811`，与旧版 `CV_Project` 分开。

## 在魔搭 DSW-CPU 上开始

沿用[魔搭 Notebook](https://modelscope.cn/my/mynotebook)的 CPU 实例和镜像中的 PyTorch、torchvision。截图中的 Python 3.11 和 PyTorch 2.3.1+cpu 可以作为起点。先查看实例剩余时间和磁盘空间，训练中的检查点包含模型、滑动平均模型及优化器，建议至少预留 4 GB 磁盘。CPU 训练速度受实例核数、内存和负载影响。

**首次上传**　只需把本机项目根目录的 `NEU_X811_CPU.zip` 上传到魔搭 `/mnt/workspace`，可在左侧资源管理器右键选择上传，参见[DSW 文件传输说明](https://help.aliyun.com/zh/pai/upload-or-download-data-files)。包内含原图、XML、YOLOv5 源码和官方 X 权重。在魔搭终端执行以下命令。

```bash
cd /mnt/workspace &&
mkdir NEU_X811 &&
python -m zipfile -e NEU_X811_CPU.zip NEU_X811 &&
cd NEU_X811 &&
bash yolov5x_811/start.sh train --device cpu --pause-after 1
```

**已经上传旧版 X 包**　如有 `NEU_YOLOv5x_811.zip` 或已将其解压至 `NEU_X811`，只需上传 `NEU_X811_CPU_update.zip` 到 `/mnt/workspace`，改用下面这组命令。更新包会替换入口脚本、依赖清单和本文档。旧版 YOLOv5n 的 `CV_Project_ModelScope.zip` 缺少 X 权重和原始数据，只有它时请走首次上传流程。

```bash
cd /mnt/workspace &&
if [ ! -d NEU_X811 ]; then
  mkdir NEU_X811 && python -m zipfile -e NEU_YOLOv5x_811.zip NEU_X811
fi &&
cd NEU_X811 &&
python -m zipfile -e ../NEU_X811_CPU_update.zip . &&
bash yolov5x_811/start.sh train --device cpu --pause-after 1
```

新入口会准备依赖、检查 NMS、将 VOC 转为 YOLO、校验划分和权重。看到 CPU 型号、`1440 / 180 / 180` 划分统计、权重迁移信息、`AutoAnchor` 和第一个 epoch 的 loss 就表示已进入训练。预训练文件位于 `weights/yolov5x.pt`。终端中 `GPU_mem 0G` 在 CPU 模式下正常。

**用第一轮评估时间**　默认 CPU 实验名为 `x320_cpu`，计划共 10 轮。每轮训练 1,440 张，每批 2 张，共 720 批。第 20 批打印短时估计，第一轮结束打印含验证和保存的实际耗时，记录至 `runs/x320_cpu/epoch_times.csv`。预热时优化器更新较频繁，后续速度可能变动。第一轮指标仅供排查，短时间训练可能尚未收敛。

`--pause-after 1` 会在保存本轮的 `last.pt` 后暂停，保留优化器和原计划。**不要用 `--epochs 1` 代替**，正常结束会清理优化器。看到“已按计划暂停”后，根据剩余时间，在魔搭续训余下轮次。

```bash
cd /mnt/workspace/NEU_X811 &&
bash yolov5x_811/start.sh resume --device cpu
```

如果只够再完成一轮，给续训命令追加 `--pause-after 1`。也可以把 1 改为本次要跑的轮数。到达最后一轮会正常完成验证和打包。云端目录需保留，尤其是 `runs/x320_cpu/weights/last.pt`、`opt.yaml`、`experiment.json`、`best.pt` 及数据清单。若不确定实例关闭后文件能否保留，可在暂停时执行 `tar -cf /mnt/workspace/x320_resume.tar runs/x320_cpu datasets/neu_x811 logs` 并下载，恢复时在相同路径的完整项目根目录解包。最终结果 ZIP 不含续训状态。

## 中断和恢复

每次重新打开终端，先执行 `cd /mnt/workspace/NEU_X811`。按需要选择下表中的一条命令。

| 目的 | 魔搭命令 |
|---|---|
| 仅准备或检查划分，CPU 可用 | `bash yolov5x_811/start.sh prepare` |
| 只检查 CPU 环境、数据和权重 | `bash yolov5x_811/start.sh check --device cpu` |
| CPU 新实验，一次跑到结束 | `bash yolov5x_811/start.sh train --device cpu` |
| 从最后一个完整轮次继续 | `bash yolov5x_811/start.sh resume --device cpu` |
| CPU 内存不足时减小批量，新建实验 | `bash yolov5x_811/start.sh train --device cpu --name x320_b1 --batch 1 --pause-after 1` |
| 重新评估验证集 | `bash yolov5x_811/start.sh val --device cpu` |
| 方案确定后评估保留的测试集 | `bash yolov5x_811/start.sh test --device cpu` |
| 重新打包现有实验 | `bash yolov5x_811/start.sh pack --device cpu` |
| 有 CUDA GPU 时另建 x640 实验 | `bash yolov5x_811/start.sh train --device 0` |

如果换过实验名，续训、验证、测试和打包命令也要追加对应的 `--name`。例如 `bash yolov5x_811/start.sh resume --device cpu --name x320_b1`。中途退出只能从上一个完整的检查点恢复。如果第一轮尚未结束就中断，请用新实验名重启。续训会读取原实验设置，沿用原来的设备类型。

## 课程要求与实验设计

### 1. 标注、预处理与数据增强

- **标注来源**　使用本项目现有的 NEU-DET 原始 JPG 和 PASCAL VOC XML。程序检查图像尺寸、类别及坐标范围，对同张图中类别和坐标完全相同的框去重。XML 保留原状。不得将已有标注写为本人逐张重新标注。
- **人工复核**　若课程要求操作标注软件，在云端先运行 `prepare`，从 `datasets/neu_x811/annotation_review.zip` 取得六类各两张训练样本及 XML。在具备图形界面的标注环境打开 `images`，用 X-AnyLabeling 的 VOC 检测导入功能选择 `annotations`，复核类别和边界，导出 VOC XML 并留存操作截图。参考 [X-AnyLabeling 用户指南 §4.2](https://github.com/CVHub520/X-AnyLabeling/blob/main/docs/zh_cn/user_guide.md)。抽样复核与全量人工标注要分别记录。若有修订，在新的云实验目录内先替换相应原始 XML，再首次运行数据准备。
- **分层规则**　以文件名中的主缺陷类别分组，每类 300 张。固定种子 42，从原验证、测试名单分别抽取每类 30 张，其余每类 240 张用于训练。所有灰度像素相同的副本一律归入训练集。旧训练图不会进入新的评估集。原来的 270 张测试图中有一部分转入新训练集，以后不能再用旧测试集评价这个模型。
- **灰度处理**　把原图转换为灰度 PNG，读取时由 YOLOv5 转为三通道。保留原始 200 × 200 画面和坐标信息。每个框按类别编号、中心坐标和宽高写入同名 TXT，后四列归一化至 0 至 1。
- **在线增强**　训练集以 0.5 的概率启用 Mosaic。YOLOv5 的 `load_mosaic` 随机选择拼接中心，随后 `random_perspective` 将拼接图裁回目标尺寸，同步裁切和筛选框。另配置平移、缩放、水平翻转及 HSV 抖动。灰度图的色相、饱和度变化基本不起作用，亮度扰动是主要的光照增强。验证集和测试集不使用训练增强。可对照[超参数](hyp.neu.yaml)、[拼接实现](../yolov5/utils/dataloaders.py)和[增强实现](../yolov5/utils/augmentations.py)讲解。

| 数据分区 | 每个主类图片数 | 六类图片数 | 使用阶段 |
|---|---:|---:|---|
| 训练 | 240 | 1,440 | 梯度更新 |
| 验证 | 30 | 180 | 选择模型和调整参数 |
| 测试 | 30 | 180 | 最终方案评价 |

一张图中可以出现多个缺陷，甚至有多个类别。图片按主类均衡划分，目标框的各类数量由云端程序单独统计。已知的 `patches_101` 与 `patches_105` 应同在训练集。使用原始 XML 时，预计 4,189 条记录去掉 3 条完全重复的框，得到 4,186 条。以云端的 `audit.json` 为准。

### 2. 可行性分析

[YOLOv5 v7.0 官方模型表](https://github.com/ultralytics/yolov5/tree/v7.0#pretrained-checkpoints)中，640 输入的 COCO 版 YOLOv5x 约为 86.7 M 参数、205.7 GFLOPs。这里的检测头只有六类，最终报告从六类模型读取参数量，用 THOP 按本次设置的输入边长估算计算量。设备型号取自本次魔搭实例。

训练图平均亮度范围和各类别目标框宽高中位数保存在 `audit.json`。训练时保留 AutoAnchor，根据训练集尺寸分布评估锚框覆盖程度，结果见训练日志中的 BPR。BPR 只衡量锚框与目标形状的适配性，模型实际召回率看验证或测试指标。

评估采用单张 FP32 输入，按 YOLOv5 验证器实际补边设置计时。报告分别给出模型前向、预处理与 NMS 的耗时。用 1,000 除以三阶段总毫秒数计算 FPS，和 30 FPS 目标比较。文件读取、解码、渲染、写盘不计入这项计时。

### 3. 模型选型与调优

选择 YOLOv5x v7.0 的 P3、P4、P5 三尺度检测结构，使用 [Ultralytics 官方 v7.0 权重](https://github.com/ultralytics/yolov5/releases/tag/v7.0)做迁移学习。配置文件显式指定 `models/yolov5x.yaml`，训练时按数据配置覆盖为 6 类。

| 设置 | CPU 初始实验 x320_cpu | 可选 GPU 实验 x640 |
|---|---|---|
| 输入边长 | 320 | 640 |
| 批量 | 2 | 显存达到 15 GiB 时为 4，否则为 2 |
| 训练范围 | 冻结主干模块 0 至 9 的参数，训练后续模块 | 更新全部参数 |
| 数据加载进程 | 0 | 最多 2 个训练加载进程 |
| 计划轮数 | 10 | 100 |

CPU 方案将每张输入的像素数降至 640 方案的四分之一，冻结主干参数以减少反向传播计算。仍需完成整个 YOLOv5x 的前向计算，实际加速比例要看计时。小缺陷定位和主干对钢材纹理的适应可能受影响。时间允许时可用新实验名对照 `--freeze 0` 或增加 `--imgsz`，每次只改一个因素。批量、轮数分别用 `--batch` 和 `--epochs` 指定。

两种方案都使用 SGD、初始学习率 0.01、早停耐心值 30。YOLOv5 按 0.1 × mAP@0.5 加 0.9 × mAP@0.5:0.95 保存最佳权重。优先检查龟裂的漏检以及轧入氧化皮的误报。

旧版 YOLOv5n 使用 7∶1.5∶1.5 划分，不能把两次指标的差值直接归因于模型大小。要做严格对照，两种模型都需要使用相同的新清单与评估流程。

## 下载和讲解

全部训练成功后，入口会对 `best.pt` 进行完整验证，并将结果打包到 `/mnt/workspace/NEU_X811/x320_cpu_results.zip`。自定义实验对应 `<实验名>_results.zip`。运行最终测试后，结果包会更新并保留先前验证目录。将 ZIP 下载到本机 `D:\Aicbl\CV_Project\cloud_results\YOLOv5x_811\`，单独解压。

| 讲解内容 | 包内文件 |
|---|---|
| 数据来源、划分、清理记录 | `datasets/neu_x811/audit.json`、`split.csv` |
| 训练参数与硬件 | `runs/x320_cpu/experiment.json`、`opt.yaml`、`hyp.yaml` |
| 数据增强样例 | `runs/x320_cpu/train_batch*.jpg` |
| 训练指标、逐轮耗时 | `runs/x320_cpu/results.csv`、`results.png`、`epoch_times.csv`、`completed.json`、`logs/` |
| 模型和性能分析 | `runs/x320_cpu/weights/best.pt`、`val_*/report.md`、`metrics.csv`、`summary.json` |
| 最终实验 | `runs/x320_cpu/test_*/` 下的报告、PR 曲线、混淆矩阵和标注对比图 |

上传包包含原始数据，结果包侧重保留最佳权重、实验记录、项目源码和图表。下载后不必在本机安装环境或运行模型。
