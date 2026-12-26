---
license: gpl-3.0
library_name: yolov5
pipeline_tag: object-detection
language:
  - zh
  - en
tags:
  - object-detection
  - steel-surface-defect-detection
  - NEU-DET
  - YOLOv5x
  - WBF
  - test-time-augmentation
---

# NEU-X811 钢材表面缺陷检测（YOLOv5x 双模型融合）

> **English (TL;DR)** — A YOLOv5x-based 6-class steel surface defect detector fine-tuned on NEU-DET.
> This repository ships two complementary weights: `x416_ft_v2.pt` (main model) and `x416_ft_crazing.pt`
> (crazing-oversampled fine-tune). Recommended inference is the **dual-model fusion**: each model is run on
> the image and its horizontal flip, then merged with Weighted Box Fusion (WBF, cluster IoU 0.55) — 4 forwards
> for one image. Preprocessing ("L320"): resize the 200×200 grayscale image to 320×320, pad 16 px of gray on
> each side → 352×352 model input. Post-processing: NMS IoU 0.60, per-class confidence thresholds
> (crazing 0.08, the other five classes 0.13).
> **Test set (180 images / 429 boxes): mAP50 76.34, mAP50-95 40.84, P 59.2 / R 79.3;**
> single model `x416_ft_v2`: mAP50 73.45, mAP50-95 39.39.
> Code & evaluation: https://github.com/AiXxq2004/neu-x811-defect-detection
> License: GPL-3.0 (inherits Ultralytics YOLOv5 v7.0).

## 模型简介

NEU-DET 热轧带钢表面六类缺陷检测模型，基于 **Ultralytics YOLOv5x v7.0**（约 86.2M 参数、51.2 GFLOPs）微调，
在魔搭 ModelScope DSW-CPU 上训练与微调，推理端使用「按类阈值 + 水平翻转 TTA + WBF 双模型融合」。
输入规范为 NEU-DET 的 200×200 灰度钢材表面图（三通道复制），其它分辨率也可推理，但分布差异会影响效果。

| 类别 | 英文 | 说明 |
|---|---|---|
| 龟裂 | crazing | 表面网状裂纹 |
| 夹杂物 | inclusion | 非金属夹杂压入 |
| 斑块 | patches | 表面色块/斑块 |
| 麻点表面 | pitted_surface | 密集凹坑 |
| 轧入氧化皮 | rolled-in_scale | 氧化皮压入 |
| 划痕 | scratches | 线性刮痕 |

## 权重文件

| 文件 | 说明 | 大小 | SHA256 |
|---|---|---:|---|
| `x416_ft_v2.pt` | 主模型：416 输入微调后的 YOLOv5x | 165 MiB | `e524fb4ebb5debd7308f09375eef887bc3fef56b2aeb11a7212184e7f8c7bfa2` |
| `x416_ft_crazing.pt` | 互补模型：以 `x416_ft_v2` 热启动，龟裂 2 倍过采样、8 轮微调（freeze 10，lr0 0.001） | 165 MiB | `b02f17f176ce1c40b9445fb8c9fdc5e477b237334f95527131f10f09cda0bea4` |

两个文件都是完整权重（含模型结构），下载后放入代码仓库的 `weights/trained/` 即可运行。其余消融实验的权重未发布，
数据集与训练日志不随模型分发。

## 指标

评估口径：NEU-DET 固定划分（`data/split.csv`，1800 张按类别分层：1440 训练 / 180 验证 / 180 测试；测试集 180 张、429 框；验证集 180 张、440 框）。
L320 输入、NMS IoU 0.60、multi_label=1；P/R 为各类 F1 峰值处类内平均并取平均（multi_label=1），部署口径为 multi_label=0 + 按类阈值。

### 整体对比（测试集）

| 配置 | 前向次数 | mAP50 | mAP50-95 | 部署 P | 部署 R |
|---|---:|---:|---:|---:|---:|
| 单模型 `x416_ft_v2` | 1 | 73.45 | 39.39 | 54.8 | 76.5 |
| 方案B：`x416_ft_v2` + 翻转 TTA + WBF | 2 | 75.92 | 40.35 | 58.3 | 76.9 |
| `x416_ft_crazing` + 翻转 TTA + WBF | 2 | 76.46 | 40.74 | — | — |
| **双模型融合（推荐）** | **4** | **76.34** | **40.84** | **59.2** | **79.3** |

验证集：单模型 74.49 / 40.37；方案B 75.95 / 41.54；双模型融合 **76.73 / 42.22**（部署 P 58.7 / R 79.5，龟裂召回 70.4）。

### 双模型融合测试集逐类（部署口径：龟裂 0.08、其余 0.13）

| 缺陷 | P（%） | R（%） | AP50（%） | AP50-95（%） |
|---|---:|---:|---:|---:|
| 龟裂 crazing | 32.1 | 72.5 | 49.3 | 16.7 |
| 夹杂物 inclusion | 82.8 | 73.7 | 83.2 | 44.1 |
| 斑块 patches | 84.4 | 81.2 | 89.2 | 56.9 |
| 麻点表面 pitted_surface | 85.1 | 68.9 | 77.6 | 44.0 |
| 轧入氧化皮 rolled-in_scale | 58.0 | 61.4 | 60.8 | 23.6 |
| 划痕 scratches | 88.6 | 93.1 | 98.0 | 59.8 |
| **整体** | **59.2** | **79.3** | **76.34** | **40.84** |

单模型 `x416_ft_v2` 测试集逐类（同阈值）：龟裂 P25.9 / R71.0 / AP50 43.6 / AP50-95 14.0；夹杂物 70.9 / 69.7 / 76.5 / 41.4；
斑块 82.9 / 77.1 / 85.9 / 55.8；麻点表面 84.6 / 73.2 / 80.6 / 43.7；轧入氧化皮 60.5 / 61.3 / 57.3 / 23.3；划痕 86.0 / 94.0 / 96.8 / 58.1。

## 推荐推理流程

1. **L320 预处理**：200×200 内容缩放到 320×320，四周各补 16 px 灰色边 → 352×352 输入（`rect=True, pad=0.5`）。
2. **4 路前向**：`x416_ft_v2` 原图与水平翻转、`x416_ft_crazing` 原图与水平翻转（翻转框坐标还原：`x1'=352-x2, x2'=352-x1`）。
3. **WBF 融合**：跨路按 IoU ≥ 0.55 聚簇，坐标按置信度加权平均、得分取簇内均值，再逐类 NMS IoU 0.55。
4. **按类阈值**：龟裂 0.08、其余五类 0.13（NMS IoU 0.60）。

只想跑单模型（更快）时：直接 `x416_ft_v2` + 按类阈值即可；2 次前向可用方案B（`x416_ft_v2` + 翻转 TTA + WBF）。

## 快速使用

代码仓库：https://github.com/AiXxq2004/neu-x811-defect-detection

```bash
git clone https://github.com/AiXxq2004/neu-x811-defect-detection.git
cd neu-x811-defect-detection
git clone --depth 1 --branch v7.0 https://github.com/ultralytics/yolov5.git yolov5

# 把本仓库的 x416_ft_v2.pt、x416_ft_crazing.pt 放入 weights/trained/
pip install -r requirements.txt
python project_scripts/app_gradio.py          # 浏览器打开 http://127.0.0.1:7860
```

命令行推理（方案B）：

```bash
python project_scripts/predict_b.py --source examples/crazing_11.jpg --out results/predict_b_demo
```

Docker（CPU 版，构建时自动拉取 YOLOv5 源码）：

```bash
docker build -t neu-x811-defect-detection:latest .
docker run --rm -p 7860:7860 neu-x811-defect-detection:latest
```

## 训练数据与流程

- **数据**：NEU-DET（东北大学，6 类热轧带钢表面缺陷，每类 300 张，共 1800 张；不随本仓库分发）。固定划分见代码仓库 `data/split.csv`。
- **流程**：YOLOv5x 在 NEU-DET 上训练（e40 基线）→ 龟裂微调（ft1/v2）→ 增强与 mosaic（mosaic02）→ 416 输入微调 `x416_ft_v2` →
  以 `x416_ft_v2` 热启动、龟裂 2 倍过采样微调得到 `x416_ft_crazing` → 推理端按类阈值 / 翻转 TTA / WBF / 双模型融合。
- **平台**：训练与微调在魔搭 ModelScope DSW-CPU 完成；评估与 Gradio 界面在本机 GPU 上验证。

## 已知限制

- 龟裂是最大短板：AP50-95 仅 16.7，阈值可换召回但框贴合度提升有限，精确率偏低（P 32.1）。
- 麻点表面在双模型融合后 AP50 回落约 3.0 个百分点（测试集单模型 80.6 → 融合 77.6）。
- 类别极不平衡（斑块、划痕易；龟裂、轧入氧化皮难），面向研究与课程实验，**不宜直接作为产线质检依据**。
- 输入假设为 NEU-DET 风格的 200×200 灰度表面图，跨分布图片（不同光照、尺度、材质）效果会下降。

## 许可与引用

- 权重与代码基于 [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) v7.0，沿用 **GPL-3.0**；再分发请保留 `LICENSE` 与相同许可。
- 数据集：NEU-DET — K. Song, Y. Yan, *A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects*, Applied Surface Science 285 (2013) 858–864.
- 代码、评估报告与复现说明：https://github.com/AiXxq2004/neu-x811-defect-detection
