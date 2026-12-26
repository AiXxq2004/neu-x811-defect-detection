# 微调包（龟裂定向 + 数据增强微调）

配合已完成的三组实验（`x320_cpu` 10 轮、`x320_cpu_e20` 20 轮、`x320_cpu_e40` 40 轮）以及两轮龟裂微调（`x320_ft_crazing`、`x320_ft_crazing_v2`）使用。
**不改动**原 `run.py`、`start.sh`、`hyp.neu.yaml`、原始数据集和已有结果；新增微调入口与增强配置，实验写在新目录 `runs/<新名字>/`。

## 包里有什么

| 文件 | 作用 |
|---|---|
| `yolov5x_811/finetune.py` | 微调主程序：从已有 `best.pt` 热启动、低学习率、按主类过采样、验证/测试/打包 |
| `yolov5x_811/augment_ft.py` | 灰度光度增强（gamma/对比度/模糊/噪声），仅训练集、只改图像不改标签 |
| `yolov5x_811/hyp.neu_aug.yaml` | 增强版超参（垂直翻转、更大平移/缩放、光度增强等） |
| `yolov5x_811/start_ft.sh` | 微调启动脚本：复用 `.venv-x-3.11-2.3.1+cpu` 环境 |
| `monitor_cloud.py` | 监控面板（已支持识别 `finetune.py` 进程，覆盖云端旧版） |
| `README_FT.md` | 本说明 |

## 上传与解压

把 `NEU_X811_FT_Aug.zip` 上传到魔搭 `/mnt/workspace/NEU_X811/`，在终端执行：

```bash
cd /mnt/workspace/NEU_X811 &&
python -m zipfile -e NEU_X811_FT_Aug.zip . &&
ls -l yolov5x_811/finetune.py yolov5x_811/augment_ft.py yolov5x_811/hyp.neu_aug.yaml yolov5x_811/start_ft.sh monitor_cloud.py
```

## 启动微调（推荐后台方式，网页自动刷新不会打断）

先确认没有正在跑的旧训练进程：`pgrep -af "run.py|finetune.py" || echo 无训练进程`

```bash
cd /mnt/workspace/NEU_X811 &&
setsid nohup bash yolov5x_811/start_ft.sh train --device cpu --name x320_ft_crazing \
  --epochs 8 --batch 2 --imgsz 320 --freeze 10 --lr0 0.002 --replicate 2 \
  >/dev/null 2>&1 < /dev/null &
sleep 40 && python monitor_cloud.py --name x320_ft_crazing
```

- 默认值就是上面这组：`--epochs 8 --lr0 0.002 --replicate 2 --freeze 10 --init runs/x320_cpu_e40/weights/best.pt`。
- 训练集：原始 1,440 张 + 主类为 crazing 的 240 张各复制 1 份 = **1,680 张**（每轮约 840 批）；验证集 180 张、测试集 180 张和 `split.csv` 完全不变。
- 预估耗时：约 **7 分钟/轮**（批量 2、每批约 0.40 秒）→ 8 轮约 **1 小时**，另加最终独立验证和打包约 3–5 分钟。建议实例会话剩余 ≥ 1.5 小时。
- 启动 40 秒内若面板还是黄色提示，等新的 `train_*.log` 出现即正常（前 1 分钟属于环境校验和数据集扫描）；`● 运行中 (PID ...)` 后看进度条和日志时间是否跳动。

## 中断与恢复

被实例关闭/到点停掉时，前一轮的 `last.pt` 都在。重开实例后（同一路径）执行：

```bash
cd /mnt/workspace/NEU_X811 &&
setsid nohup bash yolov5x_811/start_ft.sh resume --device cpu --name x320_ft_crazing \
  >/dev/null 2>&1 < /dev/null &
sleep 40 && python monitor_cloud.py --name x320_ft_crazing
```

⚠️ 只补剩余轮次，不要再用 `train --name x320_ft_crazing`（目录已存在会报错）。想分段手动停可在首次命令末尾加 `--pause-after N`。

## 训练结束后

1. 终端/面板出现 `训练完成`，云端生成 `/mnt/workspace/NEU_X811/x320_ft_crazing_results.zip`（含 `best.pt`、`val_*/metrics.csv`、`summary.json`、`report.md`、PR 曲线、混淆矩阵、日志、本次源码）。
2. 下载到本机 `D:\Aicbl\CV_Project\cloud_results\YOLOv5x_811\`，交给我校验、解压并和 40 轮对比。
3. 若只需重测验证集或重新打包：`bash yolov5x_811/start_ft.sh val --device cpu --name x320_ft_crazing` / `... pack --device cpu --name x320_ft_crazing`（`test` 留给最终方案，先不要跑）。

## 对照基准（独立验证集，180 张图 / 440 个框）

| 指标 | x320_cpu 10 轮 | x320_cpu_e20 20 轮 | x320_cpu_e40 40 轮 |
|---|---:|---:|---:|
| 精确率 P | 61.30% | 63.11% | 67.14% |
| 召回率 R | 62.87% | 65.21% | 65.63% |
| mAP@0.5 | 62.13% | 69.73% | 70.95% |
| mAP@0.5:0.95 | 31.91% | 37.88% | 39.09% |
| 龟裂 AP50 / AP50–95 | 24.61% / 7.24% | 31.39% / 11.54% | 27.34% / 10.85% |
| 龟裂召回率 | 28.17% | 29.58% | 26.76% |
| 轧入氧化皮精确率 | 43.59% | 47.47% | 47.65% |

**判读建议**：主看独立验证的龟裂召回率与 AP50 / AP50–95 是否上升，同时确认其余五类 AP50–95 不明显回落、总体 mAP@0.5:0.95 高于 39.09%。若 `--replicate 2` 效果一般，可保持其他参数不变，换新名字再试单因素对照（例如 `--name x320_ft_crazing_r3 --replicate 3`，或 `--name x320_ft_crazing_e10 --epochs 10`）。保留的 180 张测试集等最终方案选定后再测一次。

## 第二轮加强微调（v2：在 x320_ft_crazing 基础上继续）

第一轮微调（`x320_ft_crazing`）独立验证：P 65.06%、R **70.89%**、mAP@0.5 **72.43%**、mAP@0.5:0.95 38.18%；龟裂 AP50 34.20%、召回 33.64%，但麻点表面 AP50–95 下降 6.73。若项目以**召回率**为优先，可在第一轮微调权重上继续加强：

```bash
cd /mnt/workspace/NEU_X811 &&
ls -lh runs/x320_ft_crazing/weights/best.pt &&
setsid nohup bash yolov5x_811/start_ft.sh train --device cpu --name x320_ft_crazing_v2 \
  --init runs/x320_ft_crazing/weights/best.pt \
  --epochs 8 --batch 2 --imgsz 320 --freeze 10 --lr0 0.001 --replicate 3 \
  >/dev/null 2>&1 < /dev/null &
sleep 40 && python monitor_cloud.py --name x320_ft_crazing_v2
```

- 与第一轮的区别：热启动权重改为 `runs/x320_ft_crazing/weights/best.pt`；学习率减半（0.001）；crazing 重复 3 倍（240→720 张，训练集 1,440→1,920 张）；其余不变。
- 预计约 **6.5–7 分钟/轮**，8 轮约 **55 分钟**，加验证打包约 1 小时。
- 中断恢复：`setsid nohup bash yolov5x_811/start_ft.sh resume --device cpu --name x320_ft_crazing_v2 >/dev/null 2>&1 < /dev/null &`（不要再用 `train` 同名）。
- 若想从 40 轮权重重新做更干净的对照（而非在 ft 上叠加），把 `--init` 改为 `runs/x320_cpu_e40/weights/best.pt`、`--name` 换新名即可。
- 判读：重点看整体召回、龟裂召回/AP50 是否继续提升，同时盯麻点表面 AP50–95 是否继续下滑；测试集仍留到定稿后只测一次。

## 数据增强微调（`--aug aug`：从 40 轮 / ft1 / v2 再微调）

针对 mAP@0.5:0.95（定位精度）偏低，从**数据侧**做单因素增强对照。新增的 `hyp.neu_aug.yaml` 与 `--aug aug` 在原有增强基础上改动：

- 原因：NEU-DET 是灰度复制成 3 通道，`hsv_h` / `hsv_s` 实际不起作用，原来的有效增强只有亮度、平移、缩放、水平翻转、Mosaic。
- 新增：**垂直翻转 0.5**、`scale 0.30→0.45`、`translate 0.10→0.15`、`hsv_v 0.30→0.40`，以及只改图像的灰度光度增强 `gamma(30%)`、`对比度(30%)`、`轻微高斯模糊(5%)`、`高斯噪声(5%)`；**不旋转**（旋转会让轴对齐框变松，反而伤 mAP50-95）。
- `--oversample` 可替代 `--replicate` 对多个主类过采样，例如 `--oversample crazing=2,rolled-in_scale=2`（不传时仍按 `--replicate` 只重复 crazing）。
- 验证集、测试集、原始划分清单仍完全不变；`experiment.json` 会记录 `aug`、`extra_aug`、`oversample`，报告里也会写明。

建议按顺序做三组对照（每组约 1 小时，实例剩余时间 ≥ 1.5 小时）：

```bash
# A. 40 轮模型 + 增强微调（不加过采样，看纯增强效果）
cd /mnt/workspace/NEU_X811 &&
setsid nohup bash yolov5x_811/start_ft.sh train --device cpu --name x320_ft_aug_e40 \
  --init runs/x320_cpu_e40/weights/best.pt \
  --epochs 10 --batch 2 --imgsz 320 --freeze 10 --lr0 0.002 --replicate 1 --aug aug \
  >/dev/null 2>&1 < /dev/null &
sleep 40 && python monitor_cloud.py --name x320_ft_aug_e40

# B. ft1 + 增强微调（保留原 crazing×2）
setsid nohup bash yolov5x_811/start_ft.sh train --device cpu --name x320_ft_aug_ft1 \
  --init runs/x320_ft_crazing/weights/best.pt \
  --epochs 8 --batch 2 --imgsz 320 --freeze 10 --lr0 0.001 --replicate 2 --aug aug \
  >/dev/null 2>&1 < /dev/null &
sleep 40 && python monitor_cloud.py --name x320_ft_aug_ft1

# C. v2 + 增强微调（保留原 crazing×3）
setsid nohup bash yolov5x_811/start_ft.sh train --device cpu --name x320_ft_aug_v2 \
  --init runs/x320_ft_crazing_v2/weights/best.pt \
  --epochs 8 --batch 2 --imgsz 320 --freeze 10 --lr0 0.001 --replicate 3 --aug aug \
  >/dev/null 2>&1 < /dev/null &
sleep 40 && python monitor_cloud.py --name x320_ft_aug_v2
```

- 每组只需跑一个；想先看哪条线就选哪条，A 最能回答“增强本身有没有用”。中断恢复仍用 `resume --name <实验名>`（不要再用 `train` 同名）。
- 判读：主看 mAP@0.5:0.95 是否比对应的热启动基线（e40 39.09 / ft1 38.18 / v2 39.62）高 ≥ 1 个百分点，其次看 mAP@0.5 与龟裂召回是否不降。验证集仅 180 图 / 440 框，±1 个点多是噪声，别因一轮波动下结论。
- 测试集仍留到最终定稿后只测一次。

## 高分辨率 / 低 Mosaic 微调（`--imgsz 416`、`--mosaic`）

针对 mAP@0.5:0.95 偏低、AP75 以后骤降（框贴不紧 + 小目标像素不足），不再增加总轮数，只做“换分辨率 / 改微调期增强”的单因素对照：

- `--imgsz 416`：全程用 416 训练与验证，训练时 AutoAnchor 会按 416 自动重算（不要拿 320 权重直接按 416 推理，已实测掉点）。CPU 耗时约 1.7 倍（≈8.5 分钟/轮）。
- `--mosaic 0.2`（或 `0`）：覆盖 `hyp` 中的 Mosaic 概率（基线 0.5）。8 轮短微调里全程开 Mosaic 会把细长小目标缩小、截断，降低定位精度；一般取 0.2，或取 0 完全关闭。不传则沿用 hyp 文件原值。
- `--freeze 0`：全模型微调（默认 `10` 为冻结前 10 个模块），学习率建议降到 3e-4～5e-4。

推荐先跑这一组（从 v2 热启动，8 轮 416，降 Mosaic）：

```bash
setsid nohup bash yolov5x_811/start_ft.sh train --device cpu --name x416_ft_v2 \
  --init runs/x320_ft_crazing_v2/weights/best.pt \
  --epochs 8 --batch 2 --imgsz 416 --freeze 10 --lr0 0.001 --replicate 1 --mosaic 0.2 \
  >/dev/null 2>&1 < /dev/null &
sleep 40 && python monitor_cloud.py --name x416_ft_v2
```

- 判读：独立验证 mAP50-95 ≥ 41.5 且 mAP50 不明显下降才算有效；重点看 crazing / rolled-in_scale 的 AP75 与 AP50-95。对照基线 v2：mAP50 72.95 / mAP50-95 39.62。
- 注意：416 部署时推理速度会从约 8.5 FPS 降到约 5.5 FPS（CPU），若产线要求实时，需评估或改用轻量模型。
- 多尺度训练（`--multi-scale` 随机 0.5~1.5 倍）目前脚本未开放，且与现有 `scale: 0.3` 增强重叠、CPU 耗时增加 1.2~1.5 倍，优先级低于固定 416。

## 说明与注意


- `finetune.py` 在 `runs/<name>/ft_data/` 里生成重复采样副本，训练结束后自动删除该副本目录（可按 `split.csv` 与 `experiment.json` 的 `oversample` 字段原样重建），结果包因此不会变大。
- 微调使用与 40 轮相同的 320 输入、批量 2、冻结前 10 个模块、SGD、随机种子 42；学习率改为 0.002，warmup 改为 1 轮（写入 `runs/<name>/hyp_ft.yaml`，可追溯）。
- 模型推理速度不会因微调改变（仍约 8.5 FPS）；若目标是 30 FPS，需要另做轻量模型对照。
- 如遇训练冻结/卡住（网页刷新后进程在但日志不动）：用 `ps -o pid,stat,etime,time,cmd -p $(pgrep -f "finetune.py.*x320_ft_crazing")` 检查，必要时结束进程后按“中断与恢复”执行 `resume`；后台方式已避免该问题再次发生。

## 龟裂过采样 × 416 微调（`--imgsz 416 --replicate 2`，x416_ft_crazing）

把两个已独立验证的增益组合：416 微调（x416_ft_v2：龟裂 AP50 30.5→39.3、mAP50 +1.54）与龟裂图 2 倍过采样（ft1：龟裂 AP50 +6.9、龟裂召回 +6.8）。与 x416_ft_v2 只差 `--replicate 2` 一个变量：训练集 1440→1680 张（龟裂 240→480），其余（imgsz 416、freeze 10、lr0 0.001、无 Mosaic 覆盖）完全一致。

```bash
cd /mnt/workspace/NEU_X811
setsid nohup bash yolov5x_811/start_ft.sh train --device cpu --name x416_ft_crazing \
  --init runs/x416_ft_v2/weights/best.pt --epochs 8 --batch 2 --imgsz 416 \
  --freeze 10 --lr0 0.001 --replicate 2 \
  >/dev/null 2>&1 < /dev/null &
sleep 40 && python monitor_cloud.py --name x416_ft_crazing
```

- 中断恢复：`bash yolov5x_811/start_ft.sh resume --device cpu --name x416_ft_crazing`（不要再用 `train` 同名）
- 打包：训练完成自动生成 `/mnt/workspace/NEU_X811/x416_ft_crazing_results.zip`；只需重测/重打包用 `val` / `pack --name x416_ft_crazing`
- 耗时：约 8.5~10 分钟/轮 × 8 轮 + 验证打包，约 1.5~2 小时
- 判读（独立验证集，L320、IoU 0.60、multi_label=1）：龟裂 AP50 ≥ 42、整体 mAP50 ≥ 74.5 才保留；对照 x416_ft_v2 为 mAP50 74.49 / mAP50-95 40.37 / 龟裂 AP50 39.3。若 mAP50-95 明显低于 40，说明过采样伤了定位，可把 `--replicate` 降回 1，或保留该模型作为 WBF 融合的第二模型（与 x416 互补）
