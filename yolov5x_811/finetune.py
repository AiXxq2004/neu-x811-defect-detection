"""从已有实验的最佳权重热启动，对龟裂(crazing)做定向微调。用 start_ft.sh 进入配套环境。

与 run.py 的区别：
  1. 新实验从 --init 指定的本地权重(默认 runs/x320_cpu_e40/weights/best.pt)初始化，不是官方预训练权重；
  2. 学习率与 warmup 由命令参数控制(默认 lr0=0.002, warmup_epochs=1.0)；
  3. 训练集在 run 目录内临时复制一份，对主类为 crazing 的图片按 --replicate 倍数重复(默认 2)；
     验证集、测试集和原始数据集完全不动；
  4. 原 run.py、原 10/20/40 轮结果都不受影响，实验写到 runs/<name>/；
  5. 可选 --aug aug 启用 hyp.neu_aug.yaml（灰度增强：对比度/gamma/模糊/噪声/垂直翻转等）
     与 --oversample 按主类过采样（如 crazing=2,rolled-in_scale=2）。

用法(魔搭 /mnt/workspace/NEU_X811):
  bash yolov5x_811/start_ft.sh train --device cpu --name x320_ft_crazing --epochs 8 --batch 2 --imgsz 320 --freeze 10 --lr0 0.002 --replicate 2
  bash yolov5x_811/start_ft.sh train --device cpu --name x320_ft_aug --init runs/x320_cpu_e40/weights/best.pt --epochs 10 --lr0 0.002 --aug aug --replicate 1
  bash yolov5x_811/start_ft.sh resume --device cpu --name x320_ft_crazing
  bash yolov5x_811/start_ft.sh val --device cpu --name x320_ft_crazing
  bash yolov5x_811/start_ft.sh test --device cpu --name x320_ft_crazing
  bash yolov5x_811/start_ft.sh pack --device cpu --name x320_ft_crazing
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

from prepare import DATA, HERE, NAMES, ROOT, SEED, check, prepare, require_cloud, verify
import run as base


YOLO = ROOT / "yolov5"
HYP = HERE / "hyp.neu.yaml"
HYP_AUG = HERE / "hyp.neu_aug.yaml"
DEFAULT_INIT = "runs/x320_cpu_e40/weights/best.pt"
TARGET_CLASS = "crazing"


def write_json(path, payload):
    base.write_json(path, payload)


def parse_oversample(text, replicate):
    """把 'crazing=2,rolled-in_scale=2' 解析为 {类名: 倍数}; 未指定时沿用 --replicate 只重复 crazing。"""
    if not text:
        return {TARGET_CLASS: replicate}
    result = {}
    for part in text.split(","):
        if not part.strip():
            continue
        name, sep, value = part.partition("=")
        name = name.strip()
        check(sep and name in NAMES, f"--oversample 中未知类别 {name!r}，可选：{', '.join(NAMES)}")
        try:
            mult = int(value)
        except ValueError:
            raise ValueError(f"--oversample 倍数必须是整数：{part!r}")
        check(mult >= 1, f"--oversample 倍数必须 >= 1：{part!r}")
        result[name] = mult
    check(result, "--oversample 不能为空")
    return result


def build_ft_dataset(run, oversample):
    """在 run/ft_data 下建立训练集副本：按 oversample 对相应主类的图片重复多份，其余 1 份。"""
    root = run / "ft_data"
    if root.exists():
        shutil.rmtree(root)
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    with (DATA / "split.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["subset"] == "train"]
    src_img = DATA / "images/train"
    src_lbl = DATA / "labels/train"
    total = 0
    extra = 0
    for row in rows:
        stem = row["stem"]
        copies = int(oversample.get(row["filename_class"], 1))
        for k in range(copies):
            name = stem if k == 0 else f"{stem}__ov{k + 1}"
            shutil.copyfile(src_img / f"{stem}.png", images / f"{name}.png")
            shutil.copyfile(src_lbl / f"{stem}.txt", labels / f"{name}.txt")
            total += 1
            extra += int(k > 0)
    config = dict(path=str(DATA), train=str(images), val=str(DATA / "images/val"),
                  test=str(DATA / "images/test"), nc=len(NAMES), names=list(NAMES))
    (run / "data_ft.yaml").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return total, extra


def write_hyp(path, lr0, lrf, warmup_epochs, base_hyp=HYP, mosaic=None):
    """以 base_hyp 为底写入本次实验超参；返回 (覆盖项, 灰度增强配置)。"""
    import yaml
    with Path(base_hyp).open(encoding="utf-8") as f:
        hyp = yaml.safe_load(f)
    overrides = dict(lr0=lr0, lrf=lrf, warmup_epochs=warmup_epochs,
                     warmup_bias_lr=min(0.01, lr0))
    if mosaic is not None:
        overrides["mosaic"] = mosaic
    hyp.update(overrides)
    path.write_text(yaml.safe_dump(hyp, sort_keys=False, allow_unicode=True), encoding="utf-8")
    extra_aug = {k: float(v) for k, v in hyp.items()
                 if str(k).startswith("ga_") and isinstance(v, (int, float)) and float(v) > 0}
    return overrides, extra_aug


def make_ft_report(run, folder, metrics, detail):
    """生成中文验证报告，明确说明这是热启动微调而非从官方权重重新训练。"""
    audit = json.loads((DATA / "audit.json").read_text())
    plan = json.loads((run / "experiment.json").read_text())
    section = "验证集" if metrics["section"] == "val" else "测试集"
    size = metrics["imgsz"]
    freeze = plan.get("freeze", 0)
    tuning = f"冻结前 {freeze} 个模块的参数" if freeze else "全模型微调"
    over = {k: v for k, v in plan.get("oversample", {}).items() if v > 1}
    over_text = "、".join(f"主类为 {k} 的图片按文件名重复 {v} 倍" for k, v in over.items()) or "不做重复"
    if plan.get("aug") == "aug":
        aug_text = ("训练增强改用 `hyp.neu_aug.yaml`：在原有 Mosaic、缩放、平移、水平翻转、亮度扰动之外，"
                    "新增垂直翻转（50%）、随机对比度与 gamma（各 30%）、轻微高斯模糊（5%）、"
                    "高斯噪声（5%）（后四项只改图像、不改标签）；不旋转，避免轴对齐框变松。")
    else:
        aug_text = (f"其余数据增强与检测设置沿用 `{plan.get('base_experiment', 'x320_cpu_e40')}`"
                    "（Mosaic、随机裁切、缩放、平移、亮度扰动、水平翻转）。")
    if plan.get("mosaic") is not None:
        aug_text = aug_text.rstrip("。") + f"；本次微调把 Mosaic 概率设为 {plan['mosaic']:g}（基线为 0.5）。"
    fps = metrics["three_stage_fps"]
    verdict = "超过" if fps > 30 else "未超过"
    lines = [
        f"# NEU-DET · YOLOv5x 龟裂定向微调 {section}记录", "",
        "## 微调方式", "",
        f"从已完成的 `{plan.get('base_experiment', 'x320_cpu_e40')}` 最佳权重 `best.pt` 热启动（不是官方预训练权重），"
        f"{tuning}，初始学习率 {plan.get('lr0')}，warmup {plan.get('warmup_epochs')} 轮，"
        f"输入边长 {size}，训练批量 {plan['batch']}，计划最多 {plan['epochs']} 轮。",
        f"训练集在原始 {plan.get('base_train_images', 1440)} 张的基础上，{over_text}"
        f"（新增 {plan.get('extra_images', 0)} 张，共 {plan['train_images']} 张训练图）；"
        "验证集、测试集与原始划分清单完全不变。",
        aug_text,
        "", "## 数据与增强", "",
        f"原始 VOC 标注共 {audit['boxes_before']} 个框，去重后保留 {audit['boxes_after']} 个。"
        "按主类分层，每类训练 240 张、验证 30 张、测试 30 张；相同灰度像素的样本只放入训练集。",
        "", "## 模型和运行设备", "",
        f"训练设备为 {base.device_label(plan['hardware'])}。"
        f"评估使用 {base.device_label(metrics['hardware'])}。"
        f"六类模型参数量 {metrics['params']:,}，按 {size} × {size} 估算 {metrics['estimated_GFLOPs']:.1f} GFLOPs。",
        "", f"## {section}结果", "",
        f"mAP@0.5 为 {metrics['map50']:.2%}，mAP@0.5:0.95 为 {metrics['map50_95']:.2%}。",
        "", "| 缺陷类别 | 目标数 | 精确率 | 召回率 | AP50 | AP50-95 | 训练框宽高中位数（像素） |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, count, p, r, ap50, ap in detail:
        w, h = audit["train_box_medians_px"][name]
        lines.append(f"| {name} | {count} | {p:.2%} | {r:.2%} | {ap50:.2%} | {ap:.2%} | {w} × {h} |")
    lines.extend([
        "", "## 单张速度", "",
        f"FP32、批量 1，纯前向平均 {metrics['inference_ms']:.2f} ms。"
        f"预处理、模型前向与非极大值抑制三阶段折算 {fps:.1f} FPS，{verdict} 30 FPS。",
        "计时包含验证时的图像补边，不含文件读取、解码、绘图或写盘。",
        "", "## 对照与说明", "",
        f"本轮微调以 `{plan.get('base_experiment', 'x320_cpu_e40')}` 为基线对照，"
        "重点看龟裂召回率/AP 是否提升，同时确认其余五类没有明显下降。"
        "保留的 180 张测试集只在方案最终定稿后评估一次。",
    ])
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    require_cloud()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="train",
                        choices=["train", "resume", "val", "test", "pack"])
    parser.add_argument("--device", choices=["auto", "cpu", "0"], default="auto")
    parser.add_argument("--name", help="新实验名，默认 x320_ft_crazing")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--freeze", type=int, choices=[0, 10], default=10)
    parser.add_argument("--lr0", type=float, default=0.002)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--replicate", type=int, default=2,
                        help="crazing 训练图重复倍数，1 表示不重复（未传 --oversample 时生效）")
    parser.add_argument("--aug", choices=["base", "aug"], default="base",
                        help="增强方案：base=hyp.neu.yaml（与 40 轮一致）；aug=hyp.neu_aug.yaml（灰度增强版）")
    parser.add_argument("--oversample", default=None,
                        help="按主类过采样，如 crazing=2,rolled-in_scale=2；不传时按 --replicate 只重复 crazing")
    parser.add_argument("--mosaic", type=float, default=None,
                        help="覆盖超参里的 mosaic 概率（0~1，例如 0 表示微调时关闭 Mosaic）；不传沿用 hyp 文件")
    parser.add_argument("--init", default=DEFAULT_INIT,
                        help="热启动权重，相对项目根目录或绝对路径")
    parser.add_argument("--pause-after", type=int, help="本次执行多少轮后保存并暂停，可用 resume 继续")
    args = parser.parse_args()
    check(args.epochs > 0 and args.batch > 0 and args.replicate >= 1 and args.lr0 > 0
          and args.lrf > 0 and args.warmup_epochs >= 0, "训练参数必须为正数")
    check(args.imgsz >= 64 and args.imgsz % 32 == 0, "输入边长至少 64 且必须为 32 的倍数")
    check(args.mosaic is None or 0.0 <= args.mosaic <= 1.0, "--mosaic 必须在 0 到 1 之间")
    if args.pause_after:
        check(args.task in ("train", "resume"), "仅训练或续训时可设置暂停轮数")
    sys.argv = sys.argv[:1]  # 不让 YOLOv5 参数解析器重复解释本入口的参数
    hardware = base.configure(args.device)
    device = hardware["device"]
    args.name = args.name or "x320_ft_crazing"
    check(re.fullmatch(r"[A-Za-z0-9_-]+", args.name), "实验名只允许英文、数字、下划线与连字符")
    check(args.name not in ("x320_cpu", "x320_cpu_e20", "x320_cpu_e40"),
          "微调实验必须使用新名字，不能覆盖已有实验")
    base_hyp = HYP_AUG if args.aug == "aug" else HYP
    check(base_hyp.is_file(), f"找不到增强超参 {base_hyp}")
    print("本次云端环境", hardware)
    audit = verify() if DATA.exists() else prepare()
    run = ROOT / "runs" / args.name

    init = None
    if args.task == "train":
        init = Path(args.init) if Path(args.init).is_absolute() else ROOT / args.init
        check(init.is_file() and init.stat().st_size > 0, f"找不到热启动权重 {init}")
        check(not run.exists(), f"{run} 已存在。中断续训用 resume，新实验请换 --name")
        oversample = parse_oversample(args.oversample, args.replicate)
        run.mkdir(parents=True)
        total, extra = build_ft_dataset(run, oversample)
        hyp_overrides, extra_aug = write_hyp(run / "hyp_ft.yaml", args.lr0, args.lrf,
                                             args.warmup_epochs, base_hyp, args.mosaic)
        digest = hashlib.sha256(init.read_bytes()).hexdigest()
        source_run = init.parent.parent.name if init.parent.name == "weights" else init.stem
        record = dict(
            hardware=hardware, split=audit["split_sha256"], model="YOLOv5x v7.0 热启动微调",
            base_experiment=source_run, init_weights=str(init), init_sha256=digest,
            epochs=args.epochs, batch=args.batch, seed=SEED, imgsz=args.imgsz, freeze=args.freeze,
            workers=0, train_images=total, base_train_images=audit["train"]["images"],
            oversample=oversample, extra_images=extra,
            lr0=args.lr0, lrf=args.lrf, warmup_epochs=args.warmup_epochs, hyp_overrides=hyp_overrides,
            aug=args.aug, extra_aug=extra_aug, mosaic=args.mosaic,
        )
        write_json(run / "experiment.json", record)
        over_txt = "、".join(f"{k}×{v}" for k, v in oversample.items() if v > 1) or "无"
        mosaic_txt = f"{args.mosaic:g}" if args.mosaic is not None else "沿用 hyp 文件"
        print(f"已建立微调实验 {run}：训练图 {total} 张（新增 {extra} 张副本，过采样：{over_txt}），"
              f"热启动权重 {init}，lr0={args.lr0}，epochs={args.epochs}，aug={args.aug}，mosaic={mosaic_txt}")
    else:
        check((run / "experiment.json").is_file(), f"找不到实验 {run}，请核对 --name")
        record = json.loads((run / "experiment.json").read_text())
        check(record["split"] == audit["split_sha256"], "当前划分与训练时不同，请恢复原实验清单")

    with (run / "log_files.txt").open("a", encoding="utf-8") as files:
        if os.getenv("X811_LOG"):
            print(Path(os.environ["X811_LOG"]).name, file=files)

    if args.task in ("train", "resume"):
        import train
        import torch
        import augment_ft
        if augment_ft.install(record.get("extra_aug")):
            print("已启用灰度增强：", {k: record["extra_aug"][k] for k in sorted(record["extra_aug"])})
        tic = time.monotonic()
        opt = train.parse_opt(known=True)
        finish_only = False
        if args.task == "resume":
            last = run / "weights/last.pt"
            check(last.is_file() and not (run / "completed.json").exists(),
                  "未找到可继续的 last.pt，或该训练已结束")
            check(str(run) in (run / "opt.yaml").read_text(), "请在原来的云端路径续训")
            check(record["hardware"].get("device", "0") == device, "请使用原训练实验的设备类型续训")
            # YOLOv5 在最后一轮结束后会 strip 权重并做训练内最终验证；若此时被中断，
            # last.pt 已无优化器、resume 无法再从轮次继续，但 results.csv 已记录满全部轮次。
            # 这种情况直接跳过训练，只做独立验证与打包。
            done = 0
            if (run / "results.csv").is_file():
                with (run / "results.csv").open(encoding="utf-8-sig") as fh:
                    done = sum(1 for _ in csv.DictReader(fh))
            if done >= record["epochs"]:
                check((run / "weights/best.pt").is_file(), "找不到 best.pt，无法收尾")
                print(f"results.csv 已记录 {done}/{record['epochs']} 轮，训练已完成；"
                      "跳过续训，直接做独立验证并打包")
                finish_only = True
            else:
                opt.resume = str(last)
        else:
            vars(opt).update(
                data=str(run / "data_ft.yaml"), cfg="", weights=str(init), hyp=str(run / "hyp_ft.yaml"),
                epochs=record["epochs"], imgsz=record["imgsz"], batch_size=record["batch"], device=device,
                workers=0, freeze=[record["freeze"]], seed=SEED, optimizer="SGD", patience=30,
                project=str(run.parent), name=run.name, exist_ok=True, save_period=-1,
                cos_lr=False, rect=False, resume=False, noval=False, nosave=False, noplots=False,
                evolve=False, cache=None, image_weights=False, multi_scale=False, single_cls=False,
                sync_bn=False, linear_lr=False, label_smoothing=0.0, local_rank=-1, quad=False,
            )
        if not finish_only:
            try:
                train.main(opt, callbacks=base.progress_callbacks(run, record, args.pause_after))
            except base.CheckpointPause:
                print(f"已按计划暂停，保留 {run / 'weights/last.pt'}。在项目根目录继续执行")
                print(f"bash yolov5x_811/start_ft.sh resume --device {device} --name {run.name}")
                return
        check((run / "weights/best.pt").is_file(), "训练未产生 best.pt，请检查日志")
        completed = dict(last_session_seconds=round(time.monotonic() - tic, 1))
        if finish_only:
            completed["finish_only"] = True
        if device != "cpu":
            completed["peak_allocated_GiB"] = torch.cuda.max_memory_allocated(0) / 2**30
            torch.cuda.empty_cache()
        write_json(run / "completed.json", completed)
        # 训练集副本可由 split.csv + experiment.json 的 oversample 重建，打包前移除以免体积膨胀
        shutil.rmtree(run / "ft_data", ignore_errors=True)

    if args.task != "pack":
        check((run / "completed.json").is_file(), "训练尚未结束，请先续训")
        base.make_report = make_ft_report
        base.evaluate(run, "test" if args.task == "test" else "val", hardware, record["imgsz"])
    base.export(run)


if __name__ == "__main__":
    main()
