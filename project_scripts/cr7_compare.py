"""
CR7-DET 全量跨数据集模型比较表

把项目里所有在 NEU-DET 上训练好的权重，放到 CR7-DET **全量** 4140 张 / 11020 框上做预测评估，
输出一张横向比较表格（不训练任何新模型，纯推理+评估）。

参与比较的模型（都在本地，权重已存在）：
  e10 / e20 / e40 : YOLOv5x@320，NEU-DET 新划分 1440 张，10 / 20 / 40 轮
  ft1             : YOLOv5x@320，龟裂微调第 1 轮（8 轮，lr0=0.002）
  v2              : YOLOv5x@320，接 ft1 龟裂微调第 2 轮（8 轮，lr0=0.001）
  base-n          : YOLOv5n@640，NEU-DET 旧划分 1260 张，100 轮（历史基线）
  （weights/yolov5x.pt、weights/yolov5n.pt 是 COCO 80 类预训练起点，不是缺陷模型，不参与比较）

口径与 `cr7_generalize.py` 完全一致：
  - 主指标 = 类别无关（class-agnostic）AP50 / AP50-95：任意 CR7 缺陷框 vs 任意模型预测框，IoU>=0.5。
  - 预处理 legacy（复刻 val.py）：每个模型用它自己训练时的名义 imgsz：
      x@320 -> 320 内容 + 灰边 -> 352 输入；  base-n@640 -> 640 内容 + 灰边 -> 672 输入
  - NMS iou=0.60，multi_label=0，AP 用 conf>=0.001 全量预测。
  - 逐类命中率：贪心一对一匹配，IoU>=0.5，conf 阈值 0.25 / 0.10。
  - 语义同类命中（参考）：CR7 inclusion->inclusion、pits->pitted_surface、linear->scratches、
    macular->patches 四对近似语义对应。
  - 默认不做去重：CR7-DET 全量 4140 张（原包中有 59 对内容完全相同的重复图）；加 --dedup 可改成 4081 张。

用法（在 D:/Aicbl/CV_Project 下）：
  D:/Aicbl/envs/CV_Project/python.exe project_scripts/cr7_compare.py
  D:/Aicbl/envs/CV_Project/python.exe project_scripts/cr7_compare.py --limit 70 --out results/cr7_compare_smoke
  D:/Aicbl/envs/CV_Project/python.exe project_scripts/cr7_compare.py --dedup

输出（默认 results/cr7_compare/）：
  report.md            比较表 + 逐类命中表 + 自动结论
  comparison.csv       总比较表（机器可读）
  per_class_hit.csv    各模型 × CR7 7 类命中率
  summary.json         全部指标数值（含 conf 曲线）
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "yolov5"))

import cr7_generalize as cg  # noqa: E402  复用数据读取 / 预处理 / 推理评估
from models.experimental import attempt_load  # noqa: E402

C = "cloud_results/YOLOv5x_811"
MODELS = [
    dict(key="e10", label="e10（YOLOv5x@320，10 轮）",
         weights=f"{C}/x320_cpu_results/runs/x320_cpu/weights/best.pt", imgsz=320,
         train="NEU-DET 1440 张，10 轮",
         neu=dict(P=0.6130, R=0.6287, mAP50=0.6213, mAP50_95=0.3191)),
    dict(key="e20", label="e20（YOLOv5x@320，20 轮）",
         weights=f"{C}/x320_cpu_e20_results/runs/x320_cpu_e20/weights/best.pt", imgsz=320,
         train="NEU-DET 1440 张，20 轮",
         neu=dict(P=0.6311, R=0.6521, mAP50=0.6973, mAP50_95=0.3788)),
    dict(key="e40", label="e40（YOLOv5x@320，40 轮）",
         weights=f"{C}/x320_cpu_e40_results/runs/x320_cpu_e40/weights/best.pt", imgsz=320,
         train="NEU-DET 1440 张，40 轮",
         neu=dict(P=0.6714, R=0.6563, mAP50=0.7095, mAP50_95=0.3909)),
    dict(key="ft1", label="ft1（YOLOv5x@320，龟裂微调 1）",
         weights=f"{C}/x320_ft_crazing_results/runs/x320_ft_crazing/weights/best.pt", imgsz=320,
         train="e40 热启动，龟裂×2 微调 8 轮",
         neu=dict(P=0.6506, R=0.7089, mAP50=0.7243, mAP50_95=0.3818)),
    dict(key="v2", label="v2（YOLOv5x@320，龟裂微调 2）",
         weights=f"{C}/x320_ft_crazing_v2_results/runs/x320_ft_crazing_v2/weights/best.pt", imgsz=320,
         train="ft1 热启动，龟裂×3 微调 8 轮",
         neu=dict(P=0.7083, R=0.6672, mAP50=0.7295, mAP50_95=0.3962)),
    dict(key="base-n", label="base-n（YOLOv5n@640，100 轮）",
         weights="runs/train/neu_yolov5n_baseline/weights/best.pt", imgsz=640,
         train="NEU-DET 旧划分 1260 张，100 轮",
         neu=dict(P=0.6402, R=0.7281, mAP50=0.7201, mAP50_95=0.3898)),
]
NEU_NOTE = "NEU 验证（同分布 180 张）"


def pooled_sem(res, tkey="0.10"):
    """四个近似语义映射类的“预测成对应类”命中率（按框数加权）。"""
    pc = res["per_class"]
    n = sum(r["n_gt"] for r in pc if r["semantic_target"])
    if not n:
        return 0.0
    s = sum(r[f"sem_{tkey}"] * r["n_gt"] for r in pc if r["semantic_target"])
    return s / n


def write_csvs(out_dir, rows):
    with open(out_dir / "comparison.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["rank", "model", "train", "cr7_net_input", "params_M",
                    "AP50", "AP50_95", "best_F1", "best_conf", "best_P", "best_R",
                    "P@0.25", "R@0.25", "P@0.10", "R@0.10", "sem_same@0.10",
                    "neu_val_mAP50", "neu_val_mAP50_95", "neu_val_R", "wall_s"])
        for i, r in enumerate(rows, 1):
            w.writerow([i, r["label"], r["train"], f"{r['net']}x{r['net']}", f"{r['params'] / 1e6:.2f}",
                        f"{r['AP50']:.4f}", f"{r['AP50_95']:.4f}", f"{r['F1']:.4f}", f"{r['conf']:.2f}",
                        f"{r['P']:.4f}", f"{r['R']:.4f}", f"{r['P025']:.4f}", f"{r['R025']:.4f}",
                        f"{r['P010']:.4f}", f"{r['R010']:.4f}", f"{r['sem10']:.4f}",
                        f"{r['neu_mAP50']:.4f}", f"{r['neu_mAP50_95']:.4f}", f"{r['neu_R']:.4f}",
                        f"{r['wall_s']:.1f}"])

    with open(out_dir / "per_class_hit.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "cr7_class", "semantic_target", "n_gt", "med_short_px",
                    "hit@0.25", "sem@0.25", "hit@0.10", "sem@0.10"])
        for r in rows:
            for p in r["res"]["per_class"]:
                w.writerow([r["label"], p["cls"], p["semantic_target"] or "", p["n_gt"],
                            "" if p["med_short_px"] is None else f"{p['med_short_px']:.1f}",
                            f"{p['hit_0.25']:.4f}", f"{p['sem_0.25']:.4f}",
                            f"{p['hit_0.10']:.4f}", f"{p['sem_0.10']:.4f}"])


def make_report(out_dir, rows, meta):
    L = []
    w = L.append
    P = cg.pct
    best = rows[0]
    worst = rows[-1]
    ncls = len(cg.CR7_NAMES)

    w("# CR7-DET 全量跨数据集模型比较表（现有全部 NEU-DET 权重）")
    w("")
    w(f"- 运行时间：{meta['time']}；设备：{meta['device']}；用时 {meta['wall_s']:.0f} 秒")
    w(f"- 数据：CR7-DET 全量 {meta['n_all']} 张 / {meta['n_all_box']} 框"
      + (f"，按图片 SHA-256 去重后 {meta['n_img']} 张 / {meta['n_gt']} 框" if meta["dedup"]
         else f"，未去重（原包内含 59 对内容完全相同的重复图），实际评估 {meta['n_img']} 张 / {meta['n_gt']} 框")
      + "；7 个缺陷类全部参与。"
      + ("**（--limit 抽样，仅冒烟，数字不代表全量）**" if meta.get("sampled") else ""))
    w("- 不训练任何模型：把已有的 6 个 NEU-DET 权重直接在 CR7-DET 全量上做推理并计算类别无关指标。")
    w(f"- 输入预处理：legacy（与 val.py 一致）——YOLOv5x@320 用 320 内容+灰边→352×352 输入；"
      "YOLOv5n@640 用 640 内容+灰边→672×672 输入；NMS IoU=0.60、单标签、AP 用 conf≥0.001 的全量预测。")
    w("- **主指标是类别无关（class-agnostic）的**：CR7 的 7 类与 NEU 的 6 类不是同一套标注体系，"
      "把任意 CR7 缺陷框与任意预测框都当作“缺陷”，只看 IoU≥0.5（AP50-95 用 0.5~0.95），衡量“换数据后还能不能找到框”。")
    w("- `语义同类@0.10`：CR7 inclusion→inclusion、pits→pitted_surface、linear→scratches、macular→patches "
      "四对近似映射中，预测成对应 NEU 类的框占这四类总框的比例（人为近似，仅作参考）；"
      "dents / oil_spots / punching 无对应类。")
    w("- `NEU mAP50` 是各自在 NEU-DET 验证集（同分布）上的成绩，仅作“同分布 vs 跨域”的量级对照；"
      "base-n 用的是旧划分（1260/270），其余五个用新划分（1440/180）。")
    w("")

    # ---------- 1 ----------
    w("## 1. 总比较表（按 CR7 类别无关 AP50 降序）")
    w("")
    w("| 排名 | 模型 | 训练数据 / 轮数 | CR7 输入 | 参数量 | CR7 AP50 | AP50-95 | 最佳F1(conf) | P@0.25 | R@0.25 | P@0.10 | R@0.10 | 语义同类@0.10 | NEU mAP50（参考） |")
    w("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, r in enumerate(rows, 1):
        w(f"| {i} | {r['label']} | {r['train']} | {r['net']}×{r['net']} | {r['params'] / 1e6:.1f}M | "
          f"{P(r['AP50'])} | {P(r['AP50_95'])} | {P(r['F1'])} ({r['conf']:.2f}) | {P(r['P025'])} | {P(r['R025'])} | "
          f"{P(r['P010'])} | {P(r['R010'])} | {P(r['sem10'])} | {P(r['neu_mAP50'])} |")
    w("")
    w("> 以上百分比单位均为 %。AP 与 conf 阈值无关；P/R@xx 为固定阈值点；`最佳F1(conf)` 为类别无关曲线上 F1 最大的点。"
      f"指标明细与逐模型报告见 `results/cr7_generalize/`（此前 e40/ft1/v2 的版本为 4081 张去重口径）。")
    w("")

    # ---------- 2 ----------
    w("## 2. CR7 各类命中率（任意预测类别，IoU≥0.5；行=模型，列=CR7 真实类别）")
    for t, tname in (("0.25", "conf 0.25"), ("0.10", "conf 0.10")):
        w("")
        w(f"**@ {tname}**（%，各列分母 = 该类 GT 框数，见下方说明）")
        w("")
        w("| 模型 | " + " | ".join(cg.CR7_NAMES) + " | 7 类平均 |")
        w("|---|" + "---:|" * (ncls + 1))
        n_gt = [r["n_gt"] for r in rows[0]["res"]["per_class"]]
        for r in rows:
            vals = [r["res"]["per_class"][c][f"hit_{t}"] for c in range(ncls)]
            mean_all = sum(v * n for v, n in zip(vals, n_gt)) / max(sum(n_gt), 1)
            w(f"| {r['label']} | " + " | ".join(P(v) for v in vals) + f" | {P(mean_all)} |")
        if t == "0.25":
            w("")
            w("> GT 数：" + "、".join(f"{c}={n}" for c, n in zip(cg.CR7_NAMES, n_gt)) + "。")
    w("")

    # ---------- 3 ----------
    w("## 3. 结论（按本次数字自动生成）")
    w("")
    w(f"- **跨域检出最好的是 {best['label']}**：CR7 全量类别无关 AP50 {P(best['AP50'])}%（AP50-95 {P(best['AP50_95'])}%）；"
      f"最低是 {worst['label']}（AP50 {P(worst['AP50'])}%）。排名：" +
      " > ".join(f"{r['label'].split('（')[0]} {P(r['AP50'])}" for r in rows) + "。")
    xrow = [r for r in rows if r["key"] != "base-n"]
    nrow = [r for r in rows if r["key"] == "base-n"]
    if nrow:
        nr = nrow[0]
        xr = sorted([r for r in rows if r["key"] != "base-n"], key=lambda r: r["AP50"], reverse=True)
        bx = xr[0]
        cmp_txt = (f"高于所有 YOLOv5x@320（其中最好的是 {bx['label'].split('（')[0]} {P(bx['AP50'])}%，高 {abs(nr['AP50'] - bx['AP50']) * 100:.1f} 个点）"
                   if nr["AP50"] > bx["AP50"] else
                   f"低于最好的 YOLOv5x@320 {bx['label'].split('（')[0]}（{P(bx['AP50'])}%，低 {abs(bx['AP50'] - nr['AP50']) * 100:.1f} 个点）")
        w(f"- **小模型 vs 大模型**：base-n 只有 {nr['params'] / 1e6:.1f}M 参数（YOLOv5x 约 {xr[0]['params'] / 1e6:.1f}M 的 1/{xr[0]['params'] / nr['params']:.0f}），"
          f"CR7 AP50 {P(nr['AP50'])}%，{cmp_txt}。注意 base-n 是 @640 训练、CR7 输入 {nr['net']}×{nr['net']}，"
          f"分辨率是 x@320 的 {nr['net'] / xr[0]['net']:.2f} 倍，这一差距里混有分辨率因素（不是同分辨率对照）。"
          f"它的 NEU 验证 mAP50 是 {P(nr['neu_mAP50'])}%（旧划分 1260/270，100 轮）。")
        w(f"- **五个 YOLOv5x@320 之间**：AP50 从 {P(xr[-1]['AP50'])}%（{xr[-1]['label'].split('（')[0]}）到 {P(xr[0]['AP50'])}%（{xr[0]['label'].split('（')[0]}），"
          f"差距 {abs(xr[0]['AP50'] - xr[-1]['AP50']) * 100:.1f} 个点；微调模型（ft1/v2）在 CR7 上的排名：" +
          "、".join(f"{r['label'].split('（')[0]} 第{rows.index(r) + 1}名（{P(r['AP50'])}%）" for r in rows if r["key"] in ("ft1", "v2")) + "。")
    neu_best = max(rows, key=lambda r: r["neu_mAP50"])
    if neu_best["key"] != best["key"]:
        w(f"- **同分布排名不能直接外推**：NEU 验证集 mAP50 最高的是 {neu_best['label'].split('（')[0]}（{P(neu_best['neu_mAP50'])}%），"
          f"但 CR7 全量类别无关 AP50 最高的是 {best['label'].split('（')[0]}（{P(best['AP50'])}%）。")
    pc = best["res"]["per_class"]
    hi = max(pc, key=lambda x: x["hit_0.25"])
    lo = min(pc, key=lambda x: x["hit_0.25"])
    w(f"- **各类难易（{best['label'].split('（')[0]} @conf 0.25）**：最高 `{hi['cls']}` {P(hi['hit_0.25'])}%，"
      f"最低 `{lo['cls']}` {P(lo['hit_0.25'])}%；7 类按命中率排序：" +
      " > ".join(f"{p['cls']} {P(p['hit_0.25'])}" for p in sorted(pc, key=lambda x: x["hit_0.25"], reverse=True)) + "。")
    others_sem = "、".join(f"{r['label'].split('（')[0]} {P(r['sem10'])}%" for r in rows if r["key"] != best["key"])
    w(f"- **类别判读普遍不可靠**：四类语义映射的“预测成对应类”比例只有 {P(best['sem10'])}%（{best['label'].split('（')[0]} @conf 0.10；"
      f"其余：{others_sem}）——域外能发现部分框，但缺陷类型基本对不上。")
    w(f"- **量级**：同数据同分布 NEU 验证 mAP50 为 {P(min(r['neu_mAP50'] for r in rows))}%~{P(max(r['neu_mAP50'] for r in rows))}%，"
      f"换到 CR7-DET 后类别无关 AP50 只有 {P(worst['AP50'])}%~{P(best['AP50'])}%；"
      "CR7 目标尺度更小（框短边中位约 22px@400，NEU 约 45px@200）且每图都有缺陷（无空图，测不了好品误报率）。这些权重都**不适合直接部署到 CR7 这类产线**。")
    w("")
    w("## 4. 口径与限制")
    w("")
    w("- 类别无关口径只回答“找没找到框”，不回答“是什么缺陷”；类别级结论看第 2 节命中率与 `results/cr7_generalize/` 的交叉矩阵。")
    w("- CR7-DET 全量 4140 张（未去重）包含 59 对完全相同的重复图；`--dedup` 可按 SHA-256 去重成 4081 张，对排名无影响。")
    w("- 预处理用各模型自己训练时的名义尺寸（x@320→352、n@640→672），不是同一个网络输入尺寸；这是各模型的原生用法。")
    w("- CR7-DET 与 NEU-DET 来自不同企业/产线/成像条件，本表是零样本域外参考，不等于在 CR7 上训练的精度。")
    w("")
    w("## 5. 输出文件")
    w("")
    w("- `report.md`（本文件）、`comparison.csv`（总表）、`per_class_hit.csv`（逐类命中）、`summary.json`（全部数值+曲线）")
    w("")
    w("重跑命令（在 `D:/Aicbl/CV_Project` 下）：")
    w("")
    w("```bash")
    w("D:/Aicbl/envs/CV_Project/python.exe project_scripts/cr7_compare.py" + meta["cmd_tail"])
    w("```")

    (out_dir / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="CR7-DET 全量跨数据集模型比较表（现有 6 个权重，不训练）")
    ap.add_argument("--out", default="results/cr7_compare")
    ap.add_argument("--limit", type=int, default=0, help="冒烟：每类取 N/7 张（0=全量）")
    ap.add_argument("--dedup", action="store_true", help="按图片 SHA-256 去重（默认不去重，用全量 4140 张）")
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    if args.device:
        dev_str = args.device
    else:
        dev_str = "0" if torch.cuda.is_available() else "cpu"
    if dev_str == "0" and torch.cuda.is_available():
        device = torch.device("cuda:0")
    elif dev_str == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device(dev_str)
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else f"CPU ({os.cpu_count()} 线程)"
    print(f"设备: {device} | {dev_name}")

    out_dir = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = ROOT / "datasets/CR7-DET/full"
    items, info = cg.load_cr7(data_dir, dedup=args.dedup, limit=args.limit)
    print(f"CR7-DET 全量读取：全集 {info['n_all']} 张 / {info['n_all_box']} 框；评估 {info['n_img']} 张 / {info['n_gt']} 框"
          + ("（已 --limit 抽样，仅冒烟）" if info["sampled"] else ""))

    t_all = time.perf_counter()
    rows = []
    for m in MODELS:
        wpath = ROOT / m["weights"]
        if not wpath.exists():
            raise SystemExit(f"权重不存在: {wpath}")
        net = cg.legacy_net_size(m["imgsz"])
        batch = cg.auto_batch(net)
        print(f"\n[{m['key']}] 加载 {m['weights']}  (CR7 输入 {net}, batch {batch})")
        model = attempt_load(str(wpath), device=device)
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        res = cg.eval_one(model, m["key"], items, m["imgsz"], mode="legacy", ml=0, nms_iou=0.60,
                          conf_thres=0.001, device=device, batch=batch, vis_stems=None, vis_dir=None)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        b = res["best"]
        a25, a10 = res["at"]["0.25"], res["at"]["0.10"]
        row = dict(key=m["key"], label=m["label"], train=m["train"], imgsz=m["imgsz"], net=net,
                   params=n_params, AP50=res["AP50"], AP50_95=res["AP50_95"],
                   F1=b["F1"], conf=b["conf"], P=b["P"], R=b["R"],
                   P025=a25["P"], R025=a25["R"], P010=a10["P"], R010=a10["R"],
                   sem10=pooled_sem(res, "0.10"),
                   neu_mAP50=m["neu"]["mAP50"], neu_mAP50_95=m["neu"]["mAP50_95"], neu_R=m["neu"]["R"],
                   wall_s=res["timing"]["wall_s"], res=res)
        rows.append(row)
        print(f"    -> 类别无关 AP50 {row['AP50']*100:.1f} | AP50-95 {row['AP50_95']*100:.1f} | "
              f"R@0.25 {row['R025']*100:.1f} | R@0.10 {row['R010']*100:.1f} | 语义同类@0.10 {row['sem10']*100:.1f} | {row['wall_s']:.0f}s")

    # 按 CR7 AP50 降序（并列时保持原顺序）
    rows.sort(key=lambda r: (-r["AP50"], [m["key"] for m in MODELS].index(r["key"])))

    write_csvs(out_dir, rows)
    meta = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), device=dev_name, n_all=info["n_all"], n_all_box=info["n_all_box"],
                dedup=args.dedup, n_img=info["n_img"], n_gt=info["n_gt"], sampled=info["sampled"],
                wall_s=time.perf_counter() - t_all,
                cmd_tail=" " + " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "")
    make_report(out_dir, rows, meta)
    summary = dict(meta=meta, models=[{k: v for k, v in r.items()} for r in rows])
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n=== 比较表（按 CR7 类别无关 AP50 降序）===")
    print(f"{'模型':28s} {'AP50':>6s} {'AP50-95':>8s} {'R@0.25':>7s} {'R@0.10':>7s} {'NEU mAP50':>10s}")
    for r in rows:
        print(f"{r['key']:28s} {r['AP50']*100:6.1f} {r['AP50_95']*100:8.1f} {r['R025']*100:7.1f} "
              f"{r['R010']*100:7.1f} {r['neu_mAP50']*100:10.1f}")
    print(f"\n报告: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
