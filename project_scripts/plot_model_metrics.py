#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试集各模型六类缺陷四指标折线图（P / R / AP50 / AP50-95）。

用法（项目根目录）:
  D:/Aicbl/envs/CV_Project/python.exe project_scripts/plot_model_metrics.py

输出:
  results/model_metrics_test_lines/<模型>.png   每个模型单独一张（折线 + 数值表）
  results/model_metrics_test_lines_grid.png     3x3 拼图总览

口径:
  - 测试集 180 张 / 429 框；L320（352 输入）、NMS IoU 0.60、multi_label=1
  - e40 / ft1 / v2 / mosaic02：conf = 0.13（默认阈值）
  - x416 / x416cr / 方案B / x416cr+flip / 双模型融合：部署阈值（龟裂 0.08、其余 0.13）
  - AP 与阈值无关
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT_DIR = RES / "model_metrics_test_lines"
GRID_PNG = RES / "model_metrics_test_lines_grid.png"

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
CN = ["龟裂", "夹杂物", "斑块", "麻点表面", "轧入氧化皮", "划痕"]


def load_sweep_l320(csv_path):
    out = {}
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
    for r in rows:
        if r.get("key") == "L320" and r.get("iou") == "0.6" and r.get("multi_label") == "1":
            ap50 = [float(r["AP50_" + c]) * 100 for c in CLASSES]
            ap = [float(r["AP_" + c]) * 100 for c in CLASSES]
            out[r["model"]] = {
                "P": [float(r["Pdef_" + c]) * 100 for c in CLASSES],
                "R": [float(r["Rdef_" + c]) * 100 for c in CLASSES],
                "AP50": ap50,
                "AP": ap,
                "mAP50": sum(ap50) / 6.0,
                "mAP50_95": sum(ap) / 6.0,
            }
    return out


def load_ensemble(path, deploy_crazing="0.08"):
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for name, r in d["results"].items():
        cw = r["classwise_policy"][deploy_crazing]
        P = []
        R = []
        for c in CLASSES:
            if c == "crazing":
                P.append(cw["crazing_P"] * 100)
                R.append(cw["crazing_R"] * 100)
            else:
                P.append(r["Pdef"][c] * 100)
                R.append(r["Rdef"][c] * 100)
        out[name] = {
            "P": P,
            "R": R,
            "AP50": [r["AP50"][c] * 100 for c in CLASSES],
            "AP": [r["AP"][c] * 100 for c in CLASSES],
            "mAP50": r["mAP50"] * 100,
            "mAP50_95": r["mAP50_95"] * 100,
        }
    return out


MODELS = [
    ("e40", "e40 基线（40轮）", "conf 0.13"),
    ("ft1", "ft1 龟裂过采样微调", "conf 0.13"),
    ("v2", "v2 低 lr 微调", "conf 0.13"),
    ("mosaic02", "mosaic02 低 Mosaic 微调", "conf 0.13"),
    ("x416", "x416_ft_v2 单模型部署（1次前向）", "龟裂0.08 / 其余0.13"),
    ("x416cr", "x416_ft_crazing 单模型（1次前向）", "龟裂0.08 / 其余0.13"),
    ("x416+flip|wbf", "方案B：x416+翻转TTA+WBF（2次前向）", "龟裂0.08 / 其余0.13"),
    ("x416cr+flip|wbf", "x416cr+翻转TTA+WBF（2次前向）", "龟裂0.08 / 其余0.13"),
    ("x416+x416cr+flip|wbf", "双模型融合（4次前向，推荐精度）", "龟裂0.08 / 其余0.13"),
]

COLORS = {"P": "#1f77b4", "R": "#ff7f0e", "AP50": "#2ca02c", "AP": "#d62728"}
LABELS = {"P": "精确率 P", "R": "召回率 R", "AP50": "AP50 (mAP50)", "AP": "AP50-95 (mAP50-95)"}
MARKERS = {"P": "o", "R": "s", "AP50": "^", "AP": "D"}


def draw_lines(ax, item, compact, show_legend):
    xs = list(range(len(CLASSES)))
    for k in ("P", "R", "AP50", "AP"):
        ax.plot(xs, item[k], color=COLORS[k], marker=MARKERS[k],
                linewidth=1.7, markersize=4 if compact else 6, label=LABELS[k])
    ax.set_xticks(xs)
    ax.set_xticklabels(CN, fontsize=8 if compact else 10.5)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlim(-0.25, len(CLASSES) - 0.75)
    ax.grid(alpha=0.3, linestyle="--", linewidth=0.6)
    if show_legend:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4,
                  fontsize=8.5, frameon=False, handlelength=1.8, columnspacing=1.2)


def main():
    sweep = {}
    sweep.update(load_sweep_l320(RES / "sweep_test" / "ap_by_class.csv"))
    sweep.update(load_sweep_l320(RES / "sweep_test_new" / "ap_by_class.csv"))
    ens = load_ensemble(RES / "ensemble_test_x416cr" / "summary.json")

    data = {}
    for key, title, sub in MODELS:
        data[key] = ens[key] if key in ens else sweep[key]

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 每个模型单独一张：上方折线 + 下方数值表
    for key, title, sub in MODELS:
        item = data[key]
        fig = plt.figure(figsize=(9.4, 6.6))
        ax = fig.add_axes([0.075, 0.40, 0.90, 0.42])
        draw_lines(ax, item, compact=False, show_legend=True)
        ax.set_title("%s\n测试集六类缺陷四指标（%s）  整体 mAP50=%.2f  mAP50-95=%.2f"
                     % (title, sub, item["mAP50"], item["mAP50_95"]),
                     fontsize=11.5, fontweight="bold", pad=28)

        rows = ["P", "R", "AP50", "AP"]
        row_names = ["精确率 P", "召回率 R", "AP50", "AP50-95"]
        cells = [["%.1f" % v for v in item[k]] for k in rows]
        tax = fig.add_axes([0.075, 0.04, 0.90, 0.26])
        tax.axis("off")
        tbl = tax.table(cellText=cells, rowLabels=row_names, colLabels=CN,
                        loc="center", cellLoc="center", colWidths=[0.145] * 6,
                        rowLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9.5)
        tbl.scale(1.0, 1.55)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("#cccccc")
            if r == 0:
                cell.set_facecolor("#f0f0f0")
                cell.set_text_props(fontweight="bold")
            elif c == -1:
                cell.set_facecolor("#f7f7f7")
                cell.set_text_props(fontweight="bold",
                                    color=COLORS[rows[r - 1]] if r >= 1 else "black")
            else:
                cell.set_facecolor("white")

        safe = key.replace("|", "_").replace("+", "-")
        fig.savefig(OUT_DIR / (safe + ".png"), dpi=150)
        plt.close(fig)

    # 3x3 拼图总览（共享图例置顶）
    fig, axes = plt.subplots(3, 3, figsize=(17.5, 12))
    for ax, (key, title, sub) in zip(axes.ravel(), MODELS):
        item = data[key]
        draw_lines(ax, item, compact=True, show_legend=False)
        ax.set_title("%s\nmAP50=%.2f  mAP50-95=%.2f（%s）"
                     % (title, item["mAP50"], item["mAP50_95"], sub),
                     fontsize=9.5, fontweight="bold")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965),
               ncol=4, fontsize=11, frameon=False)
    fig.suptitle("测试集（180 张 / 429 框）各模型六类缺陷 P / R / AP50 / AP50-95 折线图",
                 fontsize=14.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    fig.savefig(GRID_PNG, dpi=150)
    plt.close(fig)

    print("saved:", OUT_DIR)
    print("saved:", GRID_PNG)


if __name__ == "__main__":
    main()
