#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""为汇报 PPT 生成纯折线图版（无内嵌表格），按版面尺寸定制字号。

输出到 模型指标对比汇报/assets/：
  <key>_std.png   720x400  显示尺寸（figsize 7.2x4.0）
  <key>_wide.png  1160x344 显示尺寸（figsize 11.6x3.44）
  <key>_big.png   836x464  显示尺寸（figsize 8.36x4.64）
同时复制总览拼图为 overview_grid.png。
"""
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PROJ = ROOT / "模型指标对比汇报"
ASSETS = PROJ / "assets"

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
CN = ["龟裂", "夹杂物", "斑块", "麻点表面", "轧入氧化皮", "划痕"]

COLORS = {"P": "#1f77b4", "R": "#ff7f0e", "AP50": "#2ca02c", "AP": "#d62728"}
LABELS = {"P": "精确率 P", "R": "召回率 R", "AP50": "AP50 (mAP50)", "AP": "AP50-95 (mAP50-95)"}
MARKERS = {"P": "o", "R": "s", "AP50": "^", "AP": "D"}

MODELS = [
    ("e40", "e40"),
    ("ft1", "ft1"),
    ("v2", "v2"),
    ("mosaic02", "mosaic02"),
    ("x416", "x416"),
    ("x416cr", "x416cr"),
    ("x416+flip|wbf", "b_x416_flip"),
    ("x416cr+flip|wbf", "x416cr_flip"),
    ("x416+x416cr+flip|wbf", "fusion_dual"),
]


def load_sweep_l320(csv_path, keep):
    out = {}
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
    for r in rows:
        if r["model"] in keep and r.get("key") == "L320" and r.get("iou") == "0.6" and r.get("multi_label") == "1":
            out[r["model"]] = {
                "P": [float(r["Pdef_" + c]) * 100 for c in CLASSES],
                "R": [float(r["Rdef_" + c]) * 100 for c in CLASSES],
                "AP50": [float(r["AP50_" + c]) * 100 for c in CLASSES],
                "AP": [float(r["AP_" + c]) * 100 for c in CLASSES],
            }
    return out


def load_ensemble(path):
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for name, r in d["results"].items():
        cw = r["classwise_policy"]["0.08"]
        P, R = [], []
        for c in CLASSES:
            if c == "crazing":
                P.append(cw["crazing_P"] * 100)
                R.append(cw["crazing_R"] * 100)
            else:
                P.append(r["Pdef"][c] * 100)
                R.append(r["Rdef"][c] * 100)
        out[name] = {
            "P": P, "R": R,
            "AP50": [r["AP50"][c] * 100 for c in CLASSES],
            "AP": [r["AP"][c] * 100 for c in CLASSES],
        }
    return out


def draw(item, figsize, out_path, lw=2.0, ms=5.5, fs_tick=10, fs_leg=10, fs_val=9):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    xs = list(range(len(CLASSES)))
    for k in ("P", "R", "AP50", "AP"):
        ax.plot(xs, item[k], color=COLORS[k], marker=MARKERS[k], linewidth=lw,
                markersize=ms, label=LABELS[k], zorder=3)
    for x, y in zip(xs, item["AP"]):
        ax.annotate("%.1f" % y, (x, y), textcoords="offset points", xytext=(0, -14),
                    ha="center", fontsize=fs_val, color=COLORS["AP"])
    ax.set_xticks(xs)
    ax.set_xticklabels(CN, fontsize=fs_tick, color="#26282E")
    ax.set_xlim(-0.28, len(CLASSES) - 0.72)
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.tick_params(axis="y", labelsize=fs_tick - 1, colors="#555555")
    ax.tick_params(axis="x", length=0, pad=6)
    ax.grid(axis="y", alpha=0.35, linestyle="--", linewidth=0.7, color="#9aa3ad")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9aa3ad")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=fs_leg,
              frameon=False, handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    data = {}
    data.update(load_sweep_l320(RES / "sweep_test" / "ap_by_class.csv", {"e40", "ft1", "v2"}))
    data.update(load_sweep_l320(RES / "sweep_test_new" / "ap_by_class.csv", {"mosaic02"}))
    data.update(load_ensemble(RES / "ensemble_test_x416cr" / "summary.json"))

    sizes = {
        "std": dict(figsize=(7.2, 4.0), lw=1.9, ms=5.2, fs_tick=10, fs_leg=9.5, fs_val=8.5),
        "wide": dict(figsize=(11.6, 3.44), lw=1.9, ms=5.2, fs_tick=10, fs_leg=10, fs_val=8.5),
        "big": dict(figsize=(8.36, 4.64), lw=2.1, ms=6.0, fs_tick=11, fs_leg=10.5, fs_val=9.5),
    }
    for key, short in MODELS:
        for tag, kw in sizes.items():
            draw(data[key], out_path=ASSETS / ("%s_%s.png" % (short, tag)), **kw)

    shutil.copyfile(RES / "model_metrics_test_lines_grid.png", ASSETS / "overview_grid.png")
    print("assets written:", len(list(ASSETS.glob("*.png"))))


if __name__ == "__main__":
    main()
