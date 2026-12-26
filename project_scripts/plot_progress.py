#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 runs/<实验>/results.csv 画训练过程曲线（loss / P / R / mAP）。

用法（项目根目录）:
  # 默认读 runs/x416_ft_crazing/results.csv
  D:/Aicbl/envs/CV_Project/python.exe project_scripts/plot_progress.py
  # 指定文件（比如从云端下载的 results.csv）
  D:/Aicbl/envs/CV_Project/python.exe project_scripts/plot_progress.py cloud_results/YOLOv5x_811/x416_ft_v2_results/runs/x416_ft_v2/results.csv -o results/progress_x416_ft_v2.png
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    data = {}
    for r in rows:
        for k, v in r.items():
            if k is None:
                continue
            k = k.strip()
            try:
                data.setdefault(k, []).append(float(v))
            except (TypeError, ValueError):
                pass
    return data


def plot(data, out, title):
    ep = [e + 1 for e in data.get("epoch", list(range(len(next(iter(data.values()))))))]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(title, fontsize=12)

    def line(ax, keys, labels, ylabel):
        for k, lb in zip(keys, labels):
            if k in data:
                ax.plot(ep[:len(data[k])], data[k], marker="o", markersize=3, label=lb)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    line(axes[0][0], ["train/box_loss", "train/obj_loss", "train/cls_loss"], ["box", "obj", "cls"], "loss")
    axes[0][0].set_title("train loss")
    line(axes[0][1], ["val/box_loss", "val/obj_loss", "val/cls_loss"], ["box", "obj", "cls"], "loss")
    axes[0][1].set_title("val loss")
    line(axes[1][0], ["metrics/precision", "metrics/recall"], ["P", "R"], "score")
    axes[1][0].set_title("precision / recall")
    axes[1][1].plot(ep, data.get("metrics/mAP_0.5", []), marker="o", markersize=3, label="mAP50")
    axes[1][1].plot(ep, data.get("metrics/mAP_0.5:0.95", []), marker="o", markersize=3, label="mAP50-95")
    axes[1][1].set_title("mAP")
    axes[1][1].set_xlabel("epoch")
    axes[1][1].grid(alpha=0.3)
    axes[1][1].legend(fontsize=8)
    # 标出 mAP50-95 最佳轮
    m = data.get("metrics/mAP_0.5:0.95", [])
    if m:
        i = max(range(len(m)), key=lambda j: m[j])
        axes[1][1].annotate(f"best ep{i + 1}: {m[i]:.4f}", xy=(ep[i], m[i]),
                            xytext=(0, 12), textcoords="offset points", ha="center", fontsize=8, color="red")
        axes[1][1].scatter([ep[i]], [m[i]], color="red", zorder=5, s=30)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="画训练过程曲线")
    ap.add_argument("csv", nargs="?", default=str(ROOT / "runs/x416_ft_crazing/results.csv"))
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()
    p = Path(args.csv)
    if not p.is_file():
        raise SystemExit(f"找不到 {p}（云端路径: runs/x416_ft_crazing/results.csv，"
                         f"或先下载到本机再传路径）")
    data = load(p)
    out = Path(args.out) if args.out else p.with_name("progress.png")
    plot(data, out, p.parent.name)
    n = len(data.get("epoch", []))
    m50 = data.get("metrics/mAP_0.5", [])
    m95 = data.get("metrics/mAP_0.5:0.95", [])
    print(f"{n} 轮; 最新 mAP50 {m50[-1]:.4f} mAP50-95 {m95[-1]:.4f}" if m50 and m95 else f"{n} 轮")
    if m95:
        i = max(range(len(m95)), key=lambda j: m95[j])
        print(f"最佳 mAP50-95: ep{i + 1} = {m95[i]:.4f} (mAP50 {m50[i]:.4f})" if m50 else f"最佳 mAP50-95: ep{i + 1} = {m95[i]:.4f}")
    print(f"图: {out}")


if __name__ == "__main__":
    main()
