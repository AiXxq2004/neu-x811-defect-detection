#!/usr/bin/env python3
"""NEU-DET 云端训练只读监控面板。

用法（在魔搭终端）:
    cd /mnt/workspace/NEU_X811
    python monitor.py --name x320_cpu_e40

每 15 秒刷新：进程状态、轮次进度条、最近指标、最佳轮、mAP 走势、预计完成时间。
只读 runs/ 与 logs/，不会干扰训练。Ctrl+C 退出。
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
C = dict(g="\033[32m", r="\033[31m", y="\033[33m", b="\033[1m", x="\033[0m")
BLOCKS = "▁▂▃▄▅▆▇█"


def find_proc(name):
    hits = []
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            raw = open(f"/proc/{p}/cmdline", "rb").read()
        except Exception:
            continue
        cmd = raw.decode("utf-8", "ignore").replace("\x00", " ")
        if ("run.py" in cmd or "finetune.py" in cmd) and name in cmd and p != str(os.getpid()):
            hits.append(int(p))
    return hits


def read_results(run):
    f = run / "results.csv"
    out = []
    if not f.is_file():
        return out
    with f.open(encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            k = {key.strip(): (v or "").strip() for key, v in r.items() if key}
            try:
                out.append({kk: k[kk] for kk in (
                    "epoch", "metrics/precision", "metrics/recall",
                    "metrics/mAP_0.5", "metrics/mAP_0.5:0.95")})
            except KeyError:
                pass
    return out


def log_tail(path):
    with path.open("rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 6000))
        txt = f.read().decode("utf-8", "ignore")
    lines = [l.strip() for l in txt.replace("\r", "\n").splitlines() if l.strip()]
    return lines[-1] if lines else ""


def spark(vals):
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return BLOCKS[0] * len(vals)
    return "".join(BLOCKS[min(7, int((v - lo) / (hi - lo) * 7 + 0.5))] for v in vals)


def bar(frac, width=30):
    n = max(0, min(width, int(frac * width)))
    return "█" * n + "░" * (width - n)


def render(name):
    run = ROOT / "runs" / name
    exp = {}
    if (run / "experiment.json").is_file():
        try:
            exp = json.loads((run / "experiment.json").read_text())
        except Exception:
            exp = {}
    total = exp.get("epochs", 0)
    rows = read_results(run)
    done = len(rows)
    procs = find_proc(name)
    completed = (run / "completed.json").is_file()
    zipf = ROOT / f"{name}_results.zip"

    W = 76
    out = [C["b"] + "=" * W + C["x"],
           C["b"] + f" NEU-DET 训练监控   {time.strftime('%H:%M:%S')}" + C["x"],
           C["b"] + "=" * W + C["x"]]
    if completed:
        st = f"{C['g']}● 训练已完成{C['x']}"
    elif procs:
        st = f"{C['g']}● 运行中{C['x']} (PID {procs[0]})"
    else:
        st = f"{C['r']}● 已停止 / 无训练进程 !!!{C['x']}"
    out.append(f" 实验 {name:<16} 总轮数 {total:<3}  {st}")
    if total:
        out.append(f" 进度 [{bar(done / total)}] {done:>2}/{total} 轮 ({done / total * 100:5.1f}%)")

    logdir = ROOT / "logs"
    logs = sorted(logdir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    lg = logs[0] if logs else None
    if lg and procs:
        t = log_tail(lg)
        m = re.search(r"(\d+)/720", t)
        cur = f"第 {done + 1} 轮训练中: {m.group(1)}/720 批" if m else f"第 {done + 1} 轮训练中"
        stamp = time.strftime("%H:%M:%S", time.localtime(lg.stat().st_mtime))
        out.append(f" 当前 {cur}   日志 {lg.name} @{stamp}")
        if time.time() - lg.stat().st_mtime > 600:
            out.append(f" {C['y']}⚠ 日志超过 10 分钟未更新，可能卡住或已停，请检查{C['x']}")
    elif lg:
        out.append(f" 最新日志 {lg.name}")

    if rows:
        last = rows[-1]
        g = lambda k: float(last[k]) * 100
        out.append(f" 最近 ep{last['epoch']}: P {g('metrics/precision'):5.2f}%  R {g('metrics/recall'):5.2f}%"
                   f"  mAP50 {g('metrics/mAP_0.5'):5.2f}%  mAP50-95 {g('metrics/mAP_0.5:0.95'):5.2f}%")
        best = max(rows, key=lambda r: 0.1 * float(r["metrics/mAP_0.5"]) + 0.9 * float(r["metrics/mAP_0.5:0.95"]))
        out.append(f" 最佳 ep{best['epoch']}: mAP50 {float(best['metrics/mAP_0.5']) * 100:5.2f}%"
                   f"  mAP50-95 {float(best['metrics/mAP_0.5:0.95']) * 100:5.2f}%")
        vals = [float(r["metrics/mAP_0.5:0.95"]) * 100 for r in rows]
        out.append(f" mAP50-95 走势(ep0..ep{done - 1}): {spark(vals)}")
        out.append(f"   范围 {min(vals):.2f}% ~ {max(vals):.2f}%  (每字符 1 轮，最右是最新轮)")

    et = run / "epoch_times.csv"
    if et.is_file() and total > done:
        try:
            ts = [float(r["train_val_save_seconds"]) for r in csv.DictReader(et.open())]
            mean = sum(ts) / len(ts)
            pace = (ts[-1] + mean) / 2
            rem = (total - done) * pace + 300
            eta = time.strftime("%H:%M", time.localtime(time.time() + rem))
            out.append(f" 单轮均值 {mean:.0f}s  预计还需约 {rem / 3600:.2f} 小时，约 {eta} 结束(含最终验证/打包)")
        except Exception:
            pass

    if completed:
        out.append(f" {C['g']}训练完成: completed.json 已生成{C['x']}")
        if zipf.is_file():
            out.append(f" 结果包 {zipf.name}  {zipf.stat().st_size / 1048576:.1f} MB  可下载")
        else:
            out.append(" 结果包尚未生成/正在打包")
    elif not procs:
        out.append(f" {C['r']}请执行: bash yolov5x_811/start.sh resume --device cpu --name {name}{C['x']}")
    out.append(C["b"] + "=" * W + C["x"])
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="x320_cpu_e40")
    ap.add_argument("--interval", type=float, default=15)
    a = ap.parse_args()
    last_state = None
    try:
        while True:
            s = render(a.name)
            state = "run" if "运行中" in s else ("done" if "已完成" in s else "stop")
            if last_state and state != last_state:
                sys.stdout.write("\a")
            last_state = state
            sys.stdout.write("\033[2J\033[H" + s + f"\n 每 {a.interval:.0f}s 自动刷新  Ctrl+C 退出 (只读，不影响训练)\n")
            sys.stdout.flush()
            time.sleep(a.interval)
    except KeyboardInterrupt:
        print("\n已退出监控")


if __name__ == "__main__":
    main()
