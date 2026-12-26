"""
诊断 mAP50-95 偏低的来源（在验证集上跑，不再消耗测试集）。

输出两类信息:
  1. 每个缺陷类别 AP 随 IoU 阈值 (0.50, 0.55, ..., 0.95) 的衰减: 看 AP50 高但 AP75/AP90 掉多少,
     判断是"找得到框"还是"框贴合不准"。
  2. 每个 GT 框在 conf>=0.10 时与同类预测的最大 IoU 分布、以及命中框的宽高比:
     看有多少 GT 其实被发现了但 IoU 差一点 (0.3~0.5)、框是偏大还是偏小。

用法:
  D:/Aicbl/envs/CV_Project/python.exe project_scripts/diag_map.py --split val --out results/diag_map
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project_scripts"))
sys.path.insert(0, str(ROOT / "yolov5"))
import sweep_infer as S  # noqa: E402  (内部会修正 torch.load 并导入 yolov5 模块)
from utils.general import non_max_suppression  # noqa: E402
from utils.metrics import ap_per_class  # noqa: E402

CN = {"crazing": "龟裂", "inclusion": "夹杂物", "patches": "斑块",
      "pitted_surface": "麻点表面", "rolled-in_scale": "轧入氧化皮", "scratches": "划痕"}
WEIGHTS = {
    "e40": "cloud_results/YOLOv5x_811/x320_cpu_e40_results/runs/x320_cpu_e40/weights/best.pt",
    "ft1": "cloud_results/YOLOv5x_811/x320_ft_crazing_results/runs/x320_ft_crazing/weights/best.pt",
    "v2": "cloud_results/YOLOv5x_811/x320_ft_crazing_v2_results/runs/x320_ft_crazing_v2/weights/best.pt",
}


@torch.inference_mode()
def diag_model(model, items, device, conf_match=0.10, nms_iou=0.60, batch=16):
    iouv = torch.linspace(0.5, 0.95, 10)
    corr_all, conf_all, pcls_all, tcls_all = [], [], [], []
    gt_records = []  # (cls, best_iou, w_ratio, h_ratio)
    for s in range(0, len(items), batch):
        chunk = items[s:s + batch]
        im, labels, _ = S.prepare_batch(chunk, 320, "legacy")
        im = im.to(device)
        raw = model(im)[0]
        dets = non_max_suppression(raw, 0.001, nms_iou, multi_label=True, max_det=300)
        for si in range(len(chunk)):
            lb = labels[si]
            pred = dets[si].cpu().numpy()
            npr, nl = len(pred), len(lb)
            lb_t = torch.from_numpy(lb).to(device).float() if nl else torch.zeros((0, 5), device=device)
            if npr and nl:
                c = S.process_batch(dets[si], lb_t, iouv.to(device)).cpu().numpy()
            else:
                c = np.zeros((npr, 10), bool)
            corr_all.append(c)
            conf_all.append(pred[:, 4].astype(np.float32) if npr else np.zeros(0, np.float32))
            pcls_all.append(pred[:, 5].astype(np.float32) if npr else np.zeros(0, np.float32))
            tcls_all.append(lb[:, 0].astype(np.float32) if nl else np.zeros(0, np.float32))
            for g in lb:
                gc = int(g[0])
                gx1, gy1, gx2, gy2 = g[1:5]
                gw, gh = gx2 - gx1, gy2 - gy1
                if npr:
                    same = np.where((pred[:, 5] == gc) & (pred[:, 4] >= conf_match))[0]
                else:
                    same = np.zeros(0, int)
                if len(same):
                    b = pred[same, :4]
                    ix1 = np.maximum(b[:, 0], gx1); iy1 = np.maximum(b[:, 1], gy1)
                    ix2 = np.minimum(b[:, 2], gx2); iy2 = np.minimum(b[:, 3], gy2)
                    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
                    union = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) + gw * gh - inter
                    ious = inter / np.maximum(union, 1e-9)
                    j = int(ious.argmax())
                    bi = float(ious[j])
                    wr = float((b[j, 2] - b[j, 0]) / max(gw, 1e-9))
                    hr = float((b[j, 3] - b[j, 1]) / max(gh, 1e-9))
                else:
                    bi, wr, hr = 0.0, np.nan, np.nan
                gt_records.append((gc, bi, wr, hr))

    correct = np.concatenate(corr_all, 0) if corr_all else np.zeros((0, 10), bool)
    conf = np.concatenate(conf_all, 0)
    pcls = np.concatenate(pcls_all, 0)
    tcls = np.concatenate(tcls_all, 0)
    names = dict(enumerate(S.CLASS_NAMES))
    _, _, _, _, _, ap, ap_class = ap_per_class(correct, conf, pcls, tcls, plot=False, names=names)
    ap_by_cls = {int(c): ap[i] for i, c in enumerate(ap_class)}  # [10] IoU 0.50..0.95

    recs = np.array([(c, bi, wr, hr) for c, bi, wr, hr in gt_records], dtype=float)
    out = dict(ap={c: ap_by_cls.get(c, np.zeros(10)) for c in range(6)}, gt=recs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--weights", nargs="+", default=[f"{k}={v}" for k, v in WEIGHTS.items()])
    ap.add_argument("--conf-match", type=float, default=0.10)
    ap.add_argument("--out", default="results/diag_map")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(f"cuda:{args.device}") if args.device != "cpu" and torch.cuda.is_available() else torch.device("cpu")
    items = S.load_items(ROOT / S.DEFAULT_SPLIT, ROOT / S.DEFAULT_IMAGES, ROOT / S.DEFAULT_LABELS, args.split)
    n_box = sum(len(it["cls"]) for it in items)
    print(f"[data] {args.split}: {len(items)} 张图 / {n_box} 框; device={device}", flush=True)

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    results, rows = {}, []
    for w in args.weights:
        name, path = w.split("=", 1) if "=" in w else (Path(w).stem, w)
        model = S.attempt_load(str((ROOT / path).resolve()), device=device, fuse=True)
        model.eval()
        res = diag_model(model, items, device, conf_match=args.conf_match)
        results[name] = res
        print(f"[{name}] 完成", flush=True)
        for c in range(6):
            a = res["ap"][c]
            g = res["gt"][res["gt"][:, 0] == c]
            bi = g[:, 1]
            hit = bi >= 0.5
            wr = g[hit & ~np.isnan(g[:, 2]), 2]
            hr = g[hit & ~np.isnan(g[:, 3]), 3]
            row = dict(
                model=name, cls=S.CLASS_NAMES[c], cls_cn=CN[S.CLASS_NAMES[c]], gt=len(g),
                AP50=a[0], AP55=a[1], AP60=a[2], AP65=a[3], AP70=a[4], AP75=a[5], AP80=a[6], AP85=a[7], AP90=a[8], AP95=a[9],
                mAP50_95=float(a.mean()),
                iou_ge75=float((bi >= 0.75).mean()), iou_50_75=float(((bi >= 0.5) & (bi < 0.75)).mean()),
                iou_30_50=float(((bi >= 0.3) & (bi < 0.5)).mean()), iou_lt30=float((bi < 0.3).mean()),
                med_iou_hit=float(np.median(bi[hit])) if hit.any() else 0.0,
                w_ratio_med=float(np.median(wr)) if len(wr) else 0.0,
                h_ratio_med=float(np.median(hr)) if len(hr) else 0.0,
            )
            rows.append(row)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    keys = list(rows[0].keys())
    with open(out_dir / "diag_by_class.csv", "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader(); wr.writerows(rows)

    def pct(x):
        return f"{x * 100:.1f}"

    lines = [f"# mAP 诊断（{args.split}，{len(items)} 张图 / {n_box} 框）", "",
             f"- 匹配诊断阈值：同类预测 conf≥{args.conf_match}，NMS IoU 0.60；L320（320 内容 + 灰边 → 352）。",
             "- 说明：`IoU≥0.5` / `IoU 0.3~0.5` 等按每个 GT 的最高同类 IoU 统计，反映“框能不能找到、贴不贴”。", ""]
    for name in results:
        rr = [r for r in rows if r["model"] == name]
        lines += [f"## {name}：逐类 AP 随 IoU 阈值", "",
                  "| 缺陷 | GT数 | AP50 | AP75 | AP90 | mAP50-95 |", "|---|---:|---:|---:|---:|---:|"]
        for r in rr:
            lines.append(f"| {r['cls_cn']} {r['cls']} | {r['gt']} | {pct(r['AP50'])} | {pct(r['AP75'])} | {pct(r['AP90'])} | {pct(r['mAP50_95'])} |")
        lines += ["", f"## {name}：GT 匹配质量（conf≥{args.conf_match}，同类）", "",
                  "| 缺陷 | GT数 | IoU≥0.75 | IoU 0.50~0.75 | IoU 0.30~0.50 | IoU<0.30/无 | 命中中位IoU | 预测/GT 宽中位 | 预测/GT 高中位 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rr:
            lines.append(f"| {r['cls_cn']} | {r['gt']} | {pct(r['iou_ge75'])} | {pct(r['iou_50_75'])} | {pct(r['iou_30_50'])} | {pct(r['iou_lt30'])} | "
                         f"{r['med_iou_hit']:.2f} | {r['w_ratio_med']:.2f} | {r['h_ratio_med']:.2f} |")
        lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("saved", out_dir)


if __name__ == "__main__":
    main()
