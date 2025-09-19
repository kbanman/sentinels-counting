#!/usr/bin/env python3
import argparse, csv, math
from pathlib import Path
from statistics import mean

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def pick_col(cols, candidates):
    cand = [c for c in candidates if c in cols]
    if not cand:
        raise SystemExit(f"Couldn't find any of {candidates} in columns: {cols}")
    return cand[0]

def normalize_name(s: str) -> str:
    # compare by lowercase basename only
    return Path(s).name.lower()

def main():
    ap = argparse.ArgumentParser(description="Compare predicted counts vs ground-truth tag counts per image")
    ap.add_argument("--pred", required=True, help="predicted counts CSV (e.g., counts.csv with columns: image,count)")
    ap.add_argument("--gt", required=True, help="ground-truth CSV (e.g., counts_a.csv with columns: image_file,a_regions)")
    ap.add_argument("--out", default="compare_counts.csv", help="output CSV with per-image diffs")
    ap.add_argument("--tag", default="a", help="tag name used in counts_a.csv (default: a)")
    args = ap.parse_args()

    pred_rows = read_csv(args.pred)
    gt_rows   = read_csv(args.gt)

    if not pred_rows:
        raise SystemExit(f"No rows in {args.pred}")
    if not gt_rows:
        raise SystemExit(f"No rows in {args.gt}")

    # auto-detect columns
    pred_cols = pred_rows[0].keys()
    gt_cols   = gt_rows[0].keys()

    pred_name_col = pick_col(pred_cols, ["image", "image_file", "file", "filename", "name"])
    pred_count_col = pick_col(pred_cols, ["count", "pred", "pred_count"])

    gt_name_col = pick_col(gt_cols, ["image_file", "image", "file", "filename", "name"])
    gt_count_col = f"{args.tag}_regions"
    if gt_count_col not in gt_cols:
        # fallback: try to find a *_regions column
        fallback = [c for c in gt_cols if c.endswith("_regions")]
        if len(fallback) == 1:
            gt_count_col = fallback[0]
        else:
            raise SystemExit(f"Couldn't find '{gt_count_col}' in {args.gt} (available: {gt_cols})")

    # build index from gt by filename
    gt_index = {}
    for r in gt_rows:
        name = normalize_name(r[gt_name_col])
        try:
            gt_index[name] = int(float(r[gt_count_col]))
        except ValueError:
            gt_index[name] = 0

    # compare
    out_rows = []
    diffs, preds, gts = [], [], []
    missing_in_gt, missing_in_pred = [], []

    for r in pred_rows:
        name_raw = r[pred_name_col]
        name = normalize_name(name_raw)
        try:
            pred_c = int(float(r[pred_count_col]))
        except ValueError:
            pred_c = 0

        if name not in gt_index:
            missing_in_gt.append(name_raw)
            continue

        gt_c = gt_index[name]
        d = pred_c - gt_c
        out_rows.append({
            "image": name_raw,
            "pred_count": pred_c,
            "gt_count": gt_c,
            "diff_pred_minus_gt": d,
            "abs_diff": abs(d)
        })
        diffs.append(d); preds.append(pred_c); gts.append(gt_c)

    # also find items present only in gt
    pred_names = {normalize_name(r[pred_name_col]) for r in pred_rows}
    for r in gt_rows:
        nm = normalize_name(r[gt_name_col])
        if nm not in pred_names:
            missing_in_pred.append(r[gt_name_col])

    # write CSV
    out_path = Path(args.out)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image","pred_count","gt_count","diff_pred_minus_gt","abs_diff"])
        w.writeheader()
        w.writerows(out_rows)

    # summary
    n = len(out_rows)
    mae = mean([abs(d) for d in diffs]) if n else 0.0
    rmse = math.sqrt(mean([d*d for d in diffs])) if n else 0.0
    bias = mean(diffs) if n else 0.0
    exact = sum(1 for d in diffs if d == 0)
    exact_pct = (exact / n * 100) if n else 0.0

    # simple Pearson r
    def pearson(x, y):
        if len(x) < 2: return float("nan")
        mx, my = mean(x), mean(y)
        num = sum((a-mx)*(b-my) for a,b in zip(x,y))
        denx = math.sqrt(sum((a-mx)**2 for a in x))
        deny = math.sqrt(sum((b-my)**2 for b in y))
        return num / (denx*deny) if denx>0 and deny>0 else float("nan")
    r = pearson(preds, gts) if n else float("nan")

    print(f"Wrote {out_path} ({n} matched images).")
    print(f"Exact matches: {exact}/{n} ({exact_pct:.1f}%)")
    print(f"MAE:  {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"Bias (pred-gt): {bias:.3f}")
    print(f"Pearson r: {r:.3f}")

    if missing_in_gt:
        print(f"\n{len(missing_in_gt)} images present in pred but missing in gt (first 10):")
        for nm in missing_in_gt[:10]:
            print("  -", nm)
    if missing_in_pred:
        print(f"\n{len(missing_in_pred)} images present in gt but missing in pred (first 10):")
        for nm in missing_in_pred[:10]:
            print("  -", nm)

if __name__ == "__main__":
    main()
