#!/usr/bin/env python3
import argparse, csv, json
from pathlib import Path

def load_id_to_file(cv_dir: Path):
    id2file = {}
    p = cv_dir / "meta" / "images.csv"
    if p.exists():
        with p.open(newline="", encoding="utf-8") as f:
            rdr = csv.DictReader(f)
            for r in rdr:
                id2file[r["image_id"]] = r["image_file"]
    return id2file

def load_tagid_to_name(cv_dir: Path):
    """Handles either {tags:[...]} or [...] shapes from Custom Vision."""
    p = cv_dir / "meta" / "tags.json"
    if not p.exists(): return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    tags = data.get("tags", data) if isinstance(data, dict) else data
    m = {}
    if isinstance(tags, list):
        for t in tags:
            tid = t.get("id"); name = t.get("name")
            if tid and name: m[tid] = name
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", default="cv_export", help="cv_export folder")
    ap.add_argument("--tag", default="a", help="tag name to count (case-insensitive)")
    ap.add_argument("--out", default="counts_a.csv", help="output CSV")
    args = ap.parse_args()

    cv_dir = Path(args.cv)
    jl = cv_dir / "meta" / "images_tagged.jsonl"
    if not jl.exists():
        raise SystemExit(f"Missing {jl}")

    id2file = load_id_to_file(cv_dir)
    id2name = load_tagid_to_name(cv_dir)
    target = args.tag.lower()

    rows = []
    with jl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            j = json.loads(line)
            img_id = str(j.get("id"))
            regions = j.get("regions", []) or []
            cnt = 0
            for r in regions:
                # Prefer tagName in the JSONL; fall back to tags.json mapping
                name = r.get("tagName")
                if not name:
                    tid = r.get("tagId")
                    name = id2name.get(tid, "")
                if isinstance(name, str) and name.lower() == target:
                    cnt += 1
            rows.append({
                "image_id": img_id,
                "image_file": id2file.get(img_id, ""),
                f"{args.tag}_regions": cnt,
            })

    # Write CSV
    outp = Path(args.out)
    with outp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "image_file", f"{args.tag}_regions"])
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {outp} with {len(rows)} rows.")

if __name__ == "__main__":
    main()
