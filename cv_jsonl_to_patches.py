#!/usr/bin/env python3
import argparse, csv, json, random
from pathlib import Path
import numpy as np, cv2

def ensure(p): Path(p).mkdir(parents=True, exist_ok=True)

def load_id_to_meta(cv_dir):
    # images.csv: image_file,image_id,originalImageUri,resizedImageUri,thumbnailUri,width,height
    id2meta = {}
    with open(Path(cv_dir)/"meta"/"images.csv", newline="", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            id2meta[r["image_id"]] = {
                "file": r["image_file"],
                "w": int(r["width"]) if r["width"] else None,
                "h": int(r["height"]) if r["height"] else None,
            }
    return id2meta

def load_regions(cv_dir):
    # images_tagged.jsonl lines include .id, .regions (with normalized left/top/width/height), .width/.height
    id2regs = {}
    jl = Path(cv_dir)/"meta"/"images_tagged.jsonl"
    with open(jl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            j = json.loads(line)
            regs = j.get("regions", [])
            id2regs[j["id"]] = regs
    return id2regs

def clip_box(x,y,w,h,W,H):
    x = max(0,int(x)); y=max(0,int(y))
    w = int(min(w, W-x)); h=int(min(h, H-y))
    return (x,y,w,h)

def sample_neg_boxes(W,H, gt_boxes_px, k=50, min_size=12, max_size=128, max_iou=0.05):
    out=[]
    for _ in range(k*5):
        s = random.randint(min_size, max_size)
        x = random.randint(0, max(0, W-s))
        y = random.randint(0, max(0, H-s))
        box = (x,y,s,s)
        # reject if overlaps any GT beyond max_iou
        def iou(a,b):
            ax,ay,aw,ah=a; bx,by,bw,bh=b
            ax2,ay2=ax+aw,ay+ah; bx2,by2=bx+bw,by+bh
            iw=max(0,min(ax2,bx2)-max(ax,bx)); ih=max(0,min(ay2,by2)-max(ay,by))
            inter=iw*ih; union=aw*ah + bw*bh - inter
            return inter/union if union>0 else 0
        if all(iou(box,g)<max_iou for g in gt_boxes_px):
            out.append(box)
        if len(out)>=k: break
    return out

def crop_with_context(img, box, size=128, pad_frac=0.2):
    x,y,w,h=box
    pad=int(pad_frac*max(w,h))
    x0=max(0,x-pad); y0=max(0,y-pad)
    x1=min(img.shape[1], x+w+pad); y1=min(img.shape[0], y+h+pad)
    crop=img[y0:y1, x0:x1]
    return cv2.resize(crop, (size,size), interpolation=cv2.INTER_AREA)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cv", default="cv_export", help="Folder with images/ and meta/")
    ap.add_argument("--out", default="patches128", help="Output patches folder (pos/ neg/)")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--negs-per-image", type=int, default=80)
    ap.add_argument("--seed", type=int, default=1337)
    args=ap.parse_args()
    random.seed(args.seed)

    cv_dir=Path(args.cv)
    images_dir=cv_dir/"images"
    out_pos=Path(args.out)/"pos"; out_neg=Path(args.out)/"neg"
    ensure(out_pos); ensure(out_neg)

    id2meta=load_id_to_meta(cv_dir)
    id2regs=load_regions(cv_dir)

    total_pos=total_neg=0
    for img_id, meta in id2meta.items():
        img_path=images_dir/meta["file"]
        if not img_path.exists(): continue
        img=cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None: continue
        H,W=img.shape[:2]

        # GT boxes in pixels from normalized L,T,W,H
        regs=id2regs.get(img_id, [])
        gt_boxes=[]
        for r in regs:
            l=float(r.get("left",0)); t=float(r.get("top",0))
            w=float(r.get("width",0)); h=float(r.get("height",0))
            x=l*W; y=t*H; bw=w*W; bh=h*H
            x,y,bw,bh=clip_box(x,y,bw,bh,W,H)
            if bw>0 and bh>0:
                gt_boxes.append((x,y,bw,bh))

        # positives
        for i,box in enumerate(gt_boxes):
            crop=crop_with_context(img, box, size=args.size)
            cv2.imwrite(str(out_pos/f"{img_path.stem}_p{i}.jpg"), crop)
            total_pos+=1

        # negatives (simple random windows not overlapping GT)
        negs = sample_neg_boxes(W,H, gt_boxes, k=args.negs_per_image)
        for i,box in enumerate(negs):
            crop=crop_with_context(img, box, size=args.size)
            cv2.imwrite(str(out_neg/f"{img_path.stem}_n{i}.jpg"), crop)
            total_neg+=1

    print(f"[cv_jsonl_to_patches] saved: pos={total_pos}, neg={total_neg} → {args.out}")

if __name__=="__main__":
    main()
