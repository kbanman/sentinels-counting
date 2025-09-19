#!/usr/bin/env python3
import os, sys, json, time, math, argparse, pathlib, csv, re
from urllib.parse import urlparse
import requests
from tqdm import tqdm

# ---------------------------
# Helpers
# ---------------------------

def env(name, default=None, required=False):
    v = os.getenv(name, default)
    if required and not v:
        print(f"Missing required env var: {name}", file=sys.stderr); sys.exit(2)
    return v

def ensure_dir(p):
    pathlib.Path(p).mkdir(parents=True, exist_ok=True)

def clean_filename(name: str) -> str:
    # make a safe-ish filename
    return re.sub(r'[^A-Za-z0-9._-]+', '_', name)

def last_path_segment(u: str) -> str:
    try:
        return pathlib.Path(urlparse(u).path).name or "image"
    except Exception:
        return "image"

# ---------------------------
# API
# ---------------------------

class CustomVisionExporter:
    def __init__(self, endpoint: str, training_key: str, project_id: str, iteration_id: str|None):
        self.endpoint = endpoint.rstrip("/")
        self.training_key = training_key
        self.project_id = project_id
        self.iteration_id = iteration_id
        self.session = requests.Session()
        self.session.headers.update({"Training-Key": self.training_key})

    def _url(self, path: str) -> str:
        return f"{self.endpoint}/customvision/v3.3/training/projects/{self.project_id}{path}"

    def list_tags(self):
        url = self._url("/tags")
        params = {}
        if self.iteration_id: params["iterationId"] = self.iteration_id
        r = self.session.get(url, params=params, timeout=60)
        r.raise_for_status()
        data = r.json()
        # API returns: { "tags": [ { "id": "...","name":"..." }, ... ] } or sometimes just list
        tags = data.get("tags", data)
        return {t["id"]: t["name"] for t in tags}

    def list_tagged_images(self, take=256):
        # Paginates through all tagged images (max 256 per page per docs) :contentReference[oaicite:5]{index=5}
        skip = 0
        while True:
            params = {"take": take, "skip": skip}
            if self.iteration_id: params["iterationId"] = self.iteration_id
            url = self._url("/images/tagged")
            r = self.session.get(url, params=params, timeout=120)
            r.raise_for_status()
            batch = r.json()
            if not batch: break
            yield from batch
            skip += len(batch)

# ---------------------------
# Export logic
# ---------------------------

def to_yolo_line(tag_index: int, left: float, top: float, width: float, height: float) -> str:
    # Custom Vision boxes are normalized left/top/width/height
    cx = left + width/2.0
    cy = top  + height/2.0
    return f"{tag_index} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}"

def main():
    ap = argparse.ArgumentParser(description="Export labeled images & annotations from Azure Custom Vision")
    ap.add_argument("--endpoint", default=env("AZURE_CUSTOMVISION_ENDPOINT"), help="Training endpoint URL (e.g., https://westus.api.cognitive.microsoft.com)")
    ap.add_argument("--training-key", default=env("AZURE_CUSTOMVISION_TRAINING_KEY"), help="Training key")
    ap.add_argument("--project-id", default=env("AZURE_CUSTOMVISION_PROJECT_ID"), help="Project GUID")
    ap.add_argument("--iteration-id", default=os.getenv("AZURE_CUSTOMVISION_ITERATION_ID"), help="Optional iteration GUID (defaults to workspace iteration)")
    ap.add_argument("--out", required=True, help="Output folder")
    ap.add_argument("--download-original", action="store_true", help="Download originalImageUri (falls back to resizedImageUri)")
    ap.add_argument("--rate-limit", type=float, default=10.0, help="Max image downloads per second")
    args = ap.parse_args()

    if not args.endpoint or not args.training_key or not args.project_id:
        ap.error("Please provide endpoint, training-key, and project-id (flags or env).")

    out_root = pathlib.Path(args.out)
    dir_images = out_root / "images"
    dir_yolo   = out_root / "labels_yolo"
    dir_meta   = out_root / "meta"
    for d in (dir_images, dir_yolo, dir_meta): ensure_dir(d)

    exporter = CustomVisionExporter(args.endpoint, args.training_key, args.project_id, args.iteration_id)

    # 1) Fetch tags (stable class mapping)
    print("Fetching tags…")
    tag_map = exporter.list_tags()  # id -> name
    # Create deterministic class index (sorted by name)
    tag_ids_sorted = [tid for tid,_ in sorted(tag_map.items(), key=lambda kv: kv[1].lower())]
    tag_index = {tid: i for i, tid in enumerate(tag_ids_sorted)}
    with open(dir_meta / "tags.json", "w") as f:
        json.dump({"classes": [{ "id": tid, "name": tag_map[tid], "index": tag_index[tid]} for tid in tag_ids_sorted]}, f, indent=2)
    print(f"Found {len(tag_index)} tags.")

    # 2) Prepare CSV writers
    ann_csv_path = dir_meta / "annotations.csv"
    img_csv_path = dir_meta / "images.csv"
    with open(ann_csv_path, "w", newline="") as ann_csv, open(img_csv_path, "w", newline="") as img_csv:
        ann_w = csv.writer(ann_csv)
        img_w = csv.writer(img_csv)
        ann_w.writerow(["image_file","image_id","type","tag_name","tag_id","left","top","width","height"])
        img_w.writerow(["image_file","image_id","originalImageUri","resizedImageUri","thumbnailUri","width","height"])

        # 3) Page through tagged images
        print("Listing tagged images (paging)…")
        download_pause = 1.0 / max(0.1, args.rate_limit)
        downloaded = 0
        for img in tqdm(exporter.list_tagged_images(), unit="img"):
            image_id = img.get("id")
            width    = img.get("width")
            height   = img.get("height")
            o_uri    = img.get("originalImageUri")
            r_uri    = img.get("resizedImageUri")
            t_uri    = img.get("thumbnailUri")
            tags     = img.get("tags", [])
            regions  = img.get("regions", [])

            # Decide local filename
            # Prefer original filename from URL; fall back to image_id.jpg
            base = clean_filename(last_path_segment(o_uri or r_uri or t_uri) or f"{image_id}.jpg")
            if not base.lower().endswith((".jpg",".jpeg",".png",".bmp",".tif",".tiff")):
                base += ".jpg"
            local_img_path = dir_images / base

            # CSV: per-image row
            img_w.writerow([base, image_id, o_uri, r_uri, t_uri, width, height])

            # Download image if requested (original preferred)
            if args.download_original and (o_uri or r_uri) and not local_img_path.exists():
                try:
                    url = o_uri or r_uri
                    with exporter.session.get(url, stream=True, timeout=120) as resp:
                        resp.raise_for_status()
                        with open(local_img_path, "wb") as f:
                            for chunk in resp.iter_content(chunk_size=1<<15):
                                if chunk: f.write(chunk)
                    downloaded += 1
                    time.sleep(download_pause)
                except Exception as e:
                    print(f"[warn] failed to download {url}: {e}", file=sys.stderr)

            # Image-level tags (classification)
            for itag in tags:
                ann_w.writerow([base, image_id, "image_tag", itag.get("tagName"), itag.get("tagId"), "", "", "", ""])

            # Region-level tags (object detection) – normalized L,T,W,H
            yolo_lines = []
            for reg in regions:
                left  = float(reg.get("left", 0.0))
                top   = float(reg.get("top", 0.0))
                wid   = float(reg.get("width", 0.0))
                hei   = float(reg.get("height", 0.0))
                tid   = reg.get("tagId")
                tname = reg.get("tagName", tag_map.get(tid, ""))
                ann_w.writerow([base, image_id, "region", tname, tid, left, top, wid, hei])
                # YOLO line (class index cx cy w h)
                if tid in tag_index:
                    yolo_lines.append(to_yolo_line(tag_index[tid], left, top, wid, hei))

            # Write YOLO file if any regions exist
            if yolo_lines:
                with open(dir_yolo / (pathlib.Path(base).stem + ".txt"), "w") as f:
                    f.write("\n".join(yolo_lines))

    # 4) Save a raw dump too (optional but handy for debugging)
    print("Saving raw.json with a sample of images (first 200)…")
    raw_sample = []
    for i, img in enumerate(exporter.list_tagged_images()):
        if i >= 200: break
        raw_sample.append(img)
    with open(dir_meta / "raw_sample.json", "w") as f:
        json.dump(raw_sample, f, indent=2)

    print(f"Done. Output at: {out_root}")
    print(f"- Images: {dir_images}")
    print(f"- YOLO labels: {dir_yolo}")
    print(f"- CSVs + tags: {dir_meta}")

if __name__ == "__main__":
    main()
