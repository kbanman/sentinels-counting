# Pseudocode: inference pipeline
import cv2, numpy as np, torch
from skimage.feature import blob_log
from skimage.measure import label, regionprops
from torchvision import transforms

def detect_candidates(img_gray):
    # LoG blobs
    blobs = blob_log(img_gray, min_sigma=1.0, max_sigma=6.0, num_sigma=8, threshold=0.02)
    # threshold + CC
    thr = cv2.threshold(cv2.GaussianBlur(img_gray, (0,0), 1.2), 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    cc = label(thr > 0)
    regions = [r for r in regionprops(cc) if 5 <= r.area <= 5000]
    # unify into candidate boxes
    cands = []
    for y,x,s in blobs:
        r = int(s*3)
        cands.append((int(x-r), int(y-r), int(2*r), int(2*r)))
    for r in regions:
        minr, minc, maxr, maxc = r.bbox
        cands.append((minc, minr, maxc-minc, maxr-minr))
    cands = nms_boxes(cands, iou_thresh=0.5)
    return cands

def extract_patch(img, box, size=128):
    x,y,w,h = box
    pad = int(0.2*max(w,h))
    x0,y0 = max(0,x-pad), max(0,y-pad)
    x1,y1 = min(img.shape[1], x+w+pad), min(img.shape[0], y+h+pad)
    crop = img[y0:y1, x0:x1]
    return cv2.resize(crop, (size,size))

def per_image_adapt(seeds_emb, cand_emb, stageA_logits, desc_dist):
    mu = seeds_emb.mean(0, keepdims=True)  # [1,D]
    sim = torch.nn.functional.cosine_similarity(cand_emb, mu, dim=1)  # [N]
    # simple combiner; tune α,β,γ offline
    α, β, γ = 0.7, 0.6, 0.2
    return α*stageA_logits + β*sim - γ*desc_dist

# (Train a small CNN separately; here we assume we can get logits & embeddings.)
