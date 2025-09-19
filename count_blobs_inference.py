#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np, cv2, torch, torch.nn.functional as F
from torchvision import transforms
from skimage.feature import blob_log
from skimage.measure import label, regionprops

# --- tiny ResNet18 head (must match training script) ---
import torchvision.models as tvm
import torch.nn as nn

class HeadlessResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        m = tvm.resnet18(weights=None)
        m.fc = nn.Identity()
        self.backbone = m
        self.head = nn.Linear(512, 1)
    def forward(self, x, return_embedding=False):
        feat = self.backbone(x)
        logit = self.head(feat)
        return (logit, feat) if return_embedding else logit

# --- utils ---
def nms(boxes, scores, iou_thr=0.5):
    if len(boxes)==0: return []
    boxes = np.array(boxes); scores=np.array(scores)
    idxs = scores.argsort()[::-1]; keep=[]
    def iou(a,b):
        ax,ay,aw,ah=a; bx,by,bw,bh=b
        ax2,ay2=ax+aw,ay+ah; bx2,by2=bx+bw,by+bh
        iw=max(0,min(ax2,bx2)-max(ax,bx)); ih=max(0,min(ay2,by2)-max(ay,by))
        inter=iw*ih; union=aw*ah + bw*bh - inter
        return inter/union if union>0 else 0
    while len(idxs)>0:
        i=idxs[0]; keep.append(i)
        if len(idxs)==1: break
        ious = np.array([iou(boxes[i], boxes[j]) for j in idxs[1:]])
        idxs = idxs[1:][ious<iou_thr]
    return [int(i) for i in keep]

def propose_candidates(gray):
    H,W = gray.shape
    cand=[]
    # LoG blobs
    blobs = blob_log(gray.astype(np.float32)/255.0, min_sigma=1.0, max_sigma=6.0, num_sigma=8, threshold=0.02)
    for (y,x,s) in blobs:
        r=int(s*3); x0=max(0,int(x-r)); y0=max(0,int(y-r))
        x1=min(W,int(x+r)); y1=min(H,int(y+r))
        cand.append((x0,y0,x1-x0,y1-y0))
    # Threshold + CC
    blur = cv2.GaussianBlur(gray, (0,0), 1.2)
    thr = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    cc = label(thr>0)
    for r in regionprops(cc):
        if 5<=r.area<=5000:
            minr,minc,maxr,maxc=r.bbox
            cand.append((int(minc),int(minr),int(maxc-minc),int(maxr-minr)))
    # keep a manageable number
    if len(cand)>1500:
        idx = np.random.choice(len(cand), 1500, replace=False)
        cand = [cand[i] for i in idx]
    return cand

def crop_patch(img, box, size=128, pad_frac=0.2):
    x,y,w,h = box
    pad=int(pad_frac*max(w,h))
    x0=max(0,x-pad); y0=max(0,y-pad)
    x1=min(img.shape[1],x+w+pad); y1=min(img.shape[0],y+h+pad)
    crop=img[y0:y1, x0:x1]
    return cv2.resize(crop, (size,size))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--images", default="cv_export/images")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out_csv", default="counts.csv")
    ap.add_argument("--t_high", type=float, default=0.90, help="seed prob threshold")
    ap.add_argument("--t_final", type=float, default=0.60, help="accept prob after calibration")
    ap.add_argument("--img_size", type=int, default=128)
    args=ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location="cpu")
    model = HeadlessResNet18().to(device)
    model.load_state_dict(ckpt["model"]); model.eval()

    tform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(args.img_size+16),
        transforms.CenterCrop(args.img_size),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    imgs = sorted([p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png",".bmp",".tif",".tiff")])
    rows = ["image,count"]
    for p in imgs:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None: continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        cand = propose_candidates(gray)
        if not cand:
            rows.append(f"{p.name},0"); continue

        # stage-A pass: logits + embeddings
        patches = [crop_patch(img, b, args.img_size) for b in cand]
        xs = torch.stack([tform(cv2.cvtColor(pp, cv2.COLOR_BGR2RGB)) for pp in patches]).to(device)
        logits=[]; embs=[]
        with torch.no_grad():
            for i in range(0, len(xs), 128):
                lo, em = model(xs[i:i+128], return_embedding=True)
                logits.append(lo.squeeze(1).cpu()); embs.append(em.cpu())
        logits = torch.cat(logits); embs = torch.cat(embs)
        probs = torch.sigmoid(logits)

        # seeds (high-prob)
        seed_idx = (probs >= args.t_high).nonzero(as_tuple=True)[0]
        if len(seed_idx)==0:
            # fallback: top-3 as seeds
            seed_idx = torch.topk(probs, k=min(3,len(probs))).indices
        mu = embs[seed_idx].mean(0, keepdims=True)  # [1,512]
        sim = F.cosine_similarity(embs, mu, dim=1)  # [-1,1] ~ similarity

        # combine: simple α*prob + β*sim
        alpha, beta = 0.6, 0.5
        final_score = alpha*probs + beta*((sim+1)/2)  # map sim to [0,1]
        accept = (final_score >= args.t_final).numpy().astype(bool)

        # NMS on accepted
        boxes = [cand[i] for i,a in enumerate(accept) if a]
        scores = [float(final_score[i]) for i,a in enumerate(accept) if a]
        keep_idx = nms(boxes, scores, iou_thr=0.5)
        count = len(keep_idx)

        rows.append(f"{p.name},{count}")

    Path(args.out_csv).write_text("\n".join(rows))
    print(f"[count_blobs_inference] wrote {args.out_csv}")

if __name__=="__main__":
    main()
