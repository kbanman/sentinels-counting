#!/usr/bin/env python3
import argparse, os, math, random, csv, json
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
from PIL import Image
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import torchvision
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

# ---------------------------
# Helpers
# ---------------------------

def set_seed(seed: int = 1337):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def ensure_dir(p: str|Path):
    Path(p).mkdir(parents=True, exist_ok=True)

def iou_rect(a, b):
    # a,b = (x,y,w,h)
    ax1, ay1, aw, ah = a; ax2, ay2 = ax1+aw, ay1+ah
    bx1, by1, bw, bh = b; bx2, by2 = bx1+bw, by1+bh
    ix1, iy1 = max(ax1,bx1), max(ay1,by1)
    ix2, iy2 = min(ax2,bx2), min(ay2,by2)
    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
    inter = iw*ih
    if inter <= 0: return 0.0
    union = aw*ah + bw*bh - inter
    return inter / max(union, 1e-6)

def nms_boxes(boxes: List[Tuple[int,int,int,int]], scores: List[float], iou_thresh=0.5):
    idxs = np.argsort(scores)[::-1]
    keep = []
    while len(idxs) > 0:
        i = idxs[0]
        keep.append(i)
        if len(idxs) == 1: break
        ious = np.array([iou_rect(boxes[i], boxes[j]) for j in idxs[1:]])
        idxs = idxs[1:][ious < iou_thresh]
    return [boxes[i] for i in keep], [scores[i] for i in keep]

def blob_candidates(gray: np.ndarray,
                    log_threshold=0.02,
                    min_sigma=1.0, max_sigma=6.0, num_sigma=8,
                    min_area=5, max_area=5000) -> List[Tuple[int,int,int,int]]:
    """Union of LoG blobs + connected components thresholding; returns boxes (x,y,w,h)."""
    from skimage.feature import blob_log
    from skimage.measure import label, regionprops

    # LoG blobs
    blobs = blob_log(gray.astype(np.float32)/255.0, min_sigma=min_sigma, max_sigma=max_sigma,
                     num_sigma=num_sigma, threshold=log_threshold)
    boxes = []
    for (y,x,sigma) in blobs:
        r = int(sigma * 3)
        x0, y0 = int(max(0, x-r)), int(max(0, y-r))
        x1, y1 = int(min(gray.shape[1], x+r)), int(min(gray.shape[0], y+r))
        boxes.append((x0, y0, x1-x0, y1-y0))

    # Threshold + CC
    blur = cv2.GaussianBlur(gray, (0,0), 1.2)
    thr = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    cc = label(thr > 0)
    for r in regionprops(cc):
        if min_area <= r.area <= max_area:
            minr, minc, maxr, maxc = r.bbox
            boxes.append((int(minc), int(minr), int(maxc-minc), int(maxr-minr)))

    # NMS with fake scores = box area (proxy for salience)
    scores = [w*h for (x,y,w,h) in boxes]
    if not scores:
        return []
    boxes, _ = nms_boxes(boxes, scores, iou_thresh=0.5)
    return boxes

def mask_from_points(points: List[Tuple[float,float,float]], h: int, w: int) -> np.ndarray:
    """Create a binary mask from circle annotations [(x,y,r), ...]."""
    m = np.zeros((h,w), np.uint8)
    for (x,y,r) in points:
        cv2.circle(m, (int(x),int(y)), int(r), 255, thickness=-1)
    return m

def pos_neg_from_gt(gray: np.ndarray,
                    gt_mask: Optional[np.ndarray],
                    gt_points: Optional[List[Tuple[float,float,float]]],
                    iou_thr=0.1) -> Tuple[List[Tuple[int,int,int,int]], List[Tuple[int,int,int,int]]]:
    boxes = blob_candidates(gray)
    if gt_mask is None and gt_points is None:
        # All negatives if no GT (shouldn't happen in training)
        return [], boxes

    if gt_mask is None:
        gt_mask = mask_from_points(gt_points, gray.shape[0], gray.shape[1])

    pos, neg = [], []
    # Rasterize IoU quickly via mask IoU over the candidate box bbox.
    for b in boxes:
        x,y,w,h = b
        x1,y1 = max(0,x), max(0,y); x2,y2 = min(gray.shape[1], x+w), min(gray.shape[0], y+h)
        if x2<=x1 or y2<=y1:
            neg.append(b); continue
        patch_gt = gt_mask[y1:y2, x1:x2]
        if patch_gt.size == 0:
            neg.append(b); continue
        # IoU over the candidate bbox vs. GT within bbox (binary union ~ area proportion)
        inter = (patch_gt > 0).sum()
        iou = inter / float((w*h))
        if iou >= iou_thr:
            pos.append(b)
        else:
            neg.append(b)
    return pos, neg

def crop_with_context(img: np.ndarray, box, out_size=128, pad_frac=0.2):
    x,y,w,h = box
    pad = int(pad_frac * max(w,h))
    x0,y0 = max(0,x-pad), max(0,y-pad)
    x1,y1 = min(img.shape[1], x+w+pad), min(img.shape[0], y+h+pad)
    crop = img[y0:y1, x0:x1]
    crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return crop

# ---------------------------
# Patch Mining
# ---------------------------

def mine_patches(images_dir: str, out_dir: str, size: int,
                 masks_dir: Optional[str] = None,
                 points_csv: Optional[str] = None,
                 max_negs_per_img: int = 200,
                 iou_thr: float = 0.1):
    ensure_dir(Path(out_dir) / "pos")
    ensure_dir(Path(out_dir) / "neg")

    # Load points CSV if provided
    points_map: Dict[str, List[Tuple[float,float,float]]] = {}
    if points_csv:
        with open(points_csv, "r", newline="") as f:
            rdr = csv.DictReader(f)
            for row in rdr:
                fn = row["image"]
                x = float(row["x"]); y = float(row["y"]); r = float(row.get("r", 6.0))
                points_map.setdefault(fn, []).append((x,y,r))

    img_paths = sorted([p for p in Path(images_dir).glob("*") if p.suffix.lower() in (".jpg",".jpeg",".png",".bmp",".tif",".tiff")])
    total_pos = total_neg = 0

    for p in img_paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None: continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        gt_mask = None
        gt_points = None
        if masks_dir:
            mpath = Path(masks_dir) / (p.stem + ".png")
            if mpath.exists():
                gt_mask = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
                if gt_mask is not None and gt_mask.shape[:2] != (h,w):
                    gt_mask = cv2.resize(gt_mask, (w,h), interpolation=cv2.INTER_NEAREST)
        if points_csv:
            gt_points = points_map.get(p.name, [])

        pos_boxes, neg_boxes = pos_neg_from_gt(gray, gt_mask, gt_points, iou_thr=iou_thr)

        # Save positives
        for i, b in enumerate(pos_boxes):
            crop = crop_with_context(img, b, out_size=size)
            outp = Path(out_dir) / "pos" / f"{p.stem}_p{i}.jpg"
            cv2.imwrite(str(outp), crop)
            total_pos += 1

        # Save negatives (cap to avoid explosion)
        random.shuffle(neg_boxes)
        for i, b in enumerate(neg_boxes[:max_negs_per_img]):
            crop = crop_with_context(img, b, out_size=size)
            outp = Path(out_dir) / "neg" / f"{p.stem}_n{i}.jpg"
            cv2.imwrite(str(outp), crop)
            total_neg += 1

    print(f"[mine_patches] Saved: pos={total_pos}, neg={total_neg} to {out_dir}")

# ---------------------------
# Dataset / Model
# ---------------------------

class PatchFolder(Dataset):
    def __init__(self, root: str, split: str = "train", val_frac=0.15, seed=1337, img_size=128):
        self.pos = sorted((Path(root) / "pos").glob("*.jpg"))
        self.neg = sorted((Path(root) / "neg").glob("*.jpg"))
        files = [(p, 1) for p in self.pos] + [(n, 0) for n in self.neg]
        rng = np.random.RandomState(seed)
        rng.shuffle(files)

        n = len(files); n_val = int(val_frac * n)
        if split == "train":
            self.items = files[n_val:]
        else:
            self.items = files[:n_val]

        self.t_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.RandomApply([transforms.ColorJitter(0.2,0.2,0.2,0.05)], p=0.8),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.RandomResizedCrop(img_size, scale=(0.8,1.0)),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ])
        self.t_val = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize(img_size + 16),
            transforms.CenterCrop(img_size),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ])

        self.split = split

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        x = self.t_train(img) if self.split=="train" else self.t_val(img)
        y = torch.tensor(label, dtype=torch.float32)
        return x, y, str(path)

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha; self.gamma = gamma; self.reduction = reduction
    def forward(self, logits, targets):
        # logits: (N,1), targets: (N,)
        bce = F.binary_cross_entropy_with_logits(logits.squeeze(-1), targets, reduction="none")
        p = torch.sigmoid(logits.squeeze(-1))
        pt = torch.where(targets==1, p, 1-p)
        w = self.alpha*(1-pt).pow(self.gamma)
        loss = w*bce
        return loss.mean() if self.reduction=="mean" else loss.sum()

class HeadlessResNet18(nn.Module):
    def __init__(self, pretrained=True, embed_dim=512):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Identity() # output 512
        self.embed_dim = embed_dim
        self.head = nn.Linear(512, 1)
    def forward(self, x, return_embedding=False):
        feat = self.backbone(x)            # (N,512)
        logits = self.head(feat)           # (N,1)
        if return_embedding:
            return logits, feat
        return logits

# ---------------------------
# Training / Eval
# ---------------------------

@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    tp=fp=tn=fn=0
    all_logits=[]; all_targets=[]
    for x,y,_ in loader:
        x=x.to(device); y=y.to(device)
        logits = model(x)
        probs = torch.sigmoid(logits.squeeze(1))
        preds = (probs >= threshold).float()
        tp += ((preds==1) & (y==1)).sum().item()
        fp += ((preds==1) & (y==0)).sum().item()
        tn += ((preds==0) & (y==0)).sum().item()
        fn += ((preds==0) & (y==1)).sum().item()
        all_logits.append(logits.detach().cpu()); all_targets.append(y.detach().cpu())
    all_logits = torch.cat(all_logits).squeeze(1).numpy()
    all_targets = torch.cat(all_targets).numpy()

    prec = tp / max(tp+fp, 1)
    rec  = tp / max(tp+fn, 1)
    f1   = 2*prec*rec / max(prec+rec, 1e-8)
    acc  = (tp+tn)/max(tp+tn+fp+fn, 1)
    return {"precision":prec, "recall":rec, "f1":f1, "acc":acc,
            "logits":all_logits, "targets":all_targets}

def train_stageA(patches_dir: str, out_path: str,
                 epochs=20, batch=64, lr=3e-4,
                 freeze_backbone_epochs=0, use_focal=True,
                 seed=1337, img_size=128):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_train = PatchFolder(patches_dir, split="train", img_size=img_size, seed=seed)
    ds_val   = PatchFolder(patches_dir, split="val",   img_size=img_size, seed=seed)

    # Imbalance handling with WeightedRandomSampler
    labels = [lbl for _,lbl in ds_train.items]
    pos_w = len(labels) / (2 * (sum(labels) or 1))
    neg_w = len(labels) / (2 * (len(labels)-sum(labels) or 1))
    sample_weights = [pos_w if l==1 else neg_w for l in labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(labels), replacement=True)

    use_pin_memory = device.type == "cuda"
    dl_train = DataLoader(ds_train, batch_size=batch, sampler=sampler, num_workers=4, pin_memory=use_pin_memory)
    dl_val   = DataLoader(ds_val,   batch_size=batch, shuffle=False, num_workers=4, pin_memory=use_pin_memory)

    model = HeadlessResNet18(pretrained=True).to(device)
    if freeze_backbone_epochs > 0:
        for p in model.backbone.parameters():
            p.requires_grad = False

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=max(1,len(dl_train)))
    criterion = FocalLoss(alpha=0.25, gamma=2.0) if use_focal else nn.BCEWithLogitsLoss()

    scaler = torch.amp.GradScaler(device_type=device.type, enabled=device.type=="cuda")
    best_f1, best_state = -1, None

    for ep in range(1, epochs+1):
        model.train()
        if ep == freeze_backbone_epochs+1:
            # unfreeze backbone
            for p in model.backbone.parameters():
                p.requires_grad = True

        running = 0.0
        for x,y,_ in dl_train:
            x=x.to(device); y=y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type=="cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            sched.step()
            running += loss.item() * x.size(0)

        tr_loss = running / max(len(ds_train),1)
        metrics = evaluate(model, dl_val, device, threshold=0.5)
        f1 = metrics["f1"]

        print(f"[epoch {ep:02d}] train_loss={tr_loss:.4f} val_f1={f1:.3f} "
              f"prec={metrics['precision']:.3f} rec={metrics['recall']:.3f} acc={metrics['acc']:.3f}")

        if f1 > best_f1:
            best_f1 = f1
            best_state = { "model": model.state_dict(),
                           "epoch": ep,
                           "val_f1": f1,
                           "val_precision": metrics["precision"],
                           "val_recall": metrics["recall"],
                           "img_size": img_size }

    if best_state is None:
        best_state = { "model": model.state_dict(), "epoch": epochs, "val_f1": 0.0, "img_size": img_size }

    torch.save(best_state, out_path)
    print(f"[train] Saved best model (f1={best_state['val_f1']:.3f}) to {out_path}")

# ---------------------------
# Embedding export
# ---------------------------

@torch.no_grad()
def export_embeddings(patches_dir: str, weights_path: str, out_csv: str, out_npy: str, batch=128, img_size=128):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = PatchFolder(patches_dir, split="val", val_frac=0.0, img_size=img_size)  # use all items
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=4, pin_memory=True)

    ckpt = torch.load(weights_path, map_location="cpu")
    model = HeadlessResNet18(pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    all_logits, all_embs, all_labels, all_paths = [], [], [], []

    for x,y,paths in dl:
        x=x.to(device)
        logits, emb = model(x, return_embedding=True)
        all_logits.append(logits.squeeze(1).cpu().numpy())
        all_embs.append(emb.cpu().numpy())
        all_labels.extend(y.numpy().tolist())
        all_paths.extend(paths)

    all_logits = np.concatenate(all_logits, axis=0)
    all_embs = np.concatenate(all_embs, axis=0)

    # Save CSV (paths, label, logit, prob)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path","label","logit","prob"])
        probs = 1/(1+np.exp(-all_logits))
        for p,l,lo,pr in zip(all_paths, all_labels, all_logits, probs):
            w.writerow([p, int(l), float(lo), float(pr)])

    np.save(out_npy, all_embs)
    print(f"[export] Wrote {len(all_paths)} rows to {out_csv} and embeddings shape {all_embs.shape} to {out_npy}")

# ---------------------------
# CLI
# ---------------------------

def main():
    parser = argparse.ArgumentParser(description="Stage-A blob classifier: mine patches, train, export embeddings")
    sub = parser.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("mine_patches")
    m.add_argument("--images", required=True, help="Folder with images")
    g = m.add_mutually_exclusive_group(required=True)
    g.add_argument("--masks", help="Folder with 1-channel binary masks (.png) matching image stems")
    g.add_argument("--points_csv", help="CSV with columns: image,x,y,r")
    m.add_argument("--out_patches", required=True, help="Output folder that will contain pos/ and neg/")
    m.add_argument("--size", type=int, default=128, help="Patch size")
    m.add_argument("--max_negs_per_img", type=int, default=200)
    m.add_argument("--iou_thr", type=float, default=0.1)

    t = sub.add_parser("train")
    t.add_argument("--patches", required=True, help="Folder with pos/ and neg/ subfolders")
    t.add_argument("--out", required=True, help="Output path for model .pt")
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--freeze_backbone_epochs", type=int, default=0)
    t.add_argument("--seed", type=int, default=1337)
    t.add_argument("--img_size", type=int, default=128)
    t.add_argument("--no_focal", action="store_true", help="Use BCE instead of Focal")

    e = sub.add_parser("export_embeddings")
    e.add_argument("--patches", required=True)
    e.add_argument("--weights", required=True)
    e.add_argument("--out_csv", required=True)
    e.add_argument("--out_npy", required=True)
    e.add_argument("--batch", type=int, default=128)
    e.add_argument("--img_size", type=int, default=128)

    args = parser.parse_args()
    if args.cmd == "mine_patches":
        mine_patches(args.images, args.out_patches, size=args.size,
                     masks_dir=args.masks, points_csv=args.points_csv,
                     max_negs_per_img=args.max_negs_per_img, iou_thr=args.iou_thr)
    elif args.cmd == "train":
        train_stageA(args.patches, args.out, epochs=args.epochs, batch=args.batch,
                     lr=args.lr, freeze_backbone_epochs=args.freeze_backbone_epochs,
                     use_focal=not args.no_focal, seed=args.seed, img_size=args.img_size)
    elif args.cmd == "export_embeddings":
        export_embeddings(args.patches, args.weights, args.out_csv, args.out_npy,
                          batch=args.batch, img_size=args.img_size)

if __name__ == "__main__":
    main()
