
# 1) Mine patches from images + masks (or + points CSV)
```
python train_stageA.py mine_patches \
  --images ./images \
  --masks ./masks \                 # OR: --points_csv ./points.csv
  --out_patches ./patches128 \
  --size 128
```

# 2) Train the classifier on the mined patches
```
python train_stageA.py train \
  --patches ./patches128 \
  --out ./stageA_resnet18.pt \
  --epochs 20 --batch 64 --lr 3e-4 --freeze_backbone_epochs 2
```

# 3) Export logits + deep embeddings for all patches (for the per-image second pass)
```
python train_stageA.py export_embeddings \
  --patches ./patches128 \
  --weights ./stageA_resnet18.pt \
  --out_csv ./patch_logits_embeddings.csv \
  --out_npy ./patch_embeddings.npy
```



### LOG

```
Export-CustomVision.ps1 -Out .\cv_export
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python cv_jsonl_to_patches.py --cv cv_export --out patches128 --size 128 --negs-per-image 80

# train (warm head for 2 epochs, then fine-tune)
python train_stageA.py train --patches ./patches128 --out ./stageA_resnet18.pt --epochs 15 --batch 64 --lr 3e-4 --freeze_backbone_epochs 2

# optional: export logits + embeddings for per-image self-cal
python train_stageA.py export_embeddings --patches ./patches128 --weights ./stageA_resnet18.pt --out_csv ./patch_logits_embeddings.csv --out_npy ./patch_embeddings.npy

python count_blobs_inference.py --images cv_export/images --weights stageA_resnet18.pt --out_csv counts.csv

python compare_counts.py --pred counts.csv --gt counts_a.csv --out compare_counts.csv --tag a
```