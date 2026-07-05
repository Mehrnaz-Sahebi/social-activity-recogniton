import os
import time
import torch
from torch.utils.data import DataLoader
import torchvision
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn_v2,
    FasterRCNN_ResNet50_FPN_V2_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

import conf
import paths
from volleyball_datahepler import VolleyballDataHelper
from frcnn_dataset import VolleyballFRCNNDataset, collate_fn

NUM_CLASSES = 2          # background + person
NUM_EPOCHS = 10
BATCH_SIZE = 4
LR = 5e-4
WEIGHT_DECAY = 1e-4
CHECKPOINT_PATH = os.path.join(paths.DETECTION_RESULTS_DIR, "frcnn_finetuned.pth")


def build_model():
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model = fasterrcnn_resnet50_fpn_v2(weights=weights)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    return model


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    datahelper = VolleyballDataHelper(
        sequences_dir=paths.VOLLEYBALL_SEQUENCES_DIR,
        annotations_dir=paths.VOLLEYBALL_ANNOTATIONS_DIR,
        reload=False,   # reuse cached CSV; set True if re-parsing needed
    )

    train_ds = VolleyballFRCNNDataset(datahelper, conf.VOLLEYBALL_TRAIN_SEQUENCES)
    val_ds   = VolleyballFRCNNDataset(datahelper, conf.VOLLEYBALL_VALIDATION_SEQUENCES)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=conf.NUM_WORKERS, collate_fn=collate_fn,
        pin_memory=conf.PIN_MEMORY,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=conf.NUM_WORKERS, collate_fn=collate_fn,
        pin_memory=conf.PIN_MEMORY,
    )

    model = build_model().to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_val_loss = float("inf")

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for imgs, targets in train_loader:
            imgs = [img.to(device) for img in imgs]
            targets = [
                {"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)}
                for t in targets
            ]

            loss_dict = model(imgs, targets)
            loss = sum(loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()
        train_loss = epoch_loss / len(train_loader)

        # validation loss (still in "train" mode to get loss_dict, no grad)
        model.train()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs = [img.to(device) for img in imgs]
                targets = [
                    {"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)}
                    for t in targets
                ]
                loss_dict = model(imgs, targets)
                val_loss += sum(loss_dict.values()).item()
        val_loss /= len(val_loader)

        dt = time.time() - t0
        print(f"[Epoch {epoch:02d}/{NUM_EPOCHS}] "
              f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  ({dt:.1f}s)")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print(f"  ↳ saved best checkpoint → {CHECKPOINT_PATH}")

    print("Training complete.")


if __name__ == "__main__":
    main()
