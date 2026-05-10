import os
import json
import time
from datetime import datetime
from collections import deque, Counter

import torch
from tqdm import tqdm
import torchvision.transforms as T
from torch.utils.data import DataLoader, random_split
from torch.utils.data import Subset
import numpy as np
import conf
import paths
from datahelper import DataHelper
from social_cad_dataset import SocialCADDataset
from individual_activity_recognition.individual_activity_recognition_model import IndividualActivityRecognitionModel


# ============================================================
#             1. RUN MANAGEMENT + LOG DIRECTORY
# ============================================================

RUN_ID = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
SAVE_ROOT = os.path.join(paths.RUNS_DIR, RUN_ID)
os.makedirs(SAVE_ROOT, exist_ok=True)

WEIGHTS_DIR = os.path.join(SAVE_ROOT, "weights")
LOGS_DIR = os.path.join(SAVE_ROOT, "logs")
os.makedirs(WEIGHTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

SAVE_MODEL_EVERY = conf.SAVE_MODEL_EVERY
SAVE_MODEL_EPOCH = conf.SAVE_MODEL_EPOCH
ENABLE_CHECKPOINTS = conf.ENABLE_CHECKPOINTS

# ===== RESUME SUPPORT =====
RESUME_FROM = getattr(conf, "RESUME_FROM", None)
# ==========================


# ============================================================
#               2. PRINT BASIC RUN INFO
# ============================================================
print("\n=== STARTING PERSON ACTIVITY RECOGNITION TRAINING ===")
print(f"Run ID: {RUN_ID}")
print(f"Saving to: {SAVE_ROOT}")
print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
print("--------------------------------------------------------------\n")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
#                  3. LOAD DATASET
# ============================================================
datahelper = DataHelper(paths.SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=True)

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.45]*3, std=[0.225]*3)
])

dataset = SocialCADDataset(datahelper, mode="fixed", num_frames=16, transform=transform)
print(f"Dataset loaded: {len(dataset)} clips.")
print(f"Sample keys: {dataset[0].keys()}")



print("Dataset summary saved.\n")


def collate_fn(batch):
    batched_frames = torch.stack([b["frames"] for b in batch])
    ann = [b["annotations"] for b in batch]

    return {
        "sequence_id": [b["sequence_id"] for b in batch],
        "frames": batched_frames,
        "annotations": ann,
        "batch_boxes_list": [a["boxes"] for a in ann],
        "batch_actions_list": [a["actions"] for a in ann]
    }


annotations_df = datahelper.annotations

# get all unique sequences
unique_sequences = annotations_df["sequence"].unique()

# reproducible shuffle
rng = np.random.default_rng(42)
rng.shuffle(unique_sequences)

split_idx = int(0.8 * len(unique_sequences))

train_sequences = set(unique_sequences[:split_idx])
test_sequences = set(unique_sequences[split_idx:])

# map dataset indices to sequences
train_indices = []
test_indices = []

for idx in range(len(dataset)):
    seq = annotations_df.iloc[idx]["sequence"]

    if seq in train_sequences:
        train_indices.append(idx)
    else:
        test_indices.append(idx)

train_ds = Subset(dataset, train_indices)
test_ds = Subset(dataset, test_indices)

print(f"Train sequences: {len(train_sequences)}")
print(f"Test sequences: {len(test_sequences)}")
print(f"Train clips: {len(train_indices)}")
print(f"Test clips: {len(test_indices)}")

summary = {
    "num_samples": len(dataset),
    "num_classes": conf.NUM_INDIVIDUAL_ACTIVITY_CLASSES,

    # sequence-aware split info
    "num_train_sequences": len(train_sequences),
    "num_test_sequences": len(test_sequences),
    "num_train_clips": len(train_indices),
    "num_test_clips": len(test_indices),

    "sequences_dir": paths.SEQUENCES_DIR,
    "annotations_dir": paths.SOCIAL_CAD_ANNOTATIONS_DIR,
    "transform": "Resize(224x224) + Normalize"
}

with open(os.path.join(LOGS_DIR, "dataset_summary.json"), "w") as f:
    json.dump(summary, f, indent=4)

print("Dataset summary saved.\n")

train_loader = DataLoader(train_ds, batch_size=conf.BATCH_SIZE, shuffle=True,
                          num_workers=conf.NUM_WORKERS, pin_memory=conf.PIN_MEMORY,
                          collate_fn=collate_fn)

test_loader = DataLoader(test_ds, batch_size=conf.BATCH_SIZE, shuffle=False,
                         num_workers=conf.NUM_WORKERS, pin_memory=conf.PIN_MEMORY,
                         collate_fn=collate_fn)

print("--------------------------------------------------------------\n")


# ============================================================
#                     4. MODEL + OPTIMIZER
# ============================================================
model = IndividualActivityRecognitionModel(conf.NUM_INDIVIDUAL_ACTIVITY_CLASSES).to(device)

for p in model.i3d_feature_extractor.parameters():
    p.requires_grad = False

optimizer = torch.optim.Adam(model.parameters(), lr=conf.LEARNING_RATE, weight_decay=conf.WEIGHT_DECAY)
criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)


# ============================================================
#                  RESUME CHECKPOINT LOADING
# ============================================================
batch_counter = 0
best_acc = 0.0
epoch_start = 0

# ===== RESUME SUPPORT =====
if RESUME_FROM is not None and os.path.isfile(RESUME_FROM):
    print(f"\n[Resume] Loading checkpoint from {RESUME_FROM}")
    checkpoint = torch.load(RESUME_FROM, map_location=device)

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    epoch_start = checkpoint.get("epoch", 0) + 1
    batch_counter = checkpoint.get("batch_counter", 0)
    best_acc = checkpoint.get("best_acc", 0.0)

    print(f"[Resume] Resuming from epoch {epoch_start} | batch {batch_counter} | best_acc {best_acc:.4f}\n")
# ==========================


# ============================================================
#                         5. TRAINING
# ============================================================
TRAIN_LOG = []

print("=== Training Started ===\n")

for epoch in range(epoch_start, conf.NUM_EPOCHS):

    model.train()
    train_correct = 0
    train_total = 0
    train_loss_sum = 0

    for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}")):

        batch_counter += 1

        frames = batch["frames"].to(device)
        boxes = [b.to(device) for b in batch["batch_boxes_list"]]
        actions = [a.to(device) for a in batch["batch_actions_list"]]
        labels = torch.cat(actions, 0) - 1

        logits = model(frames, boxes)
        loss = criterion(logits, labels)

        preds = logits.argmax(dim=1)
        train_correct += (preds == labels).sum().item()
        train_total += labels.size(0)
        train_loss_sum += loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # ===== CHECKPOINT EVERY N BATCHES =====
        if ENABLE_CHECKPOINTS and batch_counter % SAVE_MODEL_EVERY == 0:
            ckpt_path = os.path.join(WEIGHTS_DIR, f"batch_{batch_counter}.pth")

            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "batch_counter": batch_counter,
                "best_acc": best_acc
            }

            torch.save(checkpoint, ckpt_path)
            print(f"[Checkpoint] Saved training state at {ckpt_path}")

    train_acc = train_correct / train_total
    train_loss = train_loss_sum / len(train_loader)

    # ------------------------------------------
    # TEST PHASE
    # ------------------------------------------
    model.eval()
    test_correct = 0
    test_total = 0
    test_loss_sum = 0

    with torch.no_grad():
        for batch in test_loader:
            frames = batch["frames"].to(device)
            boxes = [b.to(device) for b in batch["batch_boxes_list"]]
            actions = [a.to(device) for a in batch["batch_actions_list"]]
            labels = torch.cat(actions, 0) - 1

            logits = model(frames, boxes)
            test_loss_sum += criterion(logits, labels).item()

            preds = logits.argmax(dim=1)
            test_correct += (preds == labels).sum().item()
            test_total += labels.size(0)

    test_acc = test_correct / test_total
    test_loss = test_loss_sum / len(test_loader)

    print(f"\nEpoch {epoch+1}/{conf.NUM_EPOCHS}")
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
    print(f"Test  Loss: {test_loss:.4f} | Test  Acc: {test_acc:.4f}")
    print("--------------------------------------------------------------\n")

    TRAIN_LOG.append({
        "epoch": epoch+1,
        "train_loss": train_loss,
        "train_acc": train_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "time": time.time()
    })

    # ===== SAVE EPOCH CHECKPOINT =====
    if ENABLE_CHECKPOINTS and SAVE_MODEL_EPOCH:
        ckpt_path = os.path.join(WEIGHTS_DIR, f"epoch_{epoch+1}.pth")

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "batch_counter": batch_counter,
            "best_acc": best_acc
        }

        torch.save(checkpoint, ckpt_path)
        print(f"[Checkpoint] Saved epoch training state at {ckpt_path}")

    # Save best model (weights only)
    if test_acc > best_acc:
        best_acc = test_acc
        torch.save(model.state_dict(), os.path.join(WEIGHTS_DIR, "best_model.pth"))
        print("New best model saved!\n")


# ============================================================
#                SAVE TRAINING CURVE + LOG
# ============================================================
with open(os.path.join(LOGS_DIR, "training_log.json"), "w") as f:
    json.dump(TRAIN_LOG, f, indent=4)

print("Training complete. Logs and weights saved.")
print(f"Run folder: {SAVE_ROOT}")
print("==============================================================")
