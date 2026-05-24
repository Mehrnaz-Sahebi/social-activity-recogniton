import os
import json
from datetime import datetime
from collections import Counter

import torch
from tqdm import tqdm
import torchvision.transforms as T
from torch.utils.data import DataLoader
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
SAVE_ROOT = os.path.join(paths.RUNS_DIR, conf.TRAIN_MODE, RUN_ID)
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
# ============================================================
#  Fix 1: Rebuild dirs after resume reassigns SAVE_ROOT
# ============================================================
if RESUME_FROM is not None and os.path.isfile(RESUME_FROM):
    SAVE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(RESUME_FROM)))
    RUN_ID = os.path.basename(SAVE_ROOT)

os.makedirs(SAVE_ROOT, exist_ok=True)
WEIGHTS_DIR = os.path.join(SAVE_ROOT, "weights")
LOGS_DIR = os.path.join(SAVE_ROOT, "logs")
PREDICTIONS_DIR = os.path.join(LOGS_DIR, "predictions")
os.makedirs(WEIGHTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(PREDICTIONS_DIR, exist_ok=True)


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


def collate_fn(batch):
    batched_frames = torch.stack([b["frames"] for b in batch])
    ann = [b["annotations"] for b in batch]

    return {
        "sequence_id": [b["sequence_id"] for b in batch],
        "frames": batched_frames,
        "annotations": ann,
        "batch_boxes_list": [a["boxes"] for a in ann],
        "batch_actions_list": [a["person_actions"] for a in ann],
        "batch_group_activities_list": [a["group_activity"] for a in ann],
    }


annotations_df = datahelper.annotations

# get all unique sequences
unique_sequences = annotations_df["sequence"].unique()

# reproducible shuffle
rng = np.random.default_rng(42)
rng.shuffle(unique_sequences)

split_idx = int(0.75 * len(unique_sequences))

train_sequences = set(unique_sequences[:split_idx])
test_sequences = set(unique_sequences[split_idx:])
with open(os.path.join(LOGS_DIR, "train_sequences.json"), "w") as f:
    json.dump(sorted(int(s) for s in train_sequences), f, indent=4)
with open(os.path.join(LOGS_DIR, "test_sequences.json"), "w") as f:
    json.dump(sorted(int(s) for s in test_sequences), f, indent=4)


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

def get_label_distribution(indices, dataset, annotations_df, label_col):
    counts = Counter()
    for idx in indices:
        label = annotations_df.iloc[idx][label_col]
        counts[str(label)] += 1
    return dict(counts)

label_dist = {
    "train_person_labels": get_label_distribution(train_indices, dataset, annotations_df, "action"),
    "test_person_labels":  get_label_distribution(test_indices,  dataset, annotations_df, "action"),
}

# add group labels if available
if "collective_activity" in annotations_df.columns:
    label_dist["train_group_labels"] = get_label_distribution(train_indices, dataset, annotations_df, "collective_activity")
    label_dist["test_group_labels"]  = get_label_distribution(test_indices,  dataset, annotations_df, "collective_activity")

with open(os.path.join(LOGS_DIR, "label_distribution.json"), "w") as f:
    json.dump(label_dist, f, indent=4)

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
if conf.TRAIN_MODE == "with_context":
    model = IndividualActivityRecognitionModel(use_context=True, predict_group=False).to(device)
elif conf.TRAIN_MODE == "without_context":
    model = IndividualActivityRecognitionModel(use_context=False, predict_group=False).to(device)
elif conf.TRAIN_MODE == "end_to_end":
    model = IndividualActivityRecognitionModel(use_context=False, predict_group=True).to(device)
else:
    raise ValueError(f"Invalid train_mode: {conf.TRAIN_MODE}")

for p in model.i3d_feature_extractor.parameters():
    p.requires_grad = False
with open(os.path.join(LOGS_DIR, "model_summary.txt"), "w") as f:
    f.write(str(model))

trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.Adam(trainable_params, lr=conf.LEARNING_RATE, weight_decay=conf.WEIGHT_DECAY)
person_criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
group_criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
experiment_config = {
    "run_id": RUN_ID,
    "train_mode": conf.TRAIN_MODE,
    "num_epochs": conf.NUM_EPOCHS,
    "batch_size": conf.BATCH_SIZE,
    "learning_rate": conf.LEARNING_RATE,
    "weight_decay": conf.WEIGHT_DECAY,
    "optimizer": "Adam",
    "label_smoothing": 0.05,
    "num_workers": conf.NUM_WORKERS,
    "pin_memory": conf.PIN_MEMORY,
    "save_model_every": conf.SAVE_MODEL_EVERY,
    "enable_checkpoints": conf.ENABLE_CHECKPOINTS,
    "dataset_mode": "fixed",
    "num_frames": 16,
    "resume_from": RESUME_FROM,
    "timestamp": datetime.now().isoformat()
}

with open(os.path.join(LOGS_DIR, "experiment_config.json"), "w") as f:
    json.dump(experiment_config, f, indent=4)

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
EPOCH_LOG_PATH = os.path.join(LOGS_DIR, "epoch_metrics.json")

# Load existing logs if resuming
if os.path.isfile(EPOCH_LOG_PATH):
    with open(EPOCH_LOG_PATH, "r") as f:
        TRAIN_LOG = json.load(f)
else:
    TRAIN_LOG = []

print("=== Training Started ===\n")

for epoch in range(epoch_start, conf.NUM_EPOCHS):

    model.train()

    train_person_correct = 0
    train_person_total = 0
    train_person_loss_sum = 0

    train_group_correct = 0
    train_group_total = 0
    train_group_loss_sum = 0

    for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}")):

        batch_counter += 1

        frames = batch["frames"].to(device)
        boxes = [b.to(device) for b in batch["batch_boxes_list"]]
        person_actions = [a.to(device) for a in batch["batch_actions_list"]]
        group_actions = [a.to(device) for a in batch["batch_group_activities_list"]]

        person_labels = torch.cat(person_actions, 0) - 1
        group_labels = torch.stack([g[0] for g in group_actions]).to(device) - 1

        person_logits, group_logits = model(frames, boxes)
        person_loss = person_criterion(person_logits, person_labels)

        if conf.TRAIN_MODE == "end_to_end":
            group_loss = group_criterion(group_logits, group_labels)
            loss = conf.PERSON_LOSS_FACTOR * person_loss +  group_loss
        else:
            loss = person_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # ------------------------
        # PERSON METRICS
        # ------------------------
        person_preds = person_logits.argmax(dim=1)

        train_person_correct += (person_preds == person_labels).sum().item()
        train_person_total += person_labels.size(0)
        train_person_loss_sum += person_loss.item()

        # ------------------------
        # GROUP METRICS
        # ------------------------
        if conf.TRAIN_MODE == "end_to_end":
            group_preds = group_logits.argmax(dim=1)

            train_group_correct += (group_preds == group_labels).sum().item()
            train_group_total += group_labels.size(0)
            train_group_loss_sum += group_loss.item()

        # ===== CHECKPOINT EVERY N BATCHES =====
        if ENABLE_CHECKPOINTS and batch_counter % SAVE_MODEL_EVERY == 0:
            ckpt_path = os.path.join(WEIGHTS_DIR, f"batch_{batch_counter}.pth")

            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "batch_counter": batch_counter,
                "best_acc": best_acc,
                "train_mode": conf.TRAIN_MODE,  # add this
                "experiment_config": experiment_config,  # add this
            }

            torch.save(checkpoint, ckpt_path)
            print(f"[Checkpoint] Saved training state at {ckpt_path}")

    # =========================
    # TRAIN METRICS
    # =========================

    train_person_acc = train_person_correct / train_person_total
    train_person_loss = train_person_loss_sum / len(train_loader)

    if conf.TRAIN_MODE == "end_to_end":
        train_group_acc = train_group_correct / train_group_total
        train_group_loss = train_group_loss_sum / len(train_loader)

    # ------------------------------------------
    # TEST PHASE
    # ------------------------------------------

    model.eval()

    test_person_correct = 0
    test_person_total = 0
    test_person_loss_sum = 0

    test_group_correct = 0
    test_group_total = 0
    test_group_loss_sum = 0

    all_person_preds = []
    all_person_labels = []
    all_group_preds = []
    all_group_labels = []

    # ============================================================
    #  Fix 2: Complete test loop with missing accumulations
    # ============================================================
    with torch.no_grad():
        for batch in test_loader:
            frames = batch["frames"].to(device)
            boxes = [b.to(device) for b in batch["batch_boxes_list"]]

            person_actions = [a.to(device) for a in batch["batch_actions_list"]]
            group_actions = [a.to(device) for a in batch["batch_group_activities_list"]]

            person_labels = torch.cat(person_actions, 0) - 1
            group_labels = torch.stack([g[0] for g in group_actions]).to(device) - 1

            person_logits, group_logits = model(frames, boxes)

            person_loss = person_criterion(person_logits, person_labels)
            test_person_loss_sum += person_loss.item()

            person_preds = person_logits.argmax(dim=1)
            test_person_correct += (person_preds == person_labels).sum().item()  # ← added
            test_person_total += person_labels.size(0)  # ← added

            all_person_preds.append(person_preds.cpu().numpy())
            all_person_labels.append(person_labels.cpu().numpy())

            if conf.TRAIN_MODE == "end_to_end":
                group_loss = group_criterion(group_logits, group_labels)  # ← added
                test_group_loss_sum += group_loss.item()  # ← added

                group_preds = group_logits.argmax(dim=1)
                test_group_correct += (group_preds == group_labels).sum().item()  # ← added
                test_group_total += group_labels.size(0)  # ← added

                all_group_preds.append(group_preds.cpu().numpy())
                all_group_labels.append(group_labels.cpu().numpy())

    npz_path = os.path.join(PREDICTIONS_DIR, f"epoch_{epoch + 1:03d}.npz")

    save_dict = {
        "person_preds": np.concatenate(all_person_preds),
        "person_labels": np.concatenate(all_person_labels),
    }

    if conf.TRAIN_MODE == "end_to_end":
        save_dict["group_preds"] = np.concatenate(all_group_preds)
        save_dict["group_labels"] = np.concatenate(all_group_labels)

    np.savez(npz_path, **save_dict)

    test_person_acc = test_person_correct / test_person_total
    test_person_loss = test_person_loss_sum / len(test_loader)

    if conf.TRAIN_MODE == "end_to_end":
        test_group_acc = test_group_correct / test_group_total
        test_group_loss = test_group_loss_sum / len(test_loader)

    # =========================
    # PRINT RESULTS
    # =========================
    epoch_log = {
        "epoch": epoch + 1,
        "train_person_loss": train_person_loss,
        "train_person_acc": train_person_acc,
        "test_person_loss": test_person_loss,
        "test_person_acc": test_person_acc,
    }

    if conf.TRAIN_MODE == "end_to_end":
        epoch_log.update({
            "train_group_loss": train_group_loss,
            "train_group_acc": train_group_acc,
            "test_group_loss": test_group_loss,
            "test_group_acc": test_group_acc,
        })

    TRAIN_LOG.append(epoch_log)

    with open(EPOCH_LOG_PATH, "w") as f:
        json.dump(TRAIN_LOG, f, indent=4)
    # --- end of epoch, after test metrics are computed ---

    # always save best model
    if test_person_acc > best_acc:
        best_acc = test_person_acc
        torch.save({
            "train_mode": conf.TRAIN_MODE,
            "experiment_config": experiment_config,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "batch_counter": batch_counter,
            "best_acc": best_acc,
        }, os.path.join(WEIGHTS_DIR, "best_model.pth"))
        print(f"Best model saved (acc={best_acc:.4f})")

    # save end-of-epoch checkpoint if configured
    if SAVE_MODEL_EPOCH:
        torch.save({
            "train_mode": conf.TRAIN_MODE,
            "experiment_config": experiment_config,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "batch_counter": batch_counter,
            "best_acc": best_acc,
        }, os.path.join(WEIGHTS_DIR, f"epoch_{epoch+1:03d}.pth"))
        print(f"Epoch checkpoint saved: epoch_{epoch+1:03d}.pth")

    print(f"\nEpoch {epoch+1}/{conf.NUM_EPOCHS}")

    print(f"Person Train Loss: {train_person_loss:.4f} | Person Train Acc: {train_person_acc:.4f}")
    print(f"Person Test  Loss: {test_person_loss:.4f} | Person Test  Acc: {test_person_acc:.4f}")

    if conf.TRAIN_MODE == "end_to_end":
        print(f"Group  Train Loss: {train_group_loss:.4f} | Group  Train Acc: {train_group_acc:.4f}")
        print(f"Group  Test  Loss: {test_group_loss:.4f} | Group  Test  Acc: {test_group_acc:.4f}")

    print("--------------------------------------------------------------\n")
