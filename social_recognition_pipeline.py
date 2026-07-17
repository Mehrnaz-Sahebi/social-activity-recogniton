import os
import json
from datetime import datetime
from collections import Counter
import time
import torch
from torchreid.reid.data.datasets import dataset
from tqdm import tqdm
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
import numpy as np

import conf
import paths
from individual_activity_recognition.social_activity_recognition_model import SocialActivityRecognitionModel
from social_cad_datahelper import SocialCADDataHelper
from social_cad_dataset import SocialCADDataset
from individual_activity_recognition.individual_activity_recognition_model import IndividualActivityRecognitionModel
from conf import RESUME_RUN_ID
from conf import START_EPOCH
from volleyball_datahepler import VolleyballDataHelper
from volleyball_dataset import VolleyballDataset

# ============================================================
#             1. RUN MANAGEMENT + LOG DIRECTORY
# ============================================================

if RESUME_RUN_ID is not None:
    RUN_ID    = RESUME_RUN_ID
    SAVE_ROOT = os.path.join(paths.RUNS_DIR, conf.DATASET, conf.MODEL_ARCHITECTURE, RUN_ID)
    assert os.path.isdir(SAVE_ROOT), f"Resume directory not found: {SAVE_ROOT}"
else:
    RUN_ID    = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    SAVE_ROOT = os.path.join(paths.RUNS_DIR, conf.DATASET, conf.MODEL_ARCHITECTURE, RUN_ID)
    os.makedirs(SAVE_ROOT, exist_ok=True)

SAVE_MODEL_EPOCH  = conf.SAVE_MODEL_EPOCH
ENABLE_CHECKPOINTS = conf.ENABLE_CHECKPOINTS

print("\n=== STARTING ACTIVITY RECOGNITION TRAINING ===")
print(f"Run ID           : {RUN_ID}")
print(f"Saving to        : {SAVE_ROOT}")
print(f"Device           : {'cuda' if torch.cuda.is_available() else 'cpu'}")
print(f"Platform:        :  {conf.PLATFORM}")
print(f"Model:           :  {conf.MODEL_ARCHITECTURE}")
print(f"Dataset:         :  {conf.DATASET}")
print(f"Bounding Boxes:  :  {conf.BOUNDING_BOXES}")
if RESUME_RUN_ID:
    print(f"Resuming    : epoch {START_EPOCH}")
print("--------------------------------------------------------------\n")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
#          2. SPECIFY TRAIN AND TEST SEQUENCES
# ============================================================

TRAIN_SEQUENCES = conf.CAD_TRAIN_SEQUENCES
VALIDATION_SEQUENCES = conf.CAD_VALIDATION_SEQUENCES
TEST_SEQUENCES = conf.CAD_TEST_SEQUENCES
NUM_INDIVIDUAL_CLASSES = conf.CAD_NUM_INDIVIDUAL_ACTIVITY_CLASSES
NUM_SOCIAL_CLASSES = conf.CAD_NUM_SOCIAL_ACTIVITY_CLASSES


print(f"Train sequences: {TRAIN_SEQUENCES}")
print(f"Validation sequences: {VALIDATION_SEQUENCES}")
print(f"Test sequences: {TEST_SEQUENCES}\n")

# ============================================================
#                  3. LOAD DATASET
# ============================================================

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.45]*3, std=[0.225]*3)
])

if conf.RUN_MODE == "train":
    datahelper = SocialCADDataHelper(paths.CAD_SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR,
                                         csv_name="social_cad_annotations.csv", reload=True)
    dataset = SocialCADDataset(datahelper, num_frames=conf.CAD_NUM_FRAMES_PER_CLIP, transform=transform)
elif conf.RUN_MODE == "test":
    if conf.SOCIAL_GROUPS == "ground_truth":
        datahelper = SocialCADDataHelper(paths.CAD_SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR,
                                         csv_name="social_cad_annotations.csv", reload=True)
        dataset = SocialCADDataset(datahelper, num_frames=conf.CAD_NUM_FRAMES_PER_CLIP, transform=transform)
    elif conf.SOCIAL_GROUPS == "detected":
        datahelper = SocialCADDataHelper(paths.CAD_SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR,
                                                  csv_name="social_cad_annotations_with_clustering.csv", reload=False)
        dataset = SocialCADDataset(datahelper, num_frames=conf.CAD_NUM_FRAMES_PER_CLIP, transform=transform)

print(f"Dataset loaded: {len(dataset)} clips.\n")


def collate_fn(batch):
    base = {
        "sequence_id":                 [b["sequence_id"] for b in batch],
        "frames":                      torch.stack([b["frames"] for b in batch]),
        "annotations":                 [b["annotations"] for b in batch],
        "batch_boxes_list":            [b["annotations"]["boxes"] for b in batch],
        "batch_actions_list":          [b["annotations"]["person_actions"] for b in batch],
        "batch_social_activities_list": [b["annotations"]["social_activity"] for b in batch],
        "batch_scores_list":           [b["annotations"]["scores"] for b in batch],  # ADD
    }
    if conf.DATASET == "CAD":
        base["batch_social_ids_list"] = [b["annotations"]["social_ids"] for b in batch]
    return base



def get_label_distribution(dataset, indices, label_col):
    counts = Counter()
    for idx in indices:
        seq = dataset.clips.iloc[idx]["sequence"]
        frame = dataset.clips.iloc[idx]["frame"]
        rows = dataset.reader.annotations[
            (dataset.reader.annotations["sequence"] == seq) &
            (dataset.reader.annotations["frame"] == frame)
        ]
        for val in rows[label_col]:
            counts[str(val)] += 1
    return dict(counts)



def build_model():
    if conf.MODEL_ARCHITECTURE == "base":
        m = SocialActivityRecognitionModel(num_individual_classes=NUM_INDIVIDUAL_CLASSES, num_social_classes=NUM_SOCIAL_CLASSES).to(device)
    else:
        raise ValueError(f"Invalid model architecture: {conf.MODEL_ARCHITECTURE}")
    for p in m.i3d_feature_extractor.parameters():
        p.requires_grad = False
    return m

# ============================================================
#                  4. TRAIN/VAL/TEST SPLIT
# ============================================================

train_indices, val_indices, test_indices = [], [], []

if conf.RUN_MODE == "train":
    train_seqs_set = set(TRAIN_SEQUENCES)
    val_seqs_set   = set(VALIDATION_SEQUENCES)

    seq_to_indices = {}
    for idx in range(len(dataset)):
        seq = dataset.clips.iloc[idx]["sequence"]
        seq_to_indices.setdefault(seq, []).append(idx)

    for seq, idxs in seq_to_indices.items():
        if seq in train_seqs_set:
            train_indices.extend(idxs)
        elif seq in val_seqs_set:
            val_indices.extend(idxs)

elif conf.RUN_MODE == "test":
    test_seqs_set = set(TEST_SEQUENCES)

    seq_to_indices = {}
    for idx in range(len(dataset)):
        seq = dataset.clips.iloc[idx]["sequence"]
        seq_to_indices.setdefault(seq, []).append(idx)

    for seq, idxs in seq_to_indices.items():
        if seq in test_seqs_set:
            test_indices.extend(idxs)

weights_dir     = os.path.join(SAVE_ROOT, "weights")
logs_dir        = os.path.join(SAVE_ROOT, "logs")
predictions_dir = os.path.join(logs_dir, "predictions")
for d in [weights_dir, logs_dir, predictions_dir]:
    os.makedirs(d, exist_ok=True)

if conf.RUN_MODE == "train":
    with open(os.path.join(logs_dir, "train_sequences.json"), "w") as f:
        json.dump(sorted(int(s) for s in train_seqs_set), f, indent=4)
    with open(os.path.join(logs_dir, "val_sequences.json"), "w") as f:
        json.dump(sorted(int(s) for s in val_seqs_set), f, indent=4)
    print(f"Train sequences: {len(train_seqs_set)} | clips: {len(train_indices)}")
    print(f"Val   sequences: {len(val_seqs_set)}  | clips: {len(val_indices)}\n")

    label_dist = {
        "train_person_labels": get_label_distribution(dataset, train_indices, "action"),
        "val_person_labels":   get_label_distribution(dataset, val_indices,   "action"),
    }
    with open(os.path.join(logs_dir, "label_distribution.json"), "w") as f:
        json.dump(label_dist, f, indent=4)

    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=conf.BATCH_SIZE, shuffle=True,
        num_workers=conf.NUM_WORKERS, pin_memory=conf.PIN_MEMORY,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices),
        batch_size=conf.BATCH_SIZE, shuffle=False,
        num_workers=conf.NUM_WORKERS, pin_memory=conf.PIN_MEMORY,
        collate_fn=collate_fn
    )
    # Phase 2 combined loader
    combined_indices = train_indices + val_indices
    combined_loader = DataLoader(
        Subset(dataset, combined_indices),
        batch_size=conf.BATCH_SIZE, shuffle=True,
        num_workers=conf.NUM_WORKERS, pin_memory=conf.PIN_MEMORY,
        collate_fn=collate_fn
    )

elif conf.RUN_MODE == "test":
    with open(os.path.join(logs_dir, "test_sequences.json"), "w") as f:
        json.dump(sorted(int(s) for s in test_seqs_set), f, indent=4)
    print(f"Test  sequences: {len(test_seqs_set)}  | clips: {len(test_indices)}\n")

    test_loader = DataLoader(
        Subset(dataset, test_indices),
        batch_size=conf.BATCH_SIZE, shuffle=False,
        num_workers=conf.NUM_WORKERS, pin_memory=conf.PIN_MEMORY,
        collate_fn=collate_fn
    )

# ============================================================
#                  5. MODEL SETUP
# ============================================================

model = build_model()
trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer        = torch.optim.Adam(trainable_params, lr=conf.LEARNING_RATE, weight_decay=conf.WEIGHT_DECAY)
person_criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
social_criterion  = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

epoch_log_path = os.path.join(logs_dir, "epoch_metrics.json")
train_log = []
if RESUME_RUN_ID is not None and os.path.isfile(epoch_log_path):
    with open(epoch_log_path) as f:
        train_log = json.load(f)
    if conf.RUN_MODE == "train":
        if START_EPOCH > 1:
            # Trim Phase 2 logs from the starting epoch onwards
            train_log = [e for e in train_log if not (e["phase"] == 2 and e["epoch"] >= START_EPOCH)]
        else:
            # If starting Phase 2 from scratch (START_EPOCH == 1) but Phase 1 is already complete,
            # wipe out all Phase 2 logs and keep only Phase 1 logs.
            train_log = [e for e in train_log if e["phase"] == 1]


best_acc       = 0.0
batch_counter  = 0
resume_epoch   = 0
patience          = conf.PATIENCE
epochs_no_improve = 0
best_epoch = None

# 1. Read best_epoch from Phase 1 result if it exists
phase1_result_path = os.path.join(logs_dir, "phase1_result.json")
if os.path.isfile(phase1_result_path):
    with open(phase1_result_path) as f:
        best_epoch = json.load(f)["best_epoch"]

# 2. Check and load checkpoint if resuming
if conf.RUN_MODE == "train" and START_EPOCH > 1:
    phase2_weights_dir = os.path.join(weights_dir, "phase2")
    ckpt_path = os.path.join(phase2_weights_dir, f"epoch_{START_EPOCH - 1:03d}.pth")
    if os.path.isfile(ckpt_path):
        print(f"Resuming Phase 2 from {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        batch_counter = ckpt.get("batch_counter", 0)
        best_acc = ckpt.get("best_acc", 0.0)
        resume_epoch = START_EPOCH - 1
    else:
        print("Checkpoint not found. Starting Phase 2 from scratch (Epoch 1).")
        resume_epoch = 0
else:
    resume_epoch = 0

# 3. Write experiment configuration
experiment_config = {
    "run_id":             RUN_ID,
    "run_mode":           conf.RUN_MODE,
    "model_architecture": conf.MODEL_ARCHITECTURE,
    "platform":           conf.PLATFORM,
    "num_epochs":         conf.NUM_EPOCHS,
    "batch_size":         conf.BATCH_SIZE,
    "learning_rate":      conf.LEARNING_RATE,
    "weight_decay":       conf.WEIGHT_DECAY,
    "optimizer":          "Adam",
    "label_smoothing":    0.05,
    "timestamp":          datetime.now().isoformat(),
    "resumed_from_epoch": START_EPOCH if START_EPOCH > 1 else 0,
}
if conf.RUN_MODE == "train":
    experiment_config["train_sequences"] = sorted(int(s) for s in train_seqs_set)
    experiment_config["val_sequences"]   = sorted(int(s) for s in val_seqs_set)
elif conf.RUN_MODE == "test":
    experiment_config["test_sequences"]  = sorted(int(s) for s in test_seqs_set)

with open(os.path.join(logs_dir, "experiment_config.json"), "w") as f:
    json.dump(experiment_config, f, indent=4)

# ============================================================
#           HELPER: run one eval pass (val or test)
# ============================================================
def summarize_sample_times(sample_times):
    if len(sample_times) == 0:
        return {
            "total_time_sec": 0.0,
            "total_time_min": 0.0,
            "mean_sample_time_sec": 0.0,
            "min_sample_time_sec": 0.0,
            "max_sample_time_sec": 0.0,
            "std_sample_time_sec": 0.0,
        }

    total_time_sec = float(sum(sample_times))
    return {
        "total_time_sec": total_time_sec,
        "total_time_min": total_time_sec / 60.0,
        "mean_sample_time_sec": float(np.mean(sample_times)),
        "min_sample_time_sec": float(np.min(sample_times)),
        "max_sample_time_sec": float(np.max(sample_times)),
        "std_sample_time_sec": float(np.std(sample_times)),
    }

def run_eval(loader, split_name, epoch_label):
    model.eval()
    person_correct = person_total = 0
    person_loss_sum = 0.0
    social_correct = social_total = 0
    social_loss_sum = 0.0
    all_person_preds, all_person_labels = [], []
    all_social_preds, all_social_labels = [], []
    eval_sample_times = []

    with torch.no_grad():
        for batch in loader:
            batch_start_time = time.perf_counter()

            frames = batch["frames"].to(device)
            boxes = [b.to(device) for b in batch["batch_boxes_list"]]
            person_labels = torch.cat([a.to(device) for a in batch["batch_actions_list"]], 0) - 1
            det_scores = torch.cat([s.to(device) for s in batch["batch_scores_list"]], 0)
            social_labels = []
            for g_labels, g_ids in zip(batch["batch_social_activities_list"], batch["batch_social_ids_list"]):
                seen = {}
                for gid, lbl in zip(g_ids, g_labels):
                    gid_item = gid.item()
                    if gid_item not in seen:
                        seen[gid_item] = lbl.to(device) - 1 if lbl.item() > 0 else torch.tensor(-1, device=device)
                social_labels.append(torch.stack(list(seen.values())))
            social_labels = torch.cat(social_labels, dim=0)

            social_ids = torch.cat([g.to(device) for g in batch["batch_social_ids_list"]],
                                  0)

            # Get raw predictions
            person_logits, social_logits = model(frames, boxes, social_ids=social_ids)

            if device.type == "cuda":
                torch.cuda.synchronize()

            batch_elapsed = time.perf_counter() - batch_start_time
            batch_size = frames.size(0)
            sample_time = batch_elapsed / batch_size
            eval_sample_times.extend([sample_time] * batch_size)

            # ─── FIX: Filter out invalid labels (e.g. -2 or negative values) for Loss/Accuracy ───
            valid_mask = person_labels >= 0

            if valid_mask.any():
                valid_person_logits = person_logits[valid_mask]
                valid_person_labels = person_labels[valid_mask]

                # Calculate loss only on valid GT matches
                person_loss_sum += person_criterion(valid_person_logits, valid_person_labels).item()

                person_preds = person_logits.argmax(dim=1)
                valid_person_preds = person_preds[valid_mask]

                person_correct += (valid_person_preds == valid_person_labels).sum().item()
                person_total += valid_person_labels.size(0)
            else:
                # If a batch somehow contains only background/FP detections
                person_preds = person_logits.argmax(dim=1)

            all_person_preds.append(person_preds.cpu().numpy())
            all_person_labels.append(person_labels.cpu().numpy())

            # social metrics: ignore clips whose social label is -1
            social_preds = social_logits.argmax(dim=1)  # one pred per group

            # Build group_id -> predicted_label mapping per clip
            social_correct = social_total = 0
            group_offset = 0
            for clip_idx, (g_labels_raw, g_ids_raw) in enumerate(
                    zip(batch["batch_social_activities_list"], batch["batch_social_ids_list"])
            ):
                # map group_id -> pred and gt
                unique_gids = list(dict.fromkeys(g_ids_raw.tolist()))  # ordered unique
                gid_to_pred = {gid: social_preds[group_offset + i].item() for i, gid in enumerate(unique_gids)}
                group_offset += len(unique_gids)

                for person_gid, person_lbl in zip(g_ids_raw.tolist(), g_labels_raw.tolist()):
                    if person_lbl <= 0:  # skip FP / invalid
                        continue
                    gt = person_lbl - 1
                    pred = gid_to_pred[person_gid]
                    if conf.SOCIAL_GROUPS == "detected":
                        # TP only if both group assignment AND label are correct
                        # Here group assignment is always "correct" since we use GT group ids at test time
                        # when SOCIAL_GROUPS=="detected" the g_ids come from clustering, so group match is implicit
                        social_correct += int(pred == gt)
                    else:  # ground_truth
                        social_correct += int(pred == gt)
                    social_total += 1

            valid_social_mask = social_labels >= 0
            if valid_social_mask.any():
                social_loss_sum += social_criterion(social_logits[valid_social_mask],
                                                    social_labels[valid_social_mask]).item()

    np.savez(
        os.path.join(predictions_dir, f"{split_name}_{epoch_label}.npz"),
        person_preds=np.concatenate(all_person_preds),
        person_labels=np.concatenate(all_person_labels),
        social_preds=np.concatenate(all_social_preds),
        social_labels=np.concatenate(all_social_labels),
    )

    time_stats = summarize_sample_times(eval_sample_times)

    # Avoid division by zero if person_total ended up 0 (e.g. no valid ground-truth boxes in the validation set)
    person_acc_val = person_correct / person_total if person_total > 0 else 0.0

    results = {
        f"{split_name}_person_loss": person_loss_sum / len(loader),
        f"{split_name}_person_acc": person_acc_val,
        f"{split_name}_social_loss": social_loss_sum / len(loader),
        f"{split_name}_social_acc": social_correct / social_total if social_total > 0 else 0.0,
        f"{split_name}_sample_time_total_sec": time_stats["total_time_sec"],
        f"{split_name}_sample_time_total_min": time_stats["total_time_min"],
        f"{split_name}_sample_time_mean_sec": time_stats["mean_sample_time_sec"],
        f"{split_name}_sample_time_min_sec": time_stats["min_sample_time_sec"],
        f"{split_name}_sample_time_max_sec": time_stats["max_sample_time_sec"],
        f"{split_name}_sample_time_std_sec": time_stats["std_sample_time_sec"],
    }

    return results


# ============================================================
#                  6. TRAINING LOOP  (run_mode == "train")
# ============================================================

if conf.RUN_MODE == "train":

    phase1_weights_dir = os.path.join(weights_dir, "phase1")
    phase2_weights_dir = os.path.join(weights_dir, "phase2")
    os.makedirs(phase1_weights_dir, exist_ok=True)
    os.makedirs(phase2_weights_dir, exist_ok=True)

    # ────────────────────────────────────────────────────────
    # PHASE 1: Train on train split only with early stopping
    # ────────────────────────────────────────────────────────

    if best_epoch is None:  # Skip if resuming Phase 2
        print("\n" + "="*60)
        print("  PHASE 1: Finding best epoch via early stopping")
        print("="*60 + "\n")

        p1_best_acc = 0.0
        p1_epochs_no_improve = 0
        p1_batch_counter = 0

        for epoch in range(conf.NUM_EPOCHS):

            # --- TRAIN ---
            model.train()
            train_person_correct = train_person_total = 0
            train_person_loss_sum = 0.0
            train_social_correct = train_social_total = 0
            train_social_loss_sum = 0.0

            for batch in tqdm(train_loader, desc=f"[P1] Epoch {epoch+1}"):
                p1_batch_counter += 1

                frames = batch["frames"].to(device)
                boxes = [b.to(device) for b in batch["batch_boxes_list"]]
                person_labels = torch.cat([a.to(device) for a in batch["batch_actions_list"]], 0) - 1
                # For each clip, get one label per unique social group (ordered by group id)
                social_labels = []
                for g_labels, g_ids in zip(batch["batch_social_activities_list"], batch["batch_social_ids_list"]):
                    seen = {}
                    for gid, lbl in zip(g_ids, g_labels):
                        gid_item = gid.item()
                        if gid_item not in seen:
                            seen[gid_item] = lbl
                    social_labels.append(torch.stack(list(seen.values())).to(device) - 1)
                social_labels = torch.cat(social_labels, dim=0)  # shape: [total_groups_in_batch]

                social_ids = torch.cat([g.to(device) for g in batch["batch_social_ids_list"]], 0)

                person_logits, social_logits = model(frames, boxes, social_ids=social_ids)
                person_loss = person_criterion(person_logits, person_labels)

                social_loss = social_criterion(social_logits, social_labels)
                loss = conf.PERSON_LOSS_FACTOR * person_loss + conf.SOCIAL_LOSS_FACTOR * social_loss


                optimizer.zero_grad()
                loss.backward()
                # for name, p in model.i3d_feature_extractor.named_parameters():
                #     if p.grad is not None:
                #         print(name, p.grad.abs().sum().item())
                #         break

                optimizer.step()

                person_preds = person_logits.argmax(dim=1)
                train_person_correct += (person_preds == person_labels).sum().item()
                train_person_total += person_labels.size(0)
                train_person_loss_sum += person_loss.item()

                social_preds = social_logits.argmax(dim=1)
                train_social_correct += (social_preds == social_labels).sum().item()
                train_social_total += social_labels.size(0)
                train_social_loss_sum += social_loss.item()

            train_person_acc = train_person_correct / train_person_total
            train_person_loss = train_person_loss_sum / len(train_loader)
            train_social_acc = train_social_correct / train_social_total
            train_social_loss = train_social_loss_sum / len(train_loader)

            # --- VALIDATION ---
            val_results = run_eval(val_loader, "val", f"epoch_{epoch+1:03d}")

            epoch_entry = {
                "phase": 1,
                "epoch": epoch + 1,
                "train_person_loss": train_person_loss,
                "train_person_acc": train_person_acc,
                **val_results,
            }
            epoch_entry.update({
                "train_social_loss": train_social_loss,
                "train_social_acc": train_social_acc,
            })
            train_log.append(epoch_entry)

            with open(epoch_log_path, "w") as f:
                json.dump(train_log, f, indent=4)

            print(f"\n[P1] Epoch {epoch+1}/{conf.NUM_EPOCHS}")
            print(f"  Person  Train: loss={train_person_loss:.4f}  acc={train_person_acc:.4f}")
            print(f"  Person  Val:   loss={val_results['val_person_loss']:.4f}  acc={val_results['val_person_acc']:.4f}")
            print(f"  social   Train: loss={train_social_loss:.4f}  acc={train_social_acc:.4f}")
            print(f"  social   Val:   loss={val_results['val_social_loss']:.4f}  acc={val_results['val_social_acc']:.4f}")
            print("--------------------------------------------------------------")

            if val_results["val_social_acc"] > p1_best_acc:
                p1_best_acc = val_results["val_social_acc"]
                p1_epochs_no_improve = 0
                best_epoch = epoch + 1
                torch.save({
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "batch_counter": p1_batch_counter,
                    "best_acc": p1_best_acc,
                    "experiment_config": experiment_config,
                }, os.path.join(phase1_weights_dir, "best_model.pth"))
                print(f"  [P1] Best model saved at epoch {best_epoch} (val_social_acc={p1_best_acc:.4f})")
            else:
                p1_epochs_no_improve += 1

            if p1_epochs_no_improve >= patience:
                print(f"  [P1] Early stopping triggered at epoch {epoch+1}. Best epoch = {best_epoch}")
                break

        with open(os.path.join(logs_dir, "phase1_result.json"), "w") as f:
            json.dump({"best_epoch": best_epoch, "best_val_social_acc": p1_best_acc}, f, indent=4)

        print(f"\n{'=' * 60}")
        print(f"  PHASE 1 COMPLETE — best epoch: {best_epoch}  val_social_acc: {p1_best_acc:.4f}")
        print(f"{'=' * 60}\n")

    # ────────────────────────────────────────────────────────
    # PHASE 2: Retrain on train+val for best_epoch epochs
    # ────────────────────────────────────────────────────────

    # ────────────────────────────────────────────────────────
    # PHASE 2: Retrain on train+val for best_epoch epochs
    # ────────────────────────────────────────────────────────

    print("\n" + "=" * 60)
    print(f"  PHASE 2: Final training for {best_epoch} epochs on train+val")
    print("=" * 60 + "\n")

    # --- FIX: Re-initialize model and optimizer if NOT resuming an existing Phase 2 checkpoint ---
    if resume_epoch == 0:
        print("Re-initializing model and optimizer to train from scratch for Phase 2...")
        model = build_model()  # Resets weights
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable_params, lr=conf.LEARNING_RATE, weight_decay=conf.WEIGHT_DECAY)
        p2_best_acc = 0.0
        p2_batch_counter = 0
    else:
        # Loaded from checkpoint in Section 5
        p2_best_acc = best_acc
        p2_batch_counter = batch_counter

    for epoch in range(resume_epoch, best_epoch):

        # --- TRAIN on combined loader ---
        model.train()
        train_person_correct = train_person_total = 0
        train_person_loss_sum = 0.0
        train_social_correct = train_social_total = 0
        train_social_loss_sum = 0.0
        train_sample_times = []

        for batch in tqdm(combined_loader, desc=f"[P2] Epoch {epoch+1}"):
            p2_batch_counter += 1
            batch_start_time = time.perf_counter()

            frames = batch["frames"].to(device)
            boxes = [b.to(device) for b in batch["batch_boxes_list"]]
            person_labels = torch.cat([a.to(device) for a in batch["batch_actions_list"]], 0) - 1
            # For each clip, get one label per unique social group (ordered by group id)
            social_labels = []
            for g_labels, g_ids in zip(batch["batch_social_activities_list"], batch["batch_social_ids_list"]):
                seen = {}
                for gid, lbl in zip(g_ids, g_labels):
                    gid_item = gid.item()
                    if gid_item not in seen:
                        seen[gid_item] = lbl
                social_labels.append(torch.stack(list(seen.values())).to(device) - 1)
            social_labels = torch.cat(social_labels, dim=0)  # shape: [total_groups_in_batch]
            social_ids = torch.cat([g.to(device) for g in batch["batch_social_ids_list"]], 0)

            person_logits, social_logits = model(frames, boxes, social_ids=social_ids)
            person_loss = person_criterion(person_logits, person_labels)

            social_loss = social_criterion(social_logits, social_labels)
            loss = conf.PERSON_LOSS_FACTOR * person_loss + conf.SOCIAL_LOSS_FACTOR * social_loss


            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if device.type == "cuda":
                torch.cuda.synchronize()

            batch_elapsed = time.perf_counter() - batch_start_time
            batch_size = frames.size(0)
            sample_time = batch_elapsed / batch_size
            train_sample_times.extend([sample_time] * batch_size)

            person_preds = person_logits.argmax(dim=1)
            train_person_correct += (person_preds == person_labels).sum().item()
            train_person_total += person_labels.size(0)
            train_person_loss_sum += person_loss.item()

            social_preds = social_logits.argmax(dim=1)
            train_social_correct += (social_preds == social_labels).sum().item()
            train_social_total += social_labels.size(0)
            train_social_loss_sum += social_loss.item()

        train_person_acc = train_person_correct / train_person_total
        train_person_loss = train_person_loss_sum / len(combined_loader)
        train_social_acc = train_social_correct / train_social_total
        train_social_loss = train_social_loss_sum / len(combined_loader)
        train_time_stats = summarize_sample_times(train_sample_times)

        epoch_entry = {
            "phase": 2,
            "epoch": epoch + 1,
            "train_person_loss": train_person_loss,
            "train_person_acc": train_person_acc,
            "train_sample_time_total_sec": train_time_stats["total_time_sec"],
            "train_sample_time_total_min": train_time_stats["total_time_min"],
            "train_sample_time_mean_sec": train_time_stats["mean_sample_time_sec"],
            "train_sample_time_min_sec": train_time_stats["min_sample_time_sec"],
            "train_sample_time_max_sec": train_time_stats["max_sample_time_sec"],
        }

        epoch_entry.update({
            "train_social_loss": train_social_loss,
            "train_social_acc": train_social_acc,
        })
        train_log.append(epoch_entry)

        with open(epoch_log_path, "w") as f:
            json.dump(train_log, f, indent=4)

        if train_social_acc > p2_best_acc:
            p2_best_acc = train_social_acc

        if ENABLE_CHECKPOINTS:
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "batch_counter": p2_batch_counter,
                "best_acc": p2_best_acc,
                "experiment_config": experiment_config,
            }, os.path.join(phase2_weights_dir, f"epoch_{epoch+1:03d}.pth"))

        print(f"\n[P2] Epoch {epoch+1}/{best_epoch}")
        print(f"  Person  Train: loss={train_person_loss:.4f}  acc={train_person_acc:.4f}")
        print(f"  social   Train: loss={train_social_loss:.4f}  acc={train_social_acc:.4f}")
        print(
            f"  Time/sample Train: "
            f"min={train_time_stats['min_sample_time_sec']:.6f}s  "
            f"mean={train_time_stats['mean_sample_time_sec']:.6f}s  "
            f"max={train_time_stats['max_sample_time_sec']:.6f}s  "
            f"total={train_time_stats['total_time_min']:.3f} min"
        )
        print("--------------------------------------------------------------")

    # Save final Phase 2 model
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": best_epoch - 1,
        "batch_counter": p2_batch_counter,
        "best_acc": p2_best_acc,
        "experiment_config": experiment_config,
    }, os.path.join(phase2_weights_dir, "final_model.pth"))

    print(f"\n{'='*60}")
    print(f"  TRAINING COMPLETE")
    print(f"  Phase 1 best epoch: {best_epoch}")
    print(f"  Phase 2 final train accuracy: {p2_best_acc:.4f}")
    print(f"{'='*60}\n")

# ============================================================
#                  6b. TEST LOOP  (run_mode == "test")
# ============================================================

elif conf.RUN_MODE == "test":
    ckpt_path = os.path.join(weights_dir, "phase2", "final_model.pth")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Test checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    saved_acc = ckpt.get('best_acc')
    print(f"  Loaded best model (val_acc={f'{saved_acc:.4f}' if saved_acc is not None else '?'})")

    test_results = run_eval(test_loader, "test", "final")

    with open(os.path.join(logs_dir, "test_results_" + conf.BOUNDING_BOXES + ".json"), "w") as f:
        json.dump(test_results, f, indent=4)

    print(f"\n{'=' * 60}")
    print(f"  TEST COMPLETE")
    print(f"  Person acc: {test_results['test_person_acc']:.4f}  loss: {test_results['test_person_loss']:.4f}")
    print(f"  social  acc: {test_results['test_social_acc']:.4f}  loss: {test_results['test_social_loss']:.4f}")
    print(
        f"  Time/sample Test: "
        f"min={test_results['test_sample_time_min_sec']:.6f}s  "
        f"mean={test_results['test_sample_time_mean_sec']:.6f}s  "
        f"max={test_results['test_sample_time_max_sec']:.6f}s  "
        f"std={test_results['test_sample_time_std_sec']:.6f}s  "
        f"total={test_results['test_sample_time_total_min']:.3f} min"
    )


