import os
import json
from datetime import datetime
from collections import Counter
import time

import numpy as np
import torch
from tqdm import tqdm
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

import conf
import paths
from individual_activity_recognition.social_activity_recognition_model import (
    SocialActivityRecognitionModel,
)
from social_cad_datahelper import SocialCADDataHelper
from social_cad_dataset import SocialCADDataset
from conf import RESUME_RUN_ID
from conf import START_EPOCH


# ============================================================
#             1. RUN MANAGEMENT + LOG DIRECTORY
# ============================================================

if RESUME_RUN_ID is not None:
    RUN_ID = RESUME_RUN_ID
    SAVE_ROOT = os.path.join(paths.RUNS_DIR, conf.DATASET, conf.MODEL_ARCHITECTURE, RUN_ID)
    assert os.path.isdir(SAVE_ROOT), f"Resume directory not found: {SAVE_ROOT}"
else:
    RUN_ID = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    SAVE_ROOT = os.path.join(paths.RUNS_DIR, conf.DATASET, conf.MODEL_ARCHITECTURE, RUN_ID)
    os.makedirs(SAVE_ROOT, exist_ok=True)

SAVE_MODEL_EPOCH = conf.SAVE_MODEL_EPOCH
ENABLE_CHECKPOINTS = conf.ENABLE_CHECKPOINTS

print("\n=== STARTING ACTIVITY RECOGNITION TRAINING ===")
print(f"Run ID           : {RUN_ID}")
print(f"Saving to        : {SAVE_ROOT}")
print(f"Device           : {'cuda' if torch.cuda.is_available() else 'cpu'}")
print(f"Platform         : {conf.PLATFORM}")
print(f"Model            : {conf.MODEL_ARCHITECTURE}")
print(f"Dataset          : {conf.DATASET}")
print(f"Social Groups    : {conf.SOCIAL_GROUPS}")
if RESUME_RUN_ID:
    print(f"Resuming         : epoch {START_EPOCH}")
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

transform = T.Compose(
    [
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.45] * 3, std=[0.225] * 3),
    ]
)

if conf.RUN_MODE == "train":
    datahelper = SocialCADDataHelper(
        paths.CAD_SEQUENCES_DIR,
        paths.SOCIAL_CAD_ANNOTATIONS_DIR,
        csv_name="social_cad_annotations.csv",
        reload=True,
    )
    dataset = SocialCADDataset(
        datahelper, num_frames=conf.CAD_NUM_FRAMES_PER_CLIP, transform=transform
    )
elif conf.RUN_MODE == "test":
    if conf.SOCIAL_GROUPS == "ground_truth":
        datahelper = SocialCADDataHelper(
            paths.CAD_SEQUENCES_DIR,
            paths.SOCIAL_CAD_ANNOTATIONS_DIR,
            csv_name="social_cad_annotations.csv",
            reload=True,
        )
        dataset = SocialCADDataset(
            datahelper, num_frames=conf.CAD_NUM_FRAMES_PER_CLIP, transform=transform
        )
    elif conf.BOUNDING_BOXES == "ground_truth" and conf.SOCIAL_GROUPS == "detected":
        datahelper = SocialCADDataHelper(
            paths.CAD_SEQUENCES_DIR,
            paths.SOCIAL_CAD_ANNOTATIONS_DIR,
            csv_name="social_cad_annotations_with_clustering_gt.csv",
            reload=False,
        )
        dataset = SocialCADDataset(
            datahelper, num_frames=conf.CAD_NUM_FRAMES_PER_CLIP, transform=transform
        )
    elif conf.BOUNDING_BOXES == "detected" and conf.SOCIAL_GROUPS == "detected":
        datahelper = SocialCADDataHelper(
            paths.CAD_SEQUENCES_DIR,
            paths.SOCIAL_CAD_ANNOTATIONS_DIR,
            csv_name="social_cad_annotations_with_clustering_detected.csv",
            reload=False,
        )
        dataset = SocialCADDataset(
            datahelper, num_frames=conf.CAD_NUM_FRAMES_PER_CLIP, transform=transform
        )
    else:
        raise ValueError(f"Invalid SOCIAL_GROUPS mode: {conf.SOCIAL_GROUPS}")
else:
    raise ValueError(f"Invalid RUN_MODE: {conf.RUN_MODE}")

print(f"Dataset loaded: {len(dataset)} clips.\n")


def collate_fn(batch):
    return {
        "sequence_id": [b["sequence_id"] for b in batch],
        "frames": torch.stack([b["frames"] for b in batch]),
        "annotations": [b["annotations"] for b in batch],
        "batch_boxes_list": [b["annotations"]["boxes"] for b in batch],
        "batch_actions_list": [b["annotations"]["person_actions"] for b in batch],
        "batch_social_activities_list": [b["annotations"]["social_activity"] for b in batch],
        "batch_scores_list": [b["annotations"]["scores"] for b in batch],
        "batch_group_ids_list": [b["annotations"]["group_ids"] for b in batch],
        "batch_predicted_group_ids_list": [
            b["annotations"]["predicted_group_ids"] for b in batch
        ],
    }


def get_label_distribution(dataset, indices, label_col):
    counts = Counter()
    for idx in indices:
        seq = dataset.clips.iloc[idx]["sequence"]
        frame = dataset.clips.iloc[idx]["frame"]
        rows = dataset.reader.annotations[
            (dataset.reader.annotations["sequence"] == seq)
            & (dataset.reader.annotations["frame"] == frame)
        ]
        for val in rows[label_col]:
            counts[str(val)] += 1
    return dict(counts)


def build_model():
    if conf.MODEL_ARCHITECTURE == "social":
        model = SocialActivityRecognitionModel(num_individual_classes=NUM_INDIVIDUAL_CLASSES,
                                               num_social_classes=conf.CAD_NUM_SOCIAL_ACTIVITY_CLASSES).to(device)
    else:
        raise ValueError(f"Invalid model architecture: {conf.MODEL_ARCHITECTURE}")

    for p in model.i3d_feature_extractor.parameters():
        p.requires_grad = False

    return model


# ============================================================
#                  4. TRAIN/VAL/TEST SPLIT
# ============================================================

train_indices, val_indices, test_indices = [], [], []

if conf.RUN_MODE == "train":
    train_seqs_set = set(TRAIN_SEQUENCES)
    val_seqs_set = set(VALIDATION_SEQUENCES)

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

weights_dir = os.path.join(SAVE_ROOT, "weights")
logs_dir = os.path.join(SAVE_ROOT, "logs")
predictions_dir = os.path.join(logs_dir, "predictions")
for d in [weights_dir, logs_dir, predictions_dir]:
    os.makedirs(d, exist_ok=True)

if conf.RUN_MODE == "train":
    with open(os.path.join(logs_dir, "train_sequences.json"), "w") as f:
        json.dump(sorted(int(s) for s in train_seqs_set), f, indent=4)
    with open(os.path.join(logs_dir, "val_sequences.json"), "w") as f:
        json.dump(sorted(int(s) for s in val_seqs_set), f, indent=4)

    print(f"Train sequences: {len(train_seqs_set)} | clips: {len(train_indices)}")
    print(f"Val   sequences: {len(val_seqs_set)} | clips: {len(val_indices)}\n")

    label_dist = {
        "train_person_labels": get_label_distribution(dataset, train_indices, "action"),
        "val_person_labels": get_label_distribution(dataset, val_indices, "action"),
    }
    with open(os.path.join(logs_dir, "label_distribution.json"), "w") as f:
        json.dump(label_dist, f, indent=4)

    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=conf.BATCH_SIZE,
        shuffle=True,
        num_workers=conf.NUM_WORKERS,
        pin_memory=conf.PIN_MEMORY,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices),
        batch_size=conf.BATCH_SIZE,
        shuffle=False,
        num_workers=conf.NUM_WORKERS,
        pin_memory=conf.PIN_MEMORY,
        collate_fn=collate_fn,
    )

    combined_indices = train_indices + val_indices
    combined_loader = DataLoader(
        Subset(dataset, combined_indices),
        batch_size=conf.BATCH_SIZE,
        shuffle=True,
        num_workers=conf.NUM_WORKERS,
        pin_memory=conf.PIN_MEMORY,
        collate_fn=collate_fn,
    )

elif conf.RUN_MODE == "test":
    with open(os.path.join(logs_dir, "test_sequences.json"), "w") as f:
        json.dump(sorted(int(s) for s in test_seqs_set), f, indent=4)

    print(f"Test  sequences: {len(test_seqs_set)} | clips: {len(test_indices)}\n")

    test_loader = DataLoader(
        Subset(dataset, test_indices),
        batch_size=conf.BATCH_SIZE,
        shuffle=False,
        num_workers=conf.NUM_WORKERS,
        pin_memory=conf.PIN_MEMORY,
        collate_fn=collate_fn,
    )

# ============================================================
#                  5. MODEL SETUP
# ============================================================

model = build_model()
trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.Adam(
    trainable_params, lr=conf.LEARNING_RATE, weight_decay=conf.WEIGHT_DECAY
)
person_criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
social_criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

epoch_log_path = os.path.join(logs_dir, "epoch_metrics.json")
train_log = []
if RESUME_RUN_ID is not None and os.path.isfile(epoch_log_path):
    with open(epoch_log_path) as f:
        train_log = json.load(f)
    if conf.RUN_MODE == "train":
        if START_EPOCH > 1:
            train_log = [
                e
                for e in train_log
                if not (e["phase"] == 2 and e["epoch"] >= START_EPOCH)
            ]
        else:
            train_log = [e for e in train_log if e["phase"] == 1]

best_acc = 0.0
batch_counter = 0
resume_epoch = 0
patience = conf.PATIENCE
best_epoch = None

phase1_result_path = os.path.join(logs_dir, "phase1_result.json")
if os.path.isfile(phase1_result_path):
    with open(phase1_result_path) as f:
        best_epoch = json.load(f)["best_epoch"]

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

experiment_config = {
    "run_id": RUN_ID,
    "run_mode": conf.RUN_MODE,
    "model_architecture": conf.MODEL_ARCHITECTURE,
    "platform": conf.PLATFORM,
    "num_epochs": conf.NUM_EPOCHS,
    "batch_size": conf.BATCH_SIZE,
    "learning_rate": conf.LEARNING_RATE,
    "weight_decay": conf.WEIGHT_DECAY,
    "optimizer": "Adam",
    "label_smoothing": 0.05,
    "social_groups": conf.SOCIAL_GROUPS,
    "timestamp": datetime.now().isoformat(),
    "resumed_from_epoch": START_EPOCH if START_EPOCH > 1 else 0,
}
if conf.RUN_MODE == "train":
    experiment_config["train_sequences"] = sorted(int(s) for s in train_seqs_set)
    experiment_config["val_sequences"] = sorted(int(s) for s in val_seqs_set)
elif conf.RUN_MODE == "test":
    experiment_config["test_sequences"] = sorted(int(s) for s in test_seqs_set)

with open(os.path.join(logs_dir, "experiment_config.json"), "w") as f:
    json.dump(experiment_config, f, indent=4)

# ============================================================
#                      HELPERS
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


def build_social_targets(batch_social_ids_list, batch_social_activities_list, device):
    social_labels_per_batch = []
    social_group_orders = []

    for social_ids, social_acts in zip(batch_social_ids_list, batch_social_activities_list):
        gid_to_label = {}
        ordered_group_ids = []

        for gid_t, act_t in zip(social_ids, social_acts):
            gid = int(gid_t.item())
            act = int(act_t.item())

            if gid <= 0 or act <= 0:
                continue

            if gid not in gid_to_label:
                gid_to_label[gid] = act - 1
                ordered_group_ids.append(gid)

        social_group_orders.append(ordered_group_ids)

        if ordered_group_ids:
            labels = torch.tensor(
                [gid_to_label[gid] for gid in ordered_group_ids],
                device=device,
                dtype=torch.long,
            )
            social_labels_per_batch.append(labels)

    if social_labels_per_batch:
        social_labels = torch.cat(social_labels_per_batch, dim=0)
    else:
        social_labels = torch.empty(0, device=device, dtype=torch.long)

    return social_labels, social_group_orders


def get_eval_group_id_lists(batch):
    if conf.RUN_MODE == "test" and conf.SOCIAL_GROUPS == "detected":
        return batch["batch_predicted_group_ids_list"]
    return batch["batch_group_ids_list"]


def compute_social_person_accuracy(batch, social_preds, social_group_orders):
    social_correct = 0
    social_total = 0
    group_offset = 0

    for gt_ids_raw, pred_ids_raw, social_acts_raw, ordered_group_ids in zip(
        batch["batch_group_ids_list"],
        batch["batch_predicted_group_ids_list"],
        batch["batch_social_activities_list"],
        social_group_orders,
    ):
        gid_to_pred = {
            gid: int(social_preds[group_offset + i].item())
            for i, gid in enumerate(ordered_group_ids)
        }
        group_offset += len(ordered_group_ids)

        if conf.RUN_MODE == "test" and conf.SOCIAL_GROUPS == "detected":
            for gt_gid_t, pred_gid_t, act_t in zip(gt_ids_raw, pred_ids_raw, social_acts_raw):
                gt_gid = int(gt_gid_t.item())
                pred_gid = int(pred_gid_t.item())
                act = int(act_t.item())

                if gt_gid <= 0 or pred_gid <= 0 or act <= 0:
                    continue

                gt_social = act - 1
                pred_social = gid_to_pred.get(pred_gid, -1)

                group_match = pred_gid == gt_gid

                social_correct += int(group_match and pred_social == gt_social)
                social_total += 1
        else:
            for gt_gid_t, act_t in zip(gt_ids_raw, social_acts_raw):
                gt_gid = int(gt_gid_t.item())
                act = int(act_t.item())

                if gt_gid <= 0 or act <= 0:
                    continue

                gt_social = act - 1
                pred_social = gid_to_pred.get(gt_gid, -1)

                social_correct += int(pred_social == gt_social)
                social_total += 1

    return social_correct, social_total


# ============================================================
#              SOCIAL mAP EVALUATION FUNCTION
# ============================================================

def calculate_social_map(det_records, fn_gt_counts, num_classes):
    """
    Computes Mean Average Precision (mAP) for social activity classes.
    - det_records: List of dicts, each with:
        {"score": float, "pred_class": int, "is_tp": bool}
    - fn_gt_counts: Dict mapping class index to count of missed GT entities (FNs).
    """
    aps = []
    for c in range(num_classes):
        class_records = [r for r in det_records if r["pred_class"] == c]
        class_records = sorted(class_records, key=lambda x: x["score"], reverse=True)

        n_gt = sum(1 for r in class_records if r["is_tp"]) + fn_gt_counts.get(c, 0)
        if n_gt == 0:
            continue

        tp_cumsum = 0
        fp_cumsum = 0
        precisions = []
        recalls = []

        for r in class_records:
            if r["is_tp"]:
                tp_cumsum += 1
            else:
                fp_cumsum += 1

            precision = tp_cumsum / (tp_cumsum + fp_cumsum)
            recall = tp_cumsum / n_gt
            precisions.append(precision)
            recalls.append(recall)

        if not recalls:
            aps.append(0.0)
            continue

        # 11-point Interpolated AP
        ap = 0.0
        for t in np.arange(0.0, 1.1, 0.1):
            p_at_t = [p for p, r in zip(precisions, recalls) if r >= t]
            ap += max(p_at_t) / 11.0 if p_at_t else 0.0

        aps.append(ap)

    return float(np.mean(aps)) if aps else 0.0


def run_eval(loader, split_name, epoch_label):
    model.eval()
    person_correct = 0
    person_total = 0
    person_loss_sum = 0.0
    social_correct = 0
    social_total = 0
    social_loss_sum = 0.0
    all_person_preds, all_person_labels = [], []
    all_social_preds, all_social_labels = [], []
    eval_sample_times = []

    # Check for the requested third option: detected BBs + detected groups + testing mode
    is_detected_social_eval = (
        conf.BOUNDING_BOXES == "detected"
        and conf.RUN_MODE == "test"
        and conf.SOCIAL_GROUPS == "detected"
    )

    det_records = []
    fn_gt_counts = Counter()

    with torch.no_grad():
        for batch in loader:
            batch_start_time = time.perf_counter()

            frames = batch["frames"].to(device)
            boxes = [b.to(device) for b in batch["batch_boxes_list"]]
            person_labels = torch.cat([a.to(device) for a in batch["batch_actions_list"]], 0) - 1

            eval_group_id_lists = get_eval_group_id_lists(batch)
            social_labels, social_group_orders = build_social_targets(
                eval_group_id_lists,
                batch["batch_social_activities_list"],
                device,
            )
            social_ids = torch.cat([g.to(device) for g in eval_group_id_lists], 0)

            person_logits, social_logits = model(frames, boxes, social_ids=social_ids)

            if device.type == "cuda":
                torch.cuda.synchronize()

            batch_elapsed = time.perf_counter() - batch_start_time
            batch_size = frames.size(0)
            eval_sample_times.extend([batch_elapsed / batch_size] * batch_size)

            valid_person_mask = person_labels >= 0
            person_preds = person_logits.argmax(dim=1)
            if valid_person_mask.any():
                person_loss_sum += person_criterion(
                    person_logits[valid_person_mask],
                    person_labels[valid_person_mask],
                ).item()
                person_correct += (
                    person_preds[valid_person_mask] == person_labels[valid_person_mask]
                ).sum().item()
                person_total += valid_person_mask.sum().item()

            all_person_preds.append(person_preds.cpu().numpy())
            all_person_labels.append(person_labels.cpu().numpy())

            if social_labels.numel() > 0:
                social_loss_sum += social_criterion(social_logits, social_labels).item()

            social_preds = social_logits.argmax(dim=1)
            batch_social_correct, batch_social_total = compute_social_person_accuracy(
                batch,
                social_preds,
                social_group_orders,
            )
            social_correct += batch_social_correct
            social_total += batch_social_total

            all_social_preds.append(social_preds.cpu().numpy())
            all_social_labels.append(social_labels.cpu().numpy())

            # ============================================================
            #             SOCIAL mAP EVALUATION DATA COLLECTION
            # ============================================================
            if is_detected_social_eval:
                group_offset = 0
                for gt_ids_raw, pred_ids_raw, social_acts_raw, ordered_group_ids, det_scores_raw in zip(
                    batch["batch_group_ids_list"],
                    batch["batch_predicted_group_ids_list"],
                    batch["batch_social_activities_list"],
                    social_group_orders,
                    batch["batch_scores_list"],
                ):
                    gid_to_pred = {
                        gid: int(social_preds[group_offset + i].item())
                        for i, gid in enumerate(ordered_group_ids)
                    }
                    group_offset += len(ordered_group_ids)

                    # Keep track of matched GT IDs to identify missed targets (FNs)
                    matched_gt_gids = set()

                    for gt_gid_t, pred_gid_t, act_t, score_t in zip(
                        gt_ids_raw, pred_ids_raw, social_acts_raw, det_scores_raw
                    ):
                        gt_gid = int(gt_gid_t.item())
                        pred_gid = int(pred_gid_t.item())
                        act = int(act_t.item())
                        score = float(score_t.item())

                        if act <= 0:
                            continue

                        gt_social = act - 1

                        # Skip background prediction slots or unmatched proposals
                        if pred_gid <= 0:
                            if gt_gid > 0:
                                fn_gt_counts[gt_social] += 1
                            continue

                        pred_social = gid_to_pred.get(pred_gid, -1)
                        if pred_social == -1:
                            continue

                        # Correct matching rule: both group assignments must match and action prediction is correct
                        group_match = (pred_gid == gt_gid) and (gt_gid > 0)
                        is_tp = group_match and (pred_social == gt_social)

                        det_records.append({
                            "score": score,
                            "pred_class": pred_social,
                            "is_tp": is_tp
                        })

                        if is_tp:
                            matched_gt_gids.add(gt_gid)

                    # Compute FNs for GT groups completely missed in this batch item
                    for gt_gid_t, act_t in zip(gt_ids_raw, social_acts_raw):
                        gt_gid = int(gt_gid_t.item())
                        act = int(act_t.item())
                        if gt_gid <= 0 or act <= 0:
                            continue
                        if gt_gid not in matched_gt_gids:
                            fn_gt_counts[act - 1] += 1

    np.savez(
        os.path.join(predictions_dir, f"{split_name}_{epoch_label}.npz"),
        person_preds=np.concatenate(all_person_preds),
        person_labels=np.concatenate(all_person_labels),
        social_preds=np.concatenate(all_social_preds),
        social_labels=np.concatenate(all_social_labels),
    )

    time_stats = summarize_sample_times(eval_sample_times)

    metrics = {
        f"{split_name}_person_loss": person_loss_sum / len(loader),
        f"{split_name}_person_acc": person_correct / person_total if person_total > 0 else 0.0,
        f"{split_name}_social_loss": social_loss_sum / len(loader),
        f"{split_name}_social_acc": social_correct / social_total if social_total > 0 else 0.0,
        f"{split_name}_sample_time_total_sec": time_stats["total_time_sec"],
        f"{split_name}_sample_time_total_min": time_stats["total_time_min"],
        f"{split_name}_sample_time_mean_sec": time_stats["mean_sample_time_sec"],
        f"{split_name}_sample_time_min_sec": time_stats["min_sample_time_sec"],
        f"{split_name}_sample_time_max_sec": time_stats["max_sample_time_sec"],
        f"{split_name}_sample_time_std_sec": time_stats["std_sample_time_sec"],
    }

    if is_detected_social_eval:
        social_map = calculate_social_map(det_records, fn_gt_counts, num_classes=NUM_SOCIAL_CLASSES)
        metrics[f"{split_name}_social_mAP"] = social_map

    return metrics


# ============================================================
#                  6. TRAINING LOOP
# ============================================================

if conf.RUN_MODE == "train":
    phase1_weights_dir = os.path.join(weights_dir, "phase1")
    phase2_weights_dir = os.path.join(weights_dir, "phase2")
    os.makedirs(phase1_weights_dir, exist_ok=True)
    os.makedirs(phase2_weights_dir, exist_ok=True)

    if best_epoch is None:
        print("\n" + "=" * 60)
        print("  PHASE 1: Finding best epoch via early stopping")
        print("=" * 60 + "\n")

        p1_best_acc = 0.0
        p1_epochs_no_improve = 0
        p1_batch_counter = 0

        for epoch in range(conf.NUM_EPOCHS):
            model.train()
            train_person_correct = 0
            train_person_total = 0
            train_person_loss_sum = 0.0
            train_social_correct = 0
            train_social_total = 0
            train_social_loss_sum = 0.0

            for batch in tqdm(train_loader, desc=f"[P1] Epoch {epoch + 1}"):
                p1_batch_counter += 1

                frames = batch["frames"].to(device)
                boxes = [b.to(device) for b in batch["batch_boxes_list"]]
                person_labels = torch.cat([a.to(device) for a in batch["batch_actions_list"]], 0) - 1

                social_labels, social_group_orders = build_social_targets(
                    batch["batch_group_ids_list"],
                    batch["batch_social_activities_list"],
                    device,
                )
                social_ids = torch.cat([g.to(device) for g in batch["batch_group_ids_list"]], 0)

                person_logits, social_logits = model(frames, boxes, social_ids=social_ids)

                valid_person_mask = person_labels >= 0
                if valid_person_mask.any():
                    person_loss = person_criterion(
                        person_logits[valid_person_mask],
                        person_labels[valid_person_mask],
                    )
                else:
                    person_loss = torch.tensor(0.0, device=device)

                if social_labels.numel() > 0:
                    social_loss = social_criterion(social_logits, social_labels)
                else:
                    social_loss = torch.tensor(0.0, device=device)

                loss = (
                    conf.PERSON_LOSS_FACTOR * person_loss
                    + conf.SOCIAL_LOSS_FACTOR * social_loss
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                person_preds = person_logits.argmax(dim=1)
                if valid_person_mask.any():
                    train_person_correct += (
                        person_preds[valid_person_mask] == person_labels[valid_person_mask]
                    ).sum().item()
                    train_person_total += valid_person_mask.sum().item()
                    train_person_loss_sum += person_loss.item()

                social_preds = social_logits.argmax(dim=1)
                batch_social_correct, batch_social_total = compute_social_person_accuracy(
                    batch,
                    social_preds,
                    social_group_orders,
                )
                train_social_correct += batch_social_correct
                train_social_total += batch_social_total
                if social_labels.numel() > 0:
                    train_social_loss_sum += social_loss.item()

            train_person_acc = (
                train_person_correct / train_person_total if train_person_total > 0 else 0.0
            )
            train_person_loss = train_person_loss_sum / len(train_loader)
            train_social_acc = (
                train_social_correct / train_social_total if train_social_total > 0 else 0.0
            )
            train_social_loss = train_social_loss_sum / len(train_loader)

            val_results = run_eval(val_loader, "val", f"epoch_{epoch + 1:03d}")

            epoch_entry = {
                "phase": 1,
                "epoch": epoch + 1,
                "train_person_loss": train_person_loss,
                "train_person_acc": train_person_acc,
                "train_social_loss": train_social_loss,
                "train_social_acc": train_social_acc,
                **val_results,
            }
            train_log.append(epoch_entry)

            with open(epoch_log_path, "w") as f:
                json.dump(train_log, f, indent=4)

            print(f"\n[P1] Epoch {epoch + 1}/{conf.NUM_EPOCHS}")
            print(
                f"  Person Train: loss={train_person_loss:.4f}  acc={train_person_acc:.4f}"
            )
            print(
                f"  Person Val:   loss={val_results['val_person_loss']:.4f}  acc={val_results['val_person_acc']:.4f}"
            )
            print(
                f"  Social Train: loss={train_social_loss:.4f}  acc={train_social_acc:.4f}"
            )
            print(
                f"  Social Val:   loss={val_results['val_social_loss']:.4f}  acc={val_results['val_social_acc']:.4f}"
            )
            print("--------------------------------------------------------------")

            if val_results["val_social_acc"] > p1_best_acc:
                p1_best_acc = val_results["val_social_acc"]
                p1_epochs_no_improve = 0
                best_epoch = epoch + 1
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "epoch": epoch,
                        "batch_counter": p1_batch_counter,
                        "best_acc": p1_best_acc,
                        "experiment_config": experiment_config,
                    },
                    os.path.join(phase1_weights_dir, "best_model.pth"),
                )
                print(
                    f"  [P1] Best model saved at epoch {best_epoch} (val_social_acc={p1_best_acc:.4f})"
                )
            else:
                p1_epochs_no_improve += 1

            if p1_epochs_no_improve >= patience:
                print(
                    f"  [P1] Early stopping triggered at epoch {epoch + 1}. Best epoch = {best_epoch}"
                )
                break

        with open(os.path.join(logs_dir, "phase1_result.json"), "w") as f:
            json.dump(
                {"best_epoch": best_epoch, "best_val_social_acc": p1_best_acc},
                f,
                indent=4,
            )

        print(f"\n{'=' * 60}")
        print(
            f"  PHASE 1 COMPLETE — best epoch: {best_epoch}  val_social_acc: {p1_best_acc:.4f}"
        )
        print(f"{'=' * 60}\n")

    print("\n" + "=" * 60)
    print(f"  PHASE 2: Final training for {best_epoch} epochs on train+val")
    print("=" * 60 + "\n")

    if resume_epoch == 0:
        print("Re-initializing model and optimizer to train from scratch for Phase 2...")
        model = build_model()
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(
            trainable_params, lr=conf.LEARNING_RATE, weight_decay=conf.WEIGHT_DECAY
        )
        p2_best_acc = 0.0
        p2_batch_counter = 0
    else:
        p2_best_acc = best_acc
        p2_batch_counter = batch_counter

    for epoch in range(resume_epoch, best_epoch):
        model.train()
        train_person_correct = 0
        train_person_total = 0
        train_person_loss_sum = 0.0
        train_social_correct = 0
        train_social_total = 0
        train_social_loss_sum = 0.0
        train_sample_times = []

        for batch in tqdm(combined_loader, desc=f"[P2] Epoch {epoch + 1}"):
            p2_batch_counter += 1
            batch_start_time = time.perf_counter()

            frames = batch["frames"].to(device)
            boxes = [b.to(device) for b in batch["batch_boxes_list"]]
            person_labels = torch.cat([a.to(device) for a in batch["batch_actions_list"]], 0) - 1

            social_labels, social_group_orders = build_social_targets(
                batch["batch_group_ids_list"],
                batch["batch_social_activities_list"],
                device,
            )
            social_ids = torch.cat([g.to(device) for g in batch["batch_group_ids_list"]], 0)

            person_logits, social_logits = model(frames, boxes, social_ids=social_ids)

            valid_person_mask = person_labels >= 0
            if valid_person_mask.any():
                person_loss = person_criterion(
                    person_logits[valid_person_mask],
                    person_labels[valid_person_mask],
                )
            else:
                person_loss = torch.tensor(0.0, device=device)

            if social_labels.numel() > 0:
                social_loss = social_criterion(social_logits, social_labels)
            else:
                social_loss = torch.tensor(0.0, device=device)

            loss = (
                conf.PERSON_LOSS_FACTOR * person_loss
                + conf.SOCIAL_LOSS_FACTOR * social_loss
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if device.type == "cuda":
                torch.cuda.synchronize()

            batch_elapsed = time.perf_counter() - batch_start_time
            batch_size = frames.size(0)
            train_sample_times.extend([batch_elapsed / batch_size] * batch_size)

            person_preds = person_logits.argmax(dim=1)
            if valid_person_mask.any():
                train_person_correct += (
                    person_preds[valid_person_mask] == person_labels[valid_person_mask]
                ).sum().item()
                train_person_total += valid_person_mask.sum().item()
                train_person_loss_sum += person_loss.item()

            social_preds = social_logits.argmax(dim=1)
            batch_social_correct, batch_social_total = compute_social_person_accuracy(
                batch,
                social_preds,
                social_group_orders,
            )
            train_social_correct += batch_social_correct
            train_social_total += batch_social_total
            if social_labels.numel() > 0:
                train_social_loss_sum += social_loss.item()

        train_person_acc = (
            train_person_correct / train_person_total if train_person_total > 0 else 0.0
        )
        train_person_loss = train_person_loss_sum / len(combined_loader)
        train_social_acc = (
            train_social_correct / train_social_total if train_social_total > 0 else 0.0
        )
        train_social_loss = train_social_loss_sum / len(combined_loader)
        train_time_stats = summarize_sample_times(train_sample_times)

        epoch_entry = {
            "phase": 2,
            "epoch": epoch + 1,
            "train_person_loss": train_person_loss,
            "train_person_acc": train_person_acc,
            "train_social_loss": train_social_loss,
            "train_social_acc": train_social_acc,
            "train_sample_time_total_sec": train_time_stats["total_time_sec"],
            "train_sample_time_total_min": train_time_stats["total_time_min"],
            "train_sample_time_mean_sec": train_time_stats["mean_sample_time_sec"],
            "train_sample_time_min_sec": train_time_stats["min_sample_time_sec"],
            "train_sample_time_max_sec": train_time_stats["max_sample_time_sec"],
        }
        train_log.append(epoch_entry)

        with open(epoch_log_path, "w") as f:
            json.dump(train_log, f, indent=4)

        if train_social_acc > p2_best_acc:
            p2_best_acc = train_social_acc

        if ENABLE_CHECKPOINTS:
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "batch_counter": p2_batch_counter,
                    "best_acc": p2_best_acc,
                    "experiment_config": experiment_config,
                },
                os.path.join(phase2_weights_dir, f"epoch_{epoch + 1:03d}.pth"),
            )

        print(f"\n[P2] Epoch {epoch + 1}/{best_epoch}")
        print(f"  Person Train: loss={train_person_loss:.4f}  acc={train_person_acc:.4f}")
        print(f"  Social Train: loss={train_social_loss:.4f}  acc={train_social_acc:.4f}")
        print(
            f"  Time/sample Train: "
            f"min={train_time_stats['min_sample_time_sec']:.6f}s  "
            f"mean={train_time_stats['mean_sample_time_sec']:.6f}s  "
            f"max={train_time_stats['max_sample_time_sec']:.6f}s  "
            f"total={train_time_stats['total_time_min']:.3f} min"
        )
        print("--------------------------------------------------------------")

    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": best_epoch - 1,
            "batch_counter": p2_batch_counter,
            "best_acc": p2_best_acc,
            "experiment_config": experiment_config,
        },
        os.path.join(phase2_weights_dir, "final_model.pth"),
    )

    print(f"\n{'=' * 60}")
    print("  TRAINING COMPLETE")
    print(f"  Phase 1 best epoch: {best_epoch}")
    print(f"  Phase 2 final train accuracy: {p2_best_acc:.4f}")
    print(f"{'=' * 60}\n")

# ============================================================
#                  6b. TEST LOOP
# ============================================================

elif conf.RUN_MODE == "test":
    ckpt_path = os.path.join(weights_dir, "phase2", "final_model.pth")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Test checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    saved_acc = ckpt.get("best_acc")
    print(
        f"  Loaded best model (val_acc={f'{saved_acc:.4f}' if saved_acc is not None else '?'})"
    )

    test_results = run_eval(test_loader, "test", "final")

    with open(os.path.join(logs_dir, f"test_results_social_{conf.SOCIAL_GROUPS}_bb_{conf.BOUNDING_BOXES}.json"), "w") as f:
        json.dump(test_results, f, indent=4)

    print(f"\n{'=' * 60}")
    print("  TEST COMPLETE")
    print(
        f"  Person acc: {test_results['test_person_acc']:.4f}  loss: {test_results['test_person_loss']:.4f}"
    )
    print(
        f"  Social acc: {test_results['test_social_acc']:.4f}  loss: {test_results['test_social_loss']:.4f}"
    )
    if "test_social_mAP" in test_results:
        print(f"  Social mAP: {test_results['test_social_mAP']:.4f}")
    print(
        f"  Time/sample Test: "
        f"min={test_results['test_sample_time_min_sec']:.6f}s  "
        f"mean={test_results['test_sample_time_mean_sec']:.6f}s  "
        f"max={test_results['test_sample_time_max_sec']:.6f}s  "
        f"std={test_results['test_sample_time_std_sec']:.6f}s  "
        f"total={test_results['test_sample_time_total_min']:.3f} min"
    )
