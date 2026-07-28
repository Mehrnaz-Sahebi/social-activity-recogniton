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
from social_cad_datahelper import SocialCADDataHelper
from social_cad_dataset import SocialCADDataset
from individual_activity_recognition.group_activity_recognition_model import GroupActivityRecognitionModel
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

TRAIN_SEQUENCES = None
VALIDATION_SEQUENCES = None
TEST_SEQUENCES = None

if conf.DATASET == "CAD":
    TRAIN_SEQUENCES = conf.CAD_TRAIN_SEQUENCES
    VALIDATION_SEQUENCES = conf.CAD_VALIDATION_SEQUENCES
    TEST_SEQUENCES = conf.CAD_TEST_SEQUENCES
    NUM_INDIVIDUAL_CLASSES = conf.CAD_NUM_INDIVIDUAL_ACTIVITY_CLASSES
    NUM_GROUP_CLASSES = conf.CAD_NUM_GROUP_ACTIVITY_CLASSES
elif conf.DATASET == "volleyball":
    TRAIN_SEQUENCES = conf.VOLLEYBALL_TRAIN_SEQUENCES
    VALIDATION_SEQUENCES = conf.VOLLEYBALL_VALIDATION_SEQUENCES
    TEST_SEQUENCES = conf.VOLLEYBALL_TEST_SEQUENCES
    NUM_INDIVIDUAL_CLASSES = conf.VOLLEYBALL_NUM_INDIVIDUAL_ACTIVITY_CLASSES
    NUM_GROUP_CLASSES = conf.VOLLEYBALL_NUM_GROUP_ACTIVITY_CLASSES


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
    if conf.DATASET == "CAD":
        datahelper = SocialCADDataHelper(paths.CAD_SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR,
                                         csv_name="social_cad_annotations.csv", reload=True)
        dataset = SocialCADDataset(datahelper, num_frames=conf.CAD_NUM_FRAMES_PER_CLIP, transform=transform)
    elif conf.DATASET == "volleyball":
        datahelper = VolleyballDataHelper(paths.VOLLEYBALL_SEQUENCES_DIR, paths.VOLLEYBALL_ANNOTATIONS_DIR,
                                             csv_name="volleyball_annotations.csv", reload=True)
        dataset = VolleyballDataset(datahelper, num_frames=conf.VOLLEYBALL_NUM_FRAMES_PER_CLIP, transform=transform)
elif conf.RUN_MODE == "test":
    if conf.DATASET == "CAD" and conf.BOUNDING_BOXES == "ground_truth":
        datahelper = SocialCADDataHelper(paths.CAD_SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR,
                                         csv_name="social_cad_annotations.csv", reload=True)
        dataset = SocialCADDataset(datahelper, num_frames=conf.CAD_NUM_FRAMES_PER_CLIP, transform=transform)
    elif conf.DATASET == "CAD" and conf.BOUNDING_BOXES == "detected":
        datahelper = SocialCADDataHelper(paths.CAD_SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR,
                                                  csv_name="social_cad_annotations_with_detection.csv", reload=False)
        dataset = SocialCADDataset(datahelper, num_frames=conf.CAD_NUM_FRAMES_PER_CLIP, transform=transform)
    elif conf.DATASET == "volleyball" and conf.BOUNDING_BOXES == "ground_truth":
        datahelper = VolleyballDataHelper(paths.VOLLEYBALL_SEQUENCES_DIR, paths.VOLLEYBALL_ANNOTATIONS_DIR,
                                          csv_name="volleyball_annotations.csv", reload=True)
        dataset = VolleyballDataset(datahelper, num_frames=conf.VOLLEYBALL_NUM_FRAMES_PER_CLIP, transform=transform)
    elif conf.DATASET == "volleyball" and conf.BOUNDING_BOXES == "detected":
        datahelper = VolleyballDataHelper(paths.VOLLEYBALL_SEQUENCES_DIR, paths.VOLLEYBALL_ANNOTATIONS_DIR,
                                                   csv_name="volleyball_annotations_with_detection.csv", reload=False)
        dataset = VolleyballDataset(datahelper, num_frames=conf.VOLLEYBALL_NUM_FRAMES_PER_CLIP, transform=transform)

print(f"Dataset loaded: {len(dataset)} clips.\n")


def collate_fn(batch):
    base = {
        "sequence_id":                 [b["sequence_id"] for b in batch],
        "frames":                      torch.stack([b["frames"] for b in batch]),
        "annotations":                 [b["annotations"] for b in batch],
        "batch_boxes_list":            [b["annotations"]["boxes"] for b in batch],
        "batch_actions_list":          [b["annotations"]["person_actions"] for b in batch],
        "batch_group_activities_list": [b["annotations"]["group_activity"] for b in batch],
        "batch_scores_list":           [b["annotations"]["scores"] for b in batch],  # ADD
    }
    if conf.DATASET == "CAD":
        base["batch_group_ids_list"] = [b["annotations"]["group_ids"] for b in batch]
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
        m = GroupActivityRecognitionModel(use_self_attention=False, use_gat=False,
                                          num_individual_classes=NUM_INDIVIDUAL_CLASSES,
                                          num_group_classes=NUM_GROUP_CLASSES).to(device)
    elif conf.MODEL_ARCHITECTURE == "with_self_attention":
        m = GroupActivityRecognitionModel(use_self_attention=True, use_gat=False,
                                          num_individual_classes=NUM_INDIVIDUAL_CLASSES,
                                          num_group_classes=NUM_GROUP_CLASSES).to(device)
    elif conf.MODEL_ARCHITECTURE == "with_gat":
        m = GroupActivityRecognitionModel(use_self_attention=True, use_gat=True,
                                          num_individual_classes=NUM_INDIVIDUAL_CLASSES,
                                          num_group_classes=NUM_GROUP_CLASSES).to(device)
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
group_criterion  = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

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


def _compute_map(det_records, fn_gt_labels, num_classes):
    # set counts to zero for each class
    gt_count = {c: 0 for c in range(0, num_classes)}
    for r in det_records:
        # if a box is not fp and gt is not none, counts it as a gt
        if not r["is_fp_box"] and r["gt_class"] is not None:
            gt_count[r["gt_class"]] = gt_count.get(r["gt_class"], 0) + 1
    # magic happens here lol. so it adds the number of fns of each class to the number of tps of that class
    for lbl in fn_gt_labels:
        gt_count[lbl] = gt_count.get(lbl, 0) + 1

    ap_per_class = {}
    for c in range(0, num_classes):
        total_gt = gt_count.get(c, 0)
        print(f"class count for class {c}: {total_gt}")
        if total_gt == 0:
            continue
        # for each class it sorts all the predictions based on det score
        class_dets = [r for r in det_records if r["pred_class"] == c]
        class_dets.sort(key=lambda r: r["score"], reverse=True)

        tp_cum = fp_cum = 0
        precisions, recalls = [], []

        for r in class_dets:
            # for every prediction in the sorted list if it is not fp and the prediction is correct then it is a whole tp
            if not r["is_fp_box"] and r["gt_class"] == c:
                tp_cum += 1
            # if not it is a fp. meaning if the predicted is 5 and the original is 2 then it is a fp for 5. and if it is predicted 2 but it was a fp box from the first.
            # also both can be wrong ig
            else:
                fp_cum += 1
            precisions.append(tp_cum / (tp_cum + fp_cum))
            recalls.append(tp_cum / total_gt)
        print(f"fn count for class {c}: {total_gt - tp_cum}")
        if len(precisions) == 0:
            ap_per_class[c] = 0.0
            continue

        precisions = np.asarray(precisions)
        recalls = np.asarray(recalls)

        mrec = np.concatenate(([0.0], recalls, [1.0]))
        mpre = np.concatenate(([0.0], precisions, [0.0]))

        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = max(mpre[i - 1], mpre[i])

        changed = np.where(mrec[1:] != mrec[:-1])[0]
        ap = np.sum((mrec[changed + 1] - mrec[changed]) * mpre[changed + 1])

        ap_per_class[c] = ap

    map_val = float(np.mean(list(ap_per_class.values()))) if ap_per_class else 0.0
    return {**ap_per_class, "mAP": map_val}



def run_eval(loader, split_name, epoch_label, group_conf_threshold=0.15):
    model.eval()
    person_correct = person_total = 0
    person_loss_sum = 0.0
    group_correct = group_total = 0
    group_loss_sum = 0.0
    all_person_preds, all_person_labels = [], []
    all_group_preds, all_group_labels = [], []

    # For mAP when using detected BBs
    det_records = []  # one entry per box that went through the model (TP-box or FP-box)
    fn_gt_labels = []  # GT labels of BB-FN boxes (NaN coords, never cropped)
    eval_sample_times = []

    with torch.no_grad():
        for batch in loader:
            batch_start_time = time.perf_counter()

            frames = batch["frames"].to(device)
            boxes = [b.to(device) for b in batch["batch_boxes_list"]]
            person_labels = torch.cat([a.to(device) for a in batch["batch_actions_list"]], 0) - 1
            det_scores = torch.cat([s.to(device) for s in batch["batch_scores_list"]], 0)
            if conf.BOUNDING_BOXES == "detected" and conf.DATASET == "volleyball":
                group_box_mask = det_scores >= group_conf_threshold  # shape: [total_boxes_in_batch]
            else:
                group_box_mask = None
            group_labels_list = []
            for g in batch["batch_group_activities_list"]:
                # Filter out invalid placeholder labels (like <= 0 before shift, or <= -1)
                # Assuming valid raw annotations are 1-based (1, 2, 3...) and FP/dummy is <= 0
                valid_g = g[g > 0]

                if len(valid_g) > 0:
                    # Use the first valid person's group label and shift to 0-indexed
                    group_labels_list.append(valid_g[0].to(device) - 1)
                else:
                    # Fallback: if the entire clip contains only FP boxes and no GT match at all,
                    # assign a temporary dummy class (-1) so it gets safely ignored by our masks.
                    group_labels_list.append(torch.tensor(-1, device=device))

            group_labels = torch.stack(group_labels_list)
            group_ids = torch.cat([g.to(device) for g in batch["batch_group_ids_list"]],
                                  0) if conf.DATASET == "CAD" else None

            person_logits, group_logits = model(frames, boxes, group_ids=group_ids, group_box_mask=group_box_mask)

            if device.type == "cuda":
                torch.cuda.synchronize()

            batch_elapsed = time.perf_counter() - batch_start_time
            batch_size = frames.size(0)
            sample_time = batch_elapsed / batch_size
            eval_sample_times.extend([sample_time] * batch_size)

            # Filter out invalid labels (e.g. -2 or negative values) for Loss/Accuracy ───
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

            # Group metrics: ignore clips whose group label is -1
            group_preds = group_logits.argmax(dim=1)

            valid_group_mask = group_labels >= 0

            if valid_group_mask.any():
                valid_group_logits = group_logits[valid_group_mask]
                valid_group_labels = group_labels[valid_group_mask]
                valid_group_preds = group_preds[valid_group_mask]

                group_loss_sum += group_criterion(valid_group_logits, valid_group_labels).item()
                group_correct += (valid_group_preds == valid_group_labels).sum().item()
                group_total += valid_group_labels.size(0)

            all_group_preds.append(group_preds.cpu().numpy())
            all_group_labels.append(group_labels.cpu().numpy())

            # ── mAP bookkeeping (detected BBs only)
            if conf.BOUNDING_BOXES == "detected":
                preds_np = person_preds.cpu().numpy()
                gt_np = person_labels.cpu().numpy()
                scores_np = det_scores.cpu().numpy()

                for i in range(len(preds_np)):
                    # if the label is less than zero then it is fp
                    is_fp_box = (gt_np[i] < 0)
                    det_records.append({
                        "pred_class": int(preds_np[i]),
                        # puts gt_class to None if it is a fp box
                        "gt_class": int(gt_np[i]) if not is_fp_box else None,
                        "is_fp_box": is_fp_box,
                        "score": float(scores_np[i]),
                    })
                # add all the gt action labels for fn boxes to a list
                for ann in batch["annotations"]:
                    if "fn_action_labels" in ann:
                        fn_gt_labels.extend([int(l) - 1 for l in ann["fn_action_labels"]])
                    print(f"total fn count: {len(fn_gt_labels)}")

    np.savez(
        os.path.join(predictions_dir, f"{split_name}_{epoch_label}.npz"),
        person_preds=np.concatenate(all_person_preds),
        person_labels=np.concatenate(all_person_labels),
        group_preds=np.concatenate(all_group_preds),
        group_labels=np.concatenate(all_group_labels),
    )

    time_stats = summarize_sample_times(eval_sample_times)

    # Avoid division by zero if person_total ended up 0 (e.g. no valid ground-truth boxes in the validation set)
    person_acc_val = person_correct / person_total if person_total > 0 else 0.0

    results = {
        f"{split_name}_person_loss": person_loss_sum / len(loader),
        f"{split_name}_person_acc": person_acc_val,
        f"{split_name}_group_loss": group_loss_sum / len(loader),
        f"{split_name}_group_acc": group_correct / group_total if group_total > 0 else 0.0,
        f"{split_name}_sample_time_total_sec": time_stats["total_time_sec"],
        f"{split_name}_sample_time_total_min": time_stats["total_time_min"],
        f"{split_name}_sample_time_mean_sec": time_stats["mean_sample_time_sec"],
        f"{split_name}_sample_time_min_sec": time_stats["min_sample_time_sec"],
        f"{split_name}_sample_time_max_sec": time_stats["max_sample_time_sec"],
        f"{split_name}_sample_time_std_sec": time_stats["std_sample_time_sec"],
    }

    if conf.BOUNDING_BOXES == "detected" and det_records:
        num_cls = NUM_INDIVIDUAL_CLASSES
        map_results = _compute_map(det_records, fn_gt_labels, num_cls)
        results[f"{split_name}_person_mAP"] = map_results["mAP"]
        results[f"{split_name}_person_AP_per_class"] = {
            str(k): v for k, v in map_results.items() if k != "mAP"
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
            train_group_correct = train_group_total = 0
            train_group_loss_sum = 0.0

            for batch in tqdm(train_loader, desc=f"[P1] Epoch {epoch+1}"):
                p1_batch_counter += 1

                frames = batch["frames"].to(device)
                boxes = [b.to(device) for b in batch["batch_boxes_list"]]
                person_labels = torch.cat([a.to(device) for a in batch["batch_actions_list"]], 0) - 1
                group_labels = torch.stack([g[0].to(device) for g in batch["batch_group_activities_list"]]) - 1
                group_ids = torch.cat([g.to(device) for g in batch["batch_group_ids_list"]], 0) if conf.DATASET == "CAD" else None

                person_logits, group_logits = model(frames, boxes, group_ids=group_ids)
                person_loss = person_criterion(person_logits, person_labels)

                group_loss = group_criterion(group_logits, group_labels)
                loss = conf.PERSON_LOSS_FACTOR * person_loss + group_loss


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

                group_preds = group_logits.argmax(dim=1)
                train_group_correct += (group_preds == group_labels).sum().item()
                train_group_total += group_labels.size(0)
                train_group_loss_sum += group_loss.item()

            train_person_acc = train_person_correct / train_person_total
            train_person_loss = train_person_loss_sum / len(train_loader)
            train_group_acc = train_group_correct / train_group_total
            train_group_loss = train_group_loss_sum / len(train_loader)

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
                "train_group_loss": train_group_loss,
                "train_group_acc": train_group_acc,
            })
            train_log.append(epoch_entry)

            with open(epoch_log_path, "w") as f:
                json.dump(train_log, f, indent=4)

            print(f"\n[P1] Epoch {epoch+1}/{conf.NUM_EPOCHS}")
            print(f"  Person  Train: loss={train_person_loss:.4f}  acc={train_person_acc:.4f}")
            print(f"  Person  Val:   loss={val_results['val_person_loss']:.4f}  acc={val_results['val_person_acc']:.4f}")
            print(f"  Group   Train: loss={train_group_loss:.4f}  acc={train_group_acc:.4f}")
            print(f"  Group   Val:   loss={val_results['val_group_loss']:.4f}  acc={val_results['val_group_acc']:.4f}")
            print("--------------------------------------------------------------")

            if val_results["val_group_acc"] > p1_best_acc:
                p1_best_acc = val_results["val_group_acc"]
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
                print(f"  [P1] Best model saved at epoch {best_epoch} (val_group_acc={p1_best_acc:.4f})")
            else:
                p1_epochs_no_improve += 1

            if p1_epochs_no_improve >= patience:
                print(f"  [P1] Early stopping triggered at epoch {epoch+1}. Best epoch = {best_epoch}")
                break

        with open(os.path.join(logs_dir, "phase1_result.json"), "w") as f:
            json.dump({"best_epoch": best_epoch, "best_val_group_acc": p1_best_acc}, f, indent=4)

        print(f"\n{'=' * 60}")
        print(f"  PHASE 1 COMPLETE — best epoch: {best_epoch}  val_group_acc: {p1_best_acc:.4f}")
        print(f"{'=' * 60}\n")

    # ────────────────────────────────────────────────────────
    # PHASE 2: Retrain on train+val for best_epoch epochs
    # ────────────────────────────────────────────────────────

    print("\n" + "=" * 60)
    print(f"  PHASE 2: Final training for {best_epoch} epochs on train+val")
    print("=" * 60 + "\n")

    # Re-initialize model and optimizer if NOT resuming an existing Phase 2 checkpoint
    if resume_epoch == 0:
        print("Re-initializing model and optimizer to train from scratch for Phase 2...")
        model = build_model()  # Resets weights
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable_params, lr=conf.LEARNING_RATE, weight_decay=conf.WEIGHT_DECAY)
        p2_best_acc = 0.0
        p2_batch_counter = 0
    else:
        # Loaded from checkpoint
        p2_best_acc = best_acc
        p2_batch_counter = batch_counter

    for epoch in range(resume_epoch, best_epoch):

        model.train()
        train_person_correct = train_person_total = 0
        train_person_loss_sum = 0.0
        train_group_correct = train_group_total = 0
        train_group_loss_sum = 0.0
        train_sample_times = []

        for batch in tqdm(combined_loader, desc=f"[P2] Epoch {epoch+1}"):
            p2_batch_counter += 1
            batch_start_time = time.perf_counter()

            frames = batch["frames"].to(device)
            boxes = [b.to(device) for b in batch["batch_boxes_list"]]
            person_labels = torch.cat([a.to(device) for a in batch["batch_actions_list"]], 0) - 1
            group_labels = torch.stack([g[0].to(device) for g in batch["batch_group_activities_list"]]) - 1
            group_ids = torch.cat([g.to(device) for g in batch["batch_group_ids_list"]], 0) if conf.DATASET == "CAD" else None

            person_logits, group_logits = model(frames, boxes, group_ids=group_ids)
            person_loss = person_criterion(person_logits, person_labels)

            group_loss = group_criterion(group_logits, group_labels)
            loss = conf.PERSON_LOSS_FACTOR * person_loss + group_loss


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

            group_preds = group_logits.argmax(dim=1)
            train_group_correct += (group_preds == group_labels).sum().item()
            train_group_total += group_labels.size(0)
            train_group_loss_sum += group_loss.item()

        train_person_acc = train_person_correct / train_person_total
        train_person_loss = train_person_loss_sum / len(combined_loader)
        train_group_acc = train_group_correct / train_group_total
        train_group_loss = train_group_loss_sum / len(combined_loader)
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
            "train_group_loss": train_group_loss,
            "train_group_acc": train_group_acc,
        })
        train_log.append(epoch_entry)

        with open(epoch_log_path, "w") as f:
            json.dump(train_log, f, indent=4)

        if train_group_acc > p2_best_acc:
            p2_best_acc = train_group_acc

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
        print(f"  Group   Train: loss={train_group_loss:.4f}  acc={train_group_acc:.4f}")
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
    print(f"  Group  acc: {test_results['test_group_acc']:.4f}  loss: {test_results['test_group_loss']:.4f}")
    print(
        f"  Time/sample Test: "
        f"min={test_results['test_sample_time_min_sec']:.6f}s  "
        f"mean={test_results['test_sample_time_mean_sec']:.6f}s  "
        f"max={test_results['test_sample_time_max_sec']:.6f}s  "
        f"std={test_results['test_sample_time_std_sec']:.6f}s  "
        f"total={test_results['test_sample_time_total_min']:.3f} min"
    )
    if "test_person_mAP" in test_results:
        print(f"  Person mAP (detected BBs): {test_results['test_person_mAP']:.4f}")
    print(f"{'=' * 60}\n")


