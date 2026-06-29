import os
import json

import torch
from tqdm import tqdm
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
import numpy as np
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import pandas as pd
from sklearn.cluster import DBSCAN

import conf
import paths
from social_cad_datahelper import SocialCADDataHelper
from social_cad_dataset import SocialCADDataset
from individual_activity_recognition.individual_activity_recognition_model import IndividualActivityRecognitionModel

# ============================================================
#                    CONFIGURATION
# ============================================================

# Specify the run to test
TEST_RUN_ID = "2026-06-15_12-30-52"
SAVE_ROOT = os.path.join(paths.RUNS_DIR, conf.MODEL_ARCHITECTURE, TEST_RUN_ID)

assert os.path.isdir(SAVE_ROOT), f"Run directory not found: {SAVE_ROOT}"

# Create test results directory
TEST_RESULTS_DIR = os.path.join(SAVE_ROOT, "test_results")
os.makedirs(TEST_RESULTS_DIR, exist_ok=True)

print("\n=== TESTING PERSON ACTIVITY RECOGNITION (K-FOLD CV) ===")
print(f"Run ID      : {TEST_RUN_ID}")
print(f"Loading from: {SAVE_ROOT}")
print(f"Results to  : {TEST_RESULTS_DIR}")
print(f"Device      : {'cuda' if torch.cuda.is_available() else 'cpu'}")
print("--------------------------------------------------------------\n")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
#          ZONE-BASED DBSCAN GROUP ID GENERATION
# ============================================================

def zone_based_dbscan(frame_df, ratio=1.2, fallback_zones=2):
    """
    Runs the Zone-Based DBSCAN algorithm on a single frame's data.
    Assumes coordinates are already scaled to pixel values.
    """
    data = frame_df.copy()

    # Ensure we have pixel coordinates
    data["foot_y"] = data["y2"]  # y2 is already scaled to pixel value
    data["width"] = data["x2"] - data["x1"]  # x2, x1 are already scaled to pixel values
    data["cx"] = (data["x1"] + data["x2"]) / 2
    data["cy"] = (data["y1"] + data["y2"]) / 2

    # Sort by foot location (ONLY within the frame)
    data = data.sort_values("foot_y")

    y = data["foot_y"].values
    w = data["width"].values

    # ---- Zone Detection ----
    dividers = []

    # This loop needs at least 2 points to run. Handle single point case.
    if len(y) > 1:
        for i in range(len(y) - 1):
            gap = y[i + 1] - y[i]
            # Calculate threshold based on average width of adjacent pedestrians
            avg_adjacent_width = (w[i] + w[i + 1]) / 2
            threshold = 0.5 * avg_adjacent_width

            if gap > threshold:
                # Store the mid-point between the two y-coordinates as a divider
                dividers.append((y[i] + y[i + 1]) / 2)

        # Fallback zones if too few dividers are detected (and we have more than 1 person)
        if len(dividers) < 2 and len(y) > 1:
            y_min, y_max = y.min(), y.max()
            # Create fallback zones evenly spaced
            dividers = list(np.linspace(y_min, y_max, fallback_zones + 1)[1:-1])

    # Assign zones
    zones = np.zeros(len(data), dtype=int)
    for i, d in enumerate(dividers):
        # Pedestrians with foot_y greater than the divider are in the next zone
        zones[y > d] = i + 1

    data["zone"] = zones

    # ---- DBSCAN per zone ----
    labels = np.full(len(data), -1)  # Initialize labels with -1 (noise)
    label_offset = 0

    for z in sorted(data["zone"].unique()):
        zone_mask = data["zone"] == z
        zone_data = data[zone_mask]

        if len(zone_data) == 0:
            continue

        # Calculate epsilon for this zone: average width * ratio
        avg_width = zone_data["width"].mean()
        eps = avg_width * ratio

        # Use center coordinates for clustering
        points = zone_data[["cx", "cy"]].values

        # Run DBSCAN with min_samples=1 as per paper
        clustering = DBSCAN(eps=eps, min_samples=1).fit(points)
        zone_labels = clustering.labels_ + label_offset

        labels[zone_mask] = zone_labels
        # Update offset for the next zone's labels
        label_offset = labels.max() + 1 if labels.max() != -1 else label_offset

    # Map labels back to original index
    result = pd.Series(labels, index=data.index)
    return result.reindex(frame_df.index)


def run_zone_clustering(df, ratio=1.2):
    """
    Processes the entire DataFrame, applying zone-based DBSCAN per sequence/frame.
    Handles coordinate rescaling.
    Only regenerates group_id, preserves all other columns.
    """
    df = df.copy()

    # --- Data Preparation ---
    # Save original columns to restore them later
    original_columns = df.columns.tolist()

    # Ensure required columns exist
    required_cols = ["sequence", "frame", "x1", "y1", "x2", "y2", "img_width", "img_height"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Reset group_id (will be filled by the function)
    df["group_id"] = -1

    # Create working columns for pixel coordinates (don't overwrite originals)
    df["_x1_px"] = df["x1"] / 100.0 * df["img_width"]
    df["_y1_px"] = df["y1"] / 100.0 * df["img_height"]
    df["_x2_px"] = df["x2"] / 100.0 * df["img_width"]
    df["_y2_px"] = df["y2"] / 100.0 * df["img_height"]

    # --- Clustering ---
    # Apply the clustering function to each frame
    for (seq, frame), frame_df in df.groupby(["sequence", "frame"]):
        # Create a temporary dataframe with pixel coordinates for clustering
        temp_df = frame_df.copy()
        temp_df["x1"] = temp_df["_x1_px"]
        temp_df["y1"] = temp_df["_y1_px"]
        temp_df["x2"] = temp_df["_x2_px"]
        temp_df["y2"] = temp_df["_y2_px"]

        labels = zone_based_dbscan(temp_df, ratio=ratio)
        df.loc[frame_df.index, "group_id"] = labels.values

    # Drop temporary pixel coordinate columns
    df = df.drop(columns=["_x1_px", "_y1_px", "_x2_px", "_y2_px"])

    # Ensure we return columns in original order
    return df[original_columns]


# ============================================================
#     LOAD DATASET & GENERATE NEW GROUP IDs
# ============================================================
datahelper = SocialCADDataHelper(paths.CAD_SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=True)
original_annotations = datahelper.annotations.copy()

print("Generating new group IDs using Zone-Based DBSCAN...")
modified_annotations = run_zone_clustering(original_annotations, ratio=1.2)

# Save modified annotations
modified_annotations_path = os.path.join(TEST_RESULTS_DIR, "modified_annotations.csv")
modified_annotations.to_csv(modified_annotations_path, index=False)
print(f"Modified annotations saved to: {modified_annotations_path}\n")

# Update datahelper with modified annotations
datahelper.annotations = modified_annotations

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.45]*3, std=[0.225]*3)
])

dataset = SocialCADDataset(datahelper, num_frames=16, transform=transform)
print(f"Dataset loaded: {len(dataset)} clips with modified group IDs.\n")


def collate_fn(batch):
    return {
        "sequence_id": [b["sequence_id"] for b in batch],
        "frames": torch.stack([b["frames"] for b in batch]),
        "annotations": [b["annotations"] for b in batch],
        "batch_boxes_list": [b["annotations"]["boxes"] for b in batch],
        "batch_actions_list": [b["annotations"]["person_actions"] for b in batch],
        "batch_group_activities_list": [b["annotations"]["group_activity"] for b in batch],
        "batch_group_ids_list": [b["annotations"]["group_ids"] for b in batch],
    }


def build_model():
    if conf.MODEL_ARCHITECTURE == "with_context":
        m = IndividualActivityRecognitionModel(use_context=True, predict_group=False, use_gat=False).to(device)
    elif conf.MODEL_ARCHITECTURE == "without_context":
        m = IndividualActivityRecognitionModel(use_context=False, predict_group=False, use_gat=False).to(device)
    elif conf.MODEL_ARCHITECTURE == "end_to_end":
        m = IndividualActivityRecognitionModel(use_context=False, predict_group=True, use_gat=False).to(device)
    elif conf.MODEL_ARCHITECTURE == "with_gat":
        m = IndividualActivityRecognitionModel(use_context=True, predict_group=False, use_gat=True).to(device)
    else:
        raise ValueError(f"Invalid train_mode: {conf.MODEL_ARCHITECTURE}")
    return m


# ============================================================
#          RECONSTRUCT K-FOLD SPLITS (same as training)
# ============================================================
# Use the MODIFIED annotations to get sequences
annotations_df = modified_annotations
unique_sequences = annotations_df["sequence"].unique()

rng = np.random.default_rng(42)  # same seed as training
rng.shuffle(unique_sequences)

seq_folds = np.array_split(unique_sequences, conf.N_FOLDS)

# Build mapping from sequence to dataset indices
# We need to iterate through the dataset to get the sequence IDs
print("Building sequence-to-index mapping...")
seq_to_indices = {}
for idx in range(len(dataset)):
    # Get the sequence from the annotations dataframe using the dataset's internal index
    seq = annotations_df.iloc[idx]["sequence"]
    seq_to_indices.setdefault(seq, []).append(idx)

print(f"Mapped {len(seq_to_indices)} sequences to dataset indices")
print(f"Sample sequences: {sorted(list(seq_to_indices.keys()))[:5]}\n")

# ============================================================
#               CROSS-VALIDATION TEST LOOP
# ============================================================
fold_test_results = []

for fold_idx, test_seqs in enumerate(seq_folds):
    fold_num = fold_idx + 1

    print(f"\n{'='*60}")
    print(f"  TESTING FOLD {fold_num}/{conf.N_FOLDS}")
    print(f"{'='*60}\n")

    fold_dir = os.path.join(SAVE_ROOT, f"fold_{fold_num}")
    weights_dir = os.path.join(fold_dir, "weights")
    best_model_path = os.path.join(weights_dir, "best_model.pth")

    if not os.path.isfile(best_model_path):
        print(f"  WARNING: best_model.pth not found in {weights_dir}. Skipping fold {fold_num}.")
        continue

    # Build test indices from the sequences in this fold
    test_indices = []
    for seq in test_seqs:
        if seq in seq_to_indices:
            test_indices.extend(seq_to_indices[seq])

    if len(test_indices) == 0:
        print(f"  WARNING: No test indices found for fold {fold_num}. Skipping.")
        print(f"  Test sequences in fold: {sorted(test_seqs)}")
        print(f"  Available sequences in dataset: {sorted(list(seq_to_indices.keys()))}")
        continue

    print(f"Test sequences: {len(test_seqs)} | clips: {len(test_indices)}")

    test_loader = DataLoader(
        Subset(dataset, test_indices),
        batch_size=conf.BATCH_SIZE,
        shuffle=False,
        num_workers=conf.NUM_WORKERS,
        pin_memory=conf.PIN_MEMORY,
        collate_fn=collate_fn
    )

    # Load model
    model = build_model()
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    print(f"Loaded best model from epoch {checkpoint['epoch'] + 1} (acc={checkpoint['best_acc']:.4f})")

    # Test
    person_criterion = torch.nn.CrossEntropyLoss()
    group_criterion = torch.nn.CrossEntropyLoss()

    test_person_correct = test_person_total = 0
    test_person_loss_sum = 0.0
    test_group_correct = test_group_total = 0
    test_group_loss_sum = 0.0

    all_person_preds, all_person_labels = [], []
    all_group_preds, all_group_labels = [], []
    all_sequence_ids = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"Testing Fold {fold_num}"):
            frames = batch["frames"].to(device)
            boxes = [b.to(device) for b in batch["batch_boxes_list"]]
            person_labels = torch.cat([a.to(device) for a in batch["batch_actions_list"]], 0) - 1
            group_labels = torch.stack([g[0].to(device) for g in batch["batch_group_activities_list"]]) - 1
            group_ids = torch.cat([g.to(device) for g in batch["batch_group_ids_list"]], 0)

            person_logits, group_logits = model(frames, boxes, group_ids=group_ids)

            person_loss = person_criterion(person_logits, person_labels)
            test_person_loss_sum += person_loss.item()

            person_preds = person_logits.argmax(dim=1)
            test_person_correct += (person_preds == person_labels).sum().item()
            test_person_total += person_labels.size(0)

            all_person_preds.append(person_preds.cpu().numpy())
            all_person_labels.append(person_labels.cpu().numpy())
            all_sequence_ids.extend(batch["sequence_id"])

            if conf.MODEL_ARCHITECTURE == "end_to_end":
                group_loss = group_criterion(group_logits, group_labels)
                test_group_loss_sum += group_loss.item()

                group_preds = group_logits.argmax(dim=1)
                test_group_correct += (group_preds == group_labels).sum().item()
                test_group_total += group_labels.size(0)

                all_group_preds.append(group_preds.cpu().numpy())
                all_group_labels.append(group_labels.cpu().numpy())

    all_person_preds = np.concatenate(all_person_preds)
    all_person_labels = np.concatenate(all_person_labels)

    test_person_acc = test_person_correct / test_person_total
    test_person_loss = test_person_loss_sum / len(test_loader)
    test_person_f1 = f1_score(all_person_labels, all_person_preds, average='weighted')

    fold_result = {
        "fold": fold_num,
        "test_sequences": sorted(int(s) for s in test_seqs),
        "person_accuracy": test_person_acc,
        "person_f1_weighted": test_person_f1,
        "person_loss": test_person_loss,
    }

    # Save predictions
    fold_test_dir = os.path.join(TEST_RESULTS_DIR, f"fold_{fold_num}")
    os.makedirs(fold_test_dir, exist_ok=True)

    np.savez(
        os.path.join(fold_test_dir, "predictions.npz"),
        person_preds=all_person_preds,
        person_labels=all_person_labels,
        sequence_ids=all_sequence_ids,
        **({"group_preds": np.concatenate(all_group_preds),
            "group_labels": np.concatenate(all_group_labels)}
           if conf.MODEL_ARCHITECTURE == "end_to_end" else {})
    )

    # Classification report
    person_report = classification_report(
        all_person_labels, all_person_preds,
        output_dict=True,
        zero_division=0
    )
    with open(os.path.join(fold_test_dir, "person_classification_report.json"), "w") as f:
        json.dump(person_report, f, indent=4)

    # Confusion matrix
    person_cm = confusion_matrix(all_person_labels, all_person_preds)
    np.save(os.path.join(fold_test_dir, "person_confusion_matrix.npy"), person_cm)

    print(f"\nFold {fold_num} Test Results:")
    print(f"  Person Accuracy:  {test_person_acc:.4f}")
    print(f"  Person F1 (weighted): {test_person_f1:.4f}")
    print(f"  Person Loss:      {test_person_loss:.4f}")

    if conf.MODEL_ARCHITECTURE == "end_to_end":
        all_group_preds = np.concatenate(all_group_preds)
        all_group_labels = np.concatenate(all_group_labels)

        test_group_acc = test_group_correct / test_group_total
        test_group_loss = test_group_loss_sum / len(test_loader)
        test_group_f1 = f1_score(all_group_labels, all_group_preds, average='weighted')

        fold_result.update({
            "group_accuracy": test_group_acc,
            "group_f1_weighted": test_group_f1,
            "group_loss": test_group_loss,
        })

        group_report = classification_report(
            all_group_labels, all_group_preds,
            output_dict=True,
            zero_division=0
        )
        with open(os.path.join(fold_test_dir, "group_classification_report.json"), "w") as f:
            json.dump(group_report, f, indent=4)

        group_cm = confusion_matrix(all_group_labels, all_group_preds)
        np.save(os.path.join(fold_test_dir, "group_confusion_matrix.npy"), group_cm)

        print(f"  Group Accuracy:   {test_group_acc:.4f}")
        print(f"  Group F1 (weighted): {test_group_f1:.4f}")
        print(f"  Group Loss:       {test_group_loss:.4f}")

    print("--------------------------------------------------------------")

    fold_test_results.append(fold_result)

    # Save fold result
    with open(os.path.join(fold_test_dir, "fold_test_summary.json"), "w") as f:
        json.dump(fold_result, f, indent=4)


# ============================================================
#                  FINAL TEST SUMMARY
# ============================================================
if len(fold_test_results) == 0:
    print("\nERROR: No folds were successfully tested. Check the warnings above.")
    exit(1)

person_accs = [r["person_accuracy"] for r in fold_test_results]
person_f1s = [r["person_f1_weighted"] for r in fold_test_results]

test_summary = {
    "run_id": TEST_RUN_ID,
    "n_folds": conf.N_FOLDS,
    "fold_results": fold_test_results,
    "person_mean_acc": float(np.mean(person_accs)),
    "person_std_acc": float(np.std(person_accs)),
    "person_mean_f1": float(np.mean(person_f1s)),
    "person_std_f1": float(np.std(person_f1s)),
}

if conf.MODEL_ARCHITECTURE == "end_to_end":
    group_accs = [r["group_accuracy"] for r in fold_test_results]
    group_f1s = [r["group_f1_weighted"] for r in fold_test_results]
    test_summary.update({
        "group_mean_acc": float(np.mean(group_accs)),
        "group_std_acc": float(np.std(group_accs)),
        "group_mean_f1": float(np.mean(group_f1s)),
        "group_std_f1": float(np.std(group_f1s)),
    })

with open(os.path.join(TEST_RESULTS_DIR, "test_summary.json"), "w") as f:
    json.dump(test_summary, f, indent=4)

print(f"\n{'='*60}")
print(f"  TEST COMPLETE")
print(f"  Person Mean Accuracy: {np.mean(person_accs):.4f} ± {np.std(person_accs):.4f}")
print(f"  Person Mean F1 (weighted): {np.mean(person_f1s):.4f} ± {np.std(person_f1s):.4f}")
if conf.MODEL_ARCHITECTURE == "end_to_end":
    print(f"  Group Mean Accuracy: {np.mean(group_accs):.4f} ± {np.std(group_accs):.4f}")
    print(f"  Group Mean F1 (weighted): {np.mean(group_f1s):.4f} ± {np.std(group_f1s):.4f}")
for r in fold_test_results:
    print(f"  Fold {r['fold']}: Acc={r['person_accuracy']:.4f}, F1={r['person_f1_weighted']:.4f}")
print(f"\nResults saved to: {TEST_RESULTS_DIR}")
print(f"Modified annotations saved to: {modified_annotations_path}")
print(f"{'='*60}\n")
