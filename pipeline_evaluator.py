# evaluate_cv.py
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
)

import paths
import conf

# ── CONFIG ────────────────────────────────────────────────────────────────────
RUN_ID     = "2026-06-15_12-30-52"   # e.g. "2026-06-18_10-00-00"
SAVE_ROOT  = os.path.join(paths.RUNS_DIR, conf.TRAIN_MODE, RUN_ID)
N_FOLDS    = conf.N_FOLDS

# Label names — adjust to your actual class names
PERSON_LABEL_NAMES = [
    "Crossing", "Waiting", "Queueing", "Walking", "Talking",
    # ... your actual person action classes
]
GROUP_LABEL_NAMES = [
    "Crossing", "Waiting", "Queueing", "Walking", "Talking",
    # ... your actual group activity classes
]
# ──────────────────────────────────────────────────────────────────────────────


def load_best_epoch_preds(fold_dir: str, mode: str):
    """
    Reads epoch_metrics.json to find the best epoch by test_person_acc,
    then loads the corresponding .npz prediction file.
    Returns (person_preds, person_labels, group_preds, group_labels).
    group_* are None when mode != 'end_to_end'.
    """
    epoch_log_path = os.path.join(fold_dir, "logs", "epoch_metrics.json")
    with open(epoch_log_path) as f:
        epoch_log = json.load(f)

    best_entry = max(epoch_log, key=lambda e: e["test_person_acc"])
    best_epoch = best_entry["epoch"]

    npz_path = os.path.join(
        fold_dir, "logs", "predictions", f"epoch_{best_epoch:03d}.npz"
    )
    data = np.load(npz_path)

    person_preds  = data["person_preds"]
    person_labels = data["person_labels"]

    group_preds  = data["group_preds"]  if mode == "end_to_end" else None
    group_labels = data["group_labels"] if mode == "end_to_end" else None

    return person_preds, person_labels, group_preds, group_labels, best_epoch


def compute_and_save_metrics(
    all_preds:  np.ndarray,
    all_labels: np.ndarray,
    label_names: list,
    output_dir:  str,
    prefix:      str,
    fold_label:  str = "",
):
    """Compute classification report + confusion matrix and save to output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    all_class_indices = list(range(len(label_names)))

    # ── Per-class precision / recall / F1 ────────────────────────────────────
    report = classification_report(
        all_labels, all_preds,
        labels=all_class_indices,
        target_names=label_names,
        digits=4,
        output_dict=True,
        zero_division=0,
    )
    report_txt = classification_report(
        all_labels, all_preds,
        labels=all_class_indices,
        target_names=label_names,
        digits=4,
        zero_division=0,
    )

    report_path = os.path.join(output_dir, f"{prefix}_classification_report{fold_label}.txt")
    with open(report_path, "w") as f:
        f.write(report_txt)

    report_json_path = os.path.join(output_dir, f"{prefix}_classification_report{fold_label}.json")
    with open(report_json_path, "w") as f:
        json.dump(report, f, indent=4)

    # ── Confusion matrix ─────────────────────────────────────────────────────
    cm = confusion_matrix(all_labels, all_preds, labels=all_class_indices)

    # Raw counts
    fig, ax = plt.subplots(figsize=(max(6, len(label_names)), max(5, len(label_names) - 1)))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
    disp.plot(ax=ax, xticks_rotation=45, colorbar=True)
    ax.set_title(f"Confusion Matrix — {prefix}{fold_label} (counts)")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_confusion_matrix{fold_label}.png"), dpi=150)
    plt.close(fig)

    # Row-normalised (recall per class on diagonal)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(max(6, len(label_names)), max(5, len(label_names) - 1)))
    disp_norm = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=label_names)
    disp_norm.plot(ax=ax, xticks_rotation=45, colorbar=True)
    ax.set_title(f"Confusion Matrix — {prefix}{fold_label} (normalised)")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_confusion_matrix_norm{fold_label}.png"), dpi=150)
    plt.close(fig)

    # Save raw cm as npy for later
    np.save(os.path.join(output_dir, f"{prefix}_cm{fold_label}.npy"), cm)

    print(f"  [{prefix}{fold_label}] acc={report['accuracy']:.4f}  "
          f"macro-F1={report['macro avg']['f1-score']:.4f}  "
          f"weighted-F1={report['weighted avg']['f1-score']:.4f}")

    return report, cm


# ── MAIN ──────────────────────────────────────────────────────────────────────
all_person_preds_pooled,  all_person_labels_pooled  = [], []
all_group_preds_pooled,   all_group_labels_pooled   = [], []

per_fold_person_metrics = []
per_fold_group_metrics  = []

eval_root = os.path.join(SAVE_ROOT, "evaluation")
os.makedirs(eval_root, exist_ok=True)

for fold_idx in range(N_FOLDS):
    fold_num = fold_idx + 1
    fold_dir = os.path.join(SAVE_ROOT, f"fold_{fold_num}")

    if not os.path.isdir(fold_dir):
        print(f"Fold {fold_num} directory not found, skipping.")
        continue

    print(f"\n── Fold {fold_num}/{N_FOLDS} ──")

    person_preds, person_labels, group_preds, group_labels, best_epoch = \
        load_best_epoch_preds(fold_dir, conf.TRAIN_MODE)

    print(f"  Best epoch: {best_epoch}")

    fold_output_dir = os.path.join(eval_root, f"fold_{fold_num}")

    # Per-fold metrics
    p_report, p_cm = compute_and_save_metrics(
        person_preds, person_labels,
        PERSON_LABEL_NAMES, fold_output_dir,
        prefix="person", fold_label=f"_fold{fold_num}",
    )
    per_fold_person_metrics.append(p_report)

    all_person_preds_pooled.append(person_preds)
    all_person_labels_pooled.append(person_labels)

    if conf.TRAIN_MODE == "end_to_end":
        g_report, g_cm = compute_and_save_metrics(
            group_preds, group_labels,
            GROUP_LABEL_NAMES, fold_output_dir,
            prefix="group", fold_label=f"_fold{fold_num}",
        )
        per_fold_group_metrics.append(g_report)
        all_group_preds_pooled.append(group_preds)
        all_group_labels_pooled.append(group_labels)


# ── Pooled evaluation (all folds concatenated) ────────────────────────────────
print("\n── Pooled (all folds) ──")
pooled_person_preds  = np.concatenate(all_person_preds_pooled)
pooled_person_labels = np.concatenate(all_person_labels_pooled)

pooled_output_dir = os.path.join(eval_root, "pooled")
compute_and_save_metrics(
    pooled_person_preds, pooled_person_labels,
    PERSON_LABEL_NAMES, pooled_output_dir,
    prefix="person", fold_label="_pooled",
)

if conf.TRAIN_MODE == "end_to_end":
    pooled_group_preds  = np.concatenate(all_group_preds_pooled)
    pooled_group_labels = np.concatenate(all_group_labels_pooled)
    compute_and_save_metrics(
        pooled_group_preds, pooled_group_labels,
        GROUP_LABEL_NAMES, pooled_output_dir,
        prefix="group", fold_label="_pooled",
    )


# ── Averaged per-fold metrics ──────────────────────────────────────────────────
# For each class, average precision/recall/f1 across folds
def average_fold_reports(reports: list, label_names: list) -> dict:
    averaged = {}
    keys = label_names + ["macro avg", "weighted avg"]
    for key in keys:
        if key not in reports[0]:
            continue
        averaged[key] = {
            metric: float(np.mean([r[key][metric] for r in reports]))
            for metric in ["precision", "recall", "f1-score", "support"]
        }
    averaged["accuracy"] = float(np.mean([r["accuracy"] for r in reports]))
    return averaged


avg_person = average_fold_reports(per_fold_person_metrics, PERSON_LABEL_NAMES)
avg_path   = os.path.join(eval_root, "person_averaged_across_folds.json")
with open(avg_path, "w") as f:
    json.dump(avg_person, f, indent=4)

print("\n── Averaged across folds (person) ──")
print(f"  accuracy={avg_person['accuracy']:.4f}  "
      f"macro-F1={avg_person['macro avg']['f1-score']:.4f}  "
      f"weighted-F1={avg_person['weighted avg']['f1-score']:.4f}")

if conf.TRAIN_MODE == "end_to_end":
    avg_group = average_fold_reports(per_fold_group_metrics, GROUP_LABEL_NAMES)
    avg_group_path = os.path.join(eval_root, "group_averaged_across_folds.json")
    with open(avg_group_path, "w") as f:
        json.dump(avg_group, f, indent=4)
    print(f"\n── Averaged across folds (group) ──")
    print(f"  accuracy={avg_group['accuracy']:.4f}  "
          f"macro-F1={avg_group['macro avg']['f1-score']:.4f}  "
          f"weighted-F1={avg_group['weighted avg']['f1-score']:.4f}")

print(f"\nAll evaluation outputs saved to: {eval_root}")
