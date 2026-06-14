import os
import json
from datetime import datetime
from collections import Counter

import torch
from tqdm import tqdm
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
import numpy as np

import conf
import paths
from datahelper import DataHelper
from social_cad_dataset import SocialCADDataset
from individual_activity_recognition.individual_activity_recognition_model import IndividualActivityRecognitionModel
from conf import RESUME_RUN_ID
from conf import START_EPOCH
from conf import N_FOLDS
from conf import START_FOLD

# ============================================================
#             1. RUN MANAGEMENT + LOG DIRECTORY
# ============================================================


if RESUME_RUN_ID is not None:
    RUN_ID    = RESUME_RUN_ID
    SAVE_ROOT = os.path.join(paths.RUNS_DIR, conf.TRAIN_MODE, RUN_ID)
    assert os.path.isdir(SAVE_ROOT), f"Resume directory not found: {SAVE_ROOT}"
else:
    RUN_ID    = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    SAVE_ROOT = os.path.join(paths.RUNS_DIR, conf.TRAIN_MODE, RUN_ID)
    os.makedirs(SAVE_ROOT, exist_ok=True)

# SAVE_MODEL_EVERY  = conf.SAVE_MODEL_EVERY
SAVE_MODEL_EPOCH  = conf.SAVE_MODEL_EPOCH
ENABLE_CHECKPOINTS = conf.ENABLE_CHECKPOINTS

print("\n=== STARTING PERSON ACTIVITY RECOGNITION TRAINING (K-FOLD CV) ===")
print(f"Run ID      : {RUN_ID}")
print(f"Saving to   : {SAVE_ROOT}")
print(f"Device      : {'cuda' if torch.cuda.is_available() else 'cpu'}")
print(f"Folds       : {N_FOLDS}")
if RESUME_RUN_ID:
    print(f"Resuming    : fold {START_FOLD}, epoch {START_EPOCH}")
print("--------------------------------------------------------------\n")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
#                  2. LOAD DATASET (once)
# ============================================================
datahelper = DataHelper(paths.SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=True)

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.45]*3, std=[0.225]*3)
])

dataset        = SocialCADDataset(datahelper, mode="fixed", num_frames=16, transform=transform)
annotations_df = datahelper.annotations
print(f"Dataset loaded: {len(dataset)} clips.\n")


def collate_fn(batch):
    return {
        "sequence_id":              [b["sequence_id"] for b in batch],
        "frames":                   torch.stack([b["frames"] for b in batch]),
        "annotations":              [b["annotations"] for b in batch],
        "batch_boxes_list":         [b["annotations"]["boxes"] for b in batch],
        "batch_actions_list":       [b["annotations"]["person_actions"] for b in batch],
        "batch_group_activities_list": [b["annotations"]["group_activity"] for b in batch],
        "batch_group_ids_list": [b["annotations"]["group_ids"] for b in batch],  # <-- ADD
    }


def get_label_distribution(indices, annotations_df, label_col):
    counts = Counter()
    for idx in indices:
        counts[str(annotations_df.iloc[idx][label_col])] += 1
    return dict(counts)


def build_model():
    if conf.TRAIN_MODE == "with_context":
        m = IndividualActivityRecognitionModel(use_context=True,  predict_group=False, use_gat=False).to(device)
    elif conf.TRAIN_MODE == "without_context":
        m = IndividualActivityRecognitionModel(use_context=False, predict_group=False, use_gat=False).to(device)
    elif conf.TRAIN_MODE == "end_to_end":
        m = IndividualActivityRecognitionModel(use_context=False, predict_group=True, use_gat=False).to(device)
    elif conf.TRAIN_MODE == "with_gat":
        m = IndividualActivityRecognitionModel(use_context=True,  predict_group=False, use_gat=True).to(device)

    else:
        raise ValueError(f"Invalid train_mode: {conf.TRAIN_MODE}")
    for p in m.i3d_feature_extractor.parameters():
        p.requires_grad = False
    return m


# ============================================================
#          3. SEQUENCE-LEVEL K-FOLD SPLIT
# ============================================================
unique_sequences = annotations_df["sequence"].unique()

rng = np.random.default_rng(42)   # fixed seed — same split every run
rng.shuffle(unique_sequences)

seq_folds = np.array_split(unique_sequences, N_FOLDS)

seq_to_indices = {}
for idx in range(len(dataset)):
    seq = annotations_df.iloc[idx]["sequence"]
    seq_to_indices.setdefault(seq, []).append(idx)


# ============================================================
#                  4. CROSS-VALIDATION LOOP
# ============================================================
fold_results = []

# Load already-completed fold results so the cv_summary stays accurate
# when resuming partway through.
cv_summary_path = os.path.join(SAVE_ROOT, "cv_summary.json")
if RESUME_RUN_ID and os.path.isfile(cv_summary_path):
    with open(cv_summary_path) as f:
        existing_summary = json.load(f)
    fold_results = existing_summary.get("fold_results", [])
    # Keep only folds that completed before the resume point
    fold_results = [r for r in fold_results if r["fold"] < START_FOLD]

for fold_idx, test_seqs in enumerate(seq_folds):
    fold_num = fold_idx + 1

    # --- Resume: skip completed folds ---
    if fold_num < START_FOLD:
        print(f"Skipping fold {fold_num} (already completed).")
        continue

    print(f"\n{'='*60}")
    print(f"  FOLD {fold_num}/{N_FOLDS}")
    print(f"{'='*60}\n")

    # ---- per-fold directories ----
    fold_dir        = os.path.join(SAVE_ROOT, f"fold_{fold_num}")
    weights_dir     = os.path.join(fold_dir, "weights")
    logs_dir        = os.path.join(fold_dir, "logs")
    predictions_dir = os.path.join(logs_dir, "predictions")
    for d in [weights_dir, logs_dir, predictions_dir]:
        os.makedirs(d, exist_ok=True)

    test_seqs_set  = set(test_seqs)
    train_seqs_set = set(unique_sequences) - test_seqs_set

    train_indices, test_indices = [], []
    for seq, idxs in seq_to_indices.items():
        if seq in train_seqs_set:
            train_indices.extend(idxs)
        else:
            test_indices.extend(idxs)

    with open(os.path.join(logs_dir, "train_sequences.json"), "w") as f:
        json.dump(sorted(int(s) for s in train_seqs_set), f, indent=4)
    with open(os.path.join(logs_dir, "test_sequences.json"), "w") as f:
        json.dump(sorted(int(s) for s in test_seqs_set), f, indent=4)

    print(f"Train sequences: {len(train_seqs_set)} | clips: {len(train_indices)}")
    print(f"Test  sequences: {len(test_seqs_set)}  | clips: {len(test_indices)}\n")

    label_dist = {
        "train_person_labels": get_label_distribution(train_indices, annotations_df, "action"),
        "test_person_labels":  get_label_distribution(test_indices,  annotations_df, "action"),
    }
    with open(os.path.join(logs_dir, "label_distribution.json"), "w") as f:
        json.dump(label_dist, f, indent=4)

    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=conf.BATCH_SIZE, shuffle=True,
        num_workers=conf.NUM_WORKERS, pin_memory=conf.PIN_MEMORY,
        collate_fn=collate_fn
    )
    test_loader = DataLoader(
        Subset(dataset, test_indices),
        batch_size=conf.BATCH_SIZE, shuffle=False,
        num_workers=conf.NUM_WORKERS, pin_memory=conf.PIN_MEMORY,
        collate_fn=collate_fn
    )

    # ---- model + optimizer ----
    model          = build_model()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer      = torch.optim.Adam(trainable_params, lr=conf.LEARNING_RATE, weight_decay=conf.WEIGHT_DECAY)
    person_criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    group_criterion  = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

    # --- Resume: restore checkpoint for the resumed fold ---
    # Determine which epoch to start from and restore state if needed.
    epoch_log_path = os.path.join(logs_dir, "epoch_metrics.json")
    train_log      = []
    best_acc       = 0.0
    batch_counter  = 0
    resume_epoch   = 0  # 0-based epoch index to start from
    patience = conf.PATIENCE
    epochs_no_improve = 0

    if fold_num == START_FOLD and START_EPOCH > 1:
        ckpt_path = os.path.join(weights_dir, f"epoch_{START_EPOCH - 1:03d}.pth")
        if os.path.isfile(ckpt_path):
            print(f"  Resuming fold {fold_num} from epoch {START_EPOCH} (loading {ckpt_path})")
            ckpt = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            best_acc      = ckpt.get("best_acc", 0.0)
            batch_counter = ckpt.get("batch_counter", 0)
            epochs_no_improve = ckpt.get("epochs_no_improve", 0)
            resume_epoch  = START_EPOCH - 1  # epochs [0, resume_epoch) are skipped
            # Restore existing epoch log so we don't overwrite completed entries
            if os.path.isfile(epoch_log_path):
                with open(epoch_log_path) as f:
                    train_log = json.load(f)
                train_log = [e for e in train_log if e["epoch"] < START_EPOCH]
        else:
            print(f"  WARNING: checkpoint {ckpt_path} not found. Starting fold {fold_num} from epoch 1.")

    experiment_config = {
        "run_id":         RUN_ID,
        "fold":           fold_num,
        "n_folds":        N_FOLDS,
        "train_mode":     conf.TRAIN_MODE,
        "num_epochs":     conf.NUM_EPOCHS,
        "batch_size":     conf.BATCH_SIZE,
        "learning_rate":  conf.LEARNING_RATE,
        "weight_decay":   conf.WEIGHT_DECAY,
        "optimizer":      "Adam",
        "label_smoothing": 0.05,
        "timestamp":      datetime.now().isoformat(),
        "resumed_from_epoch": resume_epoch if fold_num == START_FOLD else 0,
    }
    with open(os.path.join(logs_dir, "experiment_config.json"), "w") as f:
        json.dump(experiment_config, f, indent=4)


    # ---- epoch loop ----
    for epoch in range(resume_epoch, conf.NUM_EPOCHS):

        # --- TRAIN ---
        model.train()
        train_person_correct = train_person_total = 0
        train_person_loss_sum = 0.0
        train_group_correct = train_group_total = 0
        train_group_loss_sum = 0.0

        for batch in tqdm(train_loader, desc=f"Fold {fold_num} | Epoch {epoch+1}"):
            batch_counter += 1

            frames        = batch["frames"].to(device)
            boxes         = [b.to(device) for b in batch["batch_boxes_list"]]
            person_labels = torch.cat([a.to(device) for a in batch["batch_actions_list"]], 0) - 1
            group_labels  = torch.stack([g[0].to(device) for g in batch["batch_group_activities_list"]]) - 1

            group_ids = torch.cat([g.to(device) for g in batch["batch_group_ids_list"]], 0)

            person_logits, group_logits = model(frames, boxes, group_ids=group_ids)
            person_loss = person_criterion(person_logits, person_labels)

            if conf.TRAIN_MODE == "end_to_end":
                group_loss = group_criterion(group_logits, group_labels)
                loss = conf.PERSON_LOSS_FACTOR * person_loss + group_loss
            else:
                loss = person_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            person_preds = person_logits.argmax(dim=1)
            train_person_correct  += (person_preds == person_labels).sum().item()
            train_person_total    += person_labels.size(0)
            train_person_loss_sum += person_loss.item()

            if conf.TRAIN_MODE == "end_to_end":
                group_preds = group_logits.argmax(dim=1)
                train_group_correct  += (group_preds == group_labels).sum().item()
                train_group_total    += group_labels.size(0)
                train_group_loss_sum += group_loss.item()

            # if ENABLE_CHECKPOINTS and batch_counter % SAVE_MODEL_EVERY == 0:
            #     torch.save({
            #         "model":             model.state_dict(),
            #         "optimizer":         optimizer.state_dict(),
            #         "epoch":             epoch,
            #         "fold":              fold_num,
            #         "batch_counter":     batch_counter,
            #         "best_acc":          best_acc,
            #         "experiment_config": experiment_config,
            #         "epochs_no_improve": epochs_no_improve,
            #     }, os.path.join(weights_dir, f"batch_{batch_counter}.pth"))

        train_person_acc  = train_person_correct / train_person_total
        train_person_loss = train_person_loss_sum / len(train_loader)
        if conf.TRAIN_MODE == "end_to_end":
            train_group_acc  = train_group_correct / train_group_total
            train_group_loss = train_group_loss_sum / len(train_loader)

        # --- TEST ---
        model.eval()
        test_person_correct = test_person_total = 0
        test_person_loss_sum = 0.0
        test_group_correct = test_group_total = 0
        test_group_loss_sum = 0.0
        all_person_preds, all_person_labels = [], []
        all_group_preds,  all_group_labels  = [], []

        with torch.no_grad():
            for batch in test_loader:
                frames        = batch["frames"].to(device)
                boxes         = [b.to(device) for b in batch["batch_boxes_list"]]
                person_labels = torch.cat([a.to(device) for a in batch["batch_actions_list"]], 0) - 1
                group_labels  = torch.stack([g[0].to(device) for g in batch["batch_group_activities_list"]]) - 1
                group_ids = torch.cat([g.to(device) for g in batch["batch_group_ids_list"]], 0)

                person_logits, group_logits = model(frames, boxes, group_ids=group_ids)

                person_loss = person_criterion(person_logits, person_labels)
                test_person_loss_sum += person_loss.item()

                person_preds = person_logits.argmax(dim=1)
                test_person_correct += (person_preds == person_labels).sum().item()
                test_person_total   += person_labels.size(0)
                all_person_preds.append(person_preds.cpu().numpy())
                all_person_labels.append(person_labels.cpu().numpy())

                if conf.TRAIN_MODE == "end_to_end":
                    group_loss = group_criterion(group_logits, group_labels)
                    test_group_loss_sum += group_loss.item()
                    group_preds = group_logits.argmax(dim=1)
                    test_group_correct += (group_preds == group_labels).sum().item()
                    test_group_total   += group_labels.size(0)
                    all_group_preds.append(group_preds.cpu().numpy())
                    all_group_labels.append(group_labels.cpu().numpy())

        np.savez(
            os.path.join(predictions_dir, f"epoch_{epoch+1:03d}.npz"),
            person_preds=np.concatenate(all_person_preds),
            person_labels=np.concatenate(all_person_labels),
            **({"group_preds":  np.concatenate(all_group_preds),
                "group_labels": np.concatenate(all_group_labels)}
               if conf.TRAIN_MODE == "end_to_end" else {})
        )

        test_person_acc  = test_person_correct / test_person_total
        test_person_loss = test_person_loss_sum / len(test_loader)
        if conf.TRAIN_MODE == "end_to_end":
            test_group_acc  = test_group_correct / test_group_total
            test_group_loss = test_group_loss_sum / len(test_loader)

        epoch_entry = {
            "epoch":            epoch + 1,
            "train_person_loss": train_person_loss,
            "train_person_acc":  train_person_acc,
            "test_person_loss":  test_person_loss,
            "test_person_acc":   test_person_acc,
        }
        if conf.TRAIN_MODE == "end_to_end":
            epoch_entry.update({
                "train_group_loss": train_group_loss,
                "train_group_acc":  train_group_acc,
                "test_group_loss":  test_group_loss,
                "test_group_acc":   test_group_acc,
            })
        train_log.append(epoch_entry)

        with open(epoch_log_path, "w") as f:
            json.dump(train_log, f, indent=4)

        has_improved = False
        if test_person_acc > best_acc:
            has_improved = True
            epochs_no_improve = 0
            best_acc = test_person_acc
            torch.save({
                "model":             model.state_dict(),
                "optimizer":         optimizer.state_dict(),
                "epoch":             epoch,
                "fold":              fold_num,
                "batch_counter":     batch_counter,
                "best_acc":          best_acc,
                "experiment_config": experiment_config,
                "epochs_no_improve": epochs_no_improve,
            }, os.path.join(weights_dir, "best_model.pth"))
            print(f"  [Fold {fold_num}] Best model saved (acc={best_acc:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

        if SAVE_MODEL_EPOCH:
            torch.save({
                "model":             model.state_dict(),
                "optimizer":         optimizer.state_dict(),
                "epoch":             epoch,
                "fold":              fold_num,
                "batch_counter":     batch_counter,
                "best_acc":          best_acc,
                "experiment_config": experiment_config,
                "epochs_no_improve": epochs_no_improve,
            }, os.path.join(weights_dir, f"epoch_{epoch+1:03d}.pth"))

        print(f"\nFold {fold_num} | Epoch {epoch+1}/{conf.NUM_EPOCHS}")
        print(f"  Person  Train: loss={train_person_loss:.4f}  acc={train_person_acc:.4f}")
        print(f"  Person  Test:  loss={test_person_loss:.4f}  acc={test_person_acc:.4f}")
        if conf.TRAIN_MODE == "end_to_end":
            print(f"  Group   Train: loss={train_group_loss:.4f}  acc={train_group_acc:.4f}")
            print(f"  Group   Test:  loss={test_group_loss:.4f}  acc={test_group_acc:.4f}")
        print("--------------------------------------------------------------")

        if not has_improved:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

    fold_results.append({
        "fold":           fold_num,
        "best_acc":       best_acc,
        "test_sequences": sorted(int(s) for s in test_seqs_set),
    })
    print(f"\n[Fold {fold_num}] Finished. Best acc: {best_acc:.4f}")

    # Write cv_summary after each fold so partial results are always on disk
    accs = [r["best_acc"] for r in fold_results]
    cv_summary = {
        "run_id":       RUN_ID,
        "n_folds":      N_FOLDS,
        "fold_results": fold_results,
        "mean_acc":     float(np.mean(accs)),
        "std_acc":      float(np.std(accs)),
        "complete":     len(fold_results) == N_FOLDS,
    }
    with open(cv_summary_path, "w") as f:
        json.dump(cv_summary, f, indent=4)


# ============================================================
#               5. FINAL CV SUMMARY
# ============================================================
accs = [r["best_acc"] for r in fold_results]
print(f"\n{'='*60}")
print(f"  CROSS-VALIDATION COMPLETE")
print(f"  Mean acc: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
for r in fold_results:
    print(f"  Fold {r['fold']}: {r['best_acc']:.4f}")
print(f"{'='*60}\n")
