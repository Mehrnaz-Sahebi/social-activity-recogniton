import os
import json
from datetime import datetime
from collections import Counter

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
from individual_activity_recognition.individual_activity_recognition_model import IndividualActivityRecognitionModel
from conf import RESUME_RUN_ID
from conf import START_EPOCH
from volleyball_datahepler import VolleyballDataHelper
from volleyball_dataset import VolleyballDataset

#nothing is wrong in this section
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

# nothing is wrong in this section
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

# the logic is correct but i would appreciate if you have recommendation for cleaning
# pay attention that if the run_mode is "train" only training the model should happen (using train and validation splits) and when it is set to "test" only test should happen
# train is ofcourse only done with gt bounding boxes but test can be done with both gt and detedcted bounding boxes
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
                                                  csv_name="detected_social_cad_annotations.csv", reload=False)
        dataset = SocialCADDataset(datahelper, num_frames=conf.CAD_NUM_FRAMES_PER_CLIP, transform=transform)
    elif conf.DATASET == "volleyball" and conf.BOUNDING_BOXES == "ground_truth":
        datahelper = VolleyballDataHelper(paths.VOLLEYBALL_SEQUENCES_DIR, paths.VOLLEYBALL_ANNOTATIONS_DIR,
                                          csv_name="volleyball_annotations.csv", reload=True)
        dataset = VolleyballDataset(datahelper, num_frames=conf.VOLLEYBALL_NUM_FRAMES_PER_CLIP, transform=transform)
    elif conf.DATASET == "volleyball" and conf.BOUNDING_BOXES == "detected":
        datahelper = VolleyballDataHelper(paths.VOLLEYBALL_SEQUENCES_DIR, paths.VOLLEYBALL_ANNOTATIONS_DIR,
                                                   csv_name="detected_volleyball_annotations.csv", reload=False)
        dataset = VolleyballDataset(datahelper, num_frames=conf.VOLLEYBALL_NUM_FRAMES_PER_CLIP, transform=transform)

print(f"Dataset loaded: {len(dataset)} clips.\n")


# you should have different collocates for each dataset or one for both with an if because volleyball does not have all the annotation cad does
def collate_fn(batch):
    base = {
        "sequence_id":                 [b["sequence_id"] for b in batch],
        "frames":                      torch.stack([b["frames"] for b in batch]),
        "annotations":                 [b["annotations"] for b in batch],
        "batch_boxes_list":            [b["annotations"]["boxes"] for b in batch],
        "batch_actions_list":          [b["annotations"]["person_actions"] for b in batch],
        "batch_group_activities_list": [b["annotations"]["group_activity"] for b in batch],
    }
    # CAD-only fields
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



#TODO to be fixed but it has nothing to do with datasets so ignore for now

def build_model():
    if conf.MODEL_ARCHITECTURE == "with_context":
        m = IndividualActivityRecognitionModel(use_context=True, predict_group=False, use_gat=False,
                                               num_individual_classes=NUM_INDIVIDUAL_CLASSES,
                                               num_group_classes=NUM_GROUP_CLASSES).to(device)
    elif conf.MODEL_ARCHITECTURE == "without_context":
        m = IndividualActivityRecognitionModel(use_context=False, predict_group=False, use_gat=False,
                                               num_individual_classes=NUM_INDIVIDUAL_CLASSES,
                                               num_group_classes=NUM_GROUP_CLASSES).to(device)
    elif conf.MODEL_ARCHITECTURE == "end_to_end":
        m = IndividualActivityRecognitionModel(use_context=False, predict_group=True, use_gat=False,
                                               num_individual_classes=NUM_INDIVIDUAL_CLASSES,
                                               num_group_classes=NUM_GROUP_CLASSES).to(device)
    elif conf.MODEL_ARCHITECTURE == "with_gat":
        m = IndividualActivityRecognitionModel(use_context=True, predict_group=False, use_gat=True,
                                               num_individual_classes=NUM_INDIVIDUAL_CLASSES,
                                               num_group_classes=NUM_GROUP_CLASSES).to(device)
    else:
        raise ValueError(f"Invalid model architecture: {conf.MODEL_ARCHITECTURE}")
    for p in m.i3d_feature_extractor.parameters():
        p.requires_grad = False
    return m


# you should add also validation and handle run_mode correctly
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


# i am very happy with all the logs and model saving so keep those the same but i need you to handle different run_mode and also handle train validation test splits
# ============================================================
#                  5. MODEL SETUP
# ============================================================

model = build_model()
trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer        = torch.optim.Adam(trainable_params, lr=conf.LEARNING_RATE, weight_decay=conf.WEIGHT_DECAY)
person_criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
group_criterion  = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

epoch_log_path = os.path.join(logs_dir, "epoch_metrics.json")
train_log      = []
best_acc       = 0.0
batch_counter  = 0
resume_epoch   = 0
patience          = conf.PATIENCE
epochs_no_improve = 0

best_epoch = None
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
        # Read best_epoch from Phase 1 result
        with open(os.path.join(logs_dir, "phase1_result.json")) as f:
            best_epoch = json.load(f)["best_epoch"]
    else:
        print("Checkpoint not found. Starting Phase 2 from scratch.")
        batch_counter = 0
        best_acc = 0.0
        best_epoch = None  # Will be found in Phase 1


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
    "resumed_from_epoch": resume_epoch,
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

def run_eval(loader, split_name, epoch_label):
    model.eval()
    person_correct = person_total = 0
    person_loss_sum = 0.0
    group_correct = group_total = 0
    group_loss_sum = 0.0
    all_person_preds, all_person_labels = [], []
    all_group_preds,  all_group_labels  = [], []

    with torch.no_grad():
        for batch in loader:
            frames        = batch["frames"].to(device)
            boxes         = [b.to(device) for b in batch["batch_boxes_list"]]
            person_labels = torch.cat([a.to(device) for a in batch["batch_actions_list"]], 0) - 1
            group_labels  = torch.stack([g[0].to(device) for g in batch["batch_group_activities_list"]]) - 1
            group_ids     = torch.cat([g.to(device) for g in batch["batch_group_ids_list"]], 0) if conf.DATASET == "CAD" else None

            person_logits, group_logits = model(frames, boxes, group_ids=group_ids)

            person_loss_sum += person_criterion(person_logits, person_labels).item()
            person_preds     = person_logits.argmax(dim=1)
            person_correct  += (person_preds == person_labels).sum().item()
            person_total    += person_labels.size(0)
            all_person_preds.append(person_preds.cpu().numpy())
            all_person_labels.append(person_labels.cpu().numpy())

            if conf.MODEL_ARCHITECTURE == "end_to_end":
                group_loss_sum += group_criterion(group_logits, group_labels).item()
                group_preds     = group_logits.argmax(dim=1)
                group_correct  += (group_preds == group_labels).sum().item()
                group_total    += group_labels.size(0)
                all_group_preds.append(group_preds.cpu().numpy())
                all_group_labels.append(group_labels.cpu().numpy())

    np.savez(
        os.path.join(predictions_dir, f"{split_name}_{epoch_label}.npz"),
        person_preds=np.concatenate(all_person_preds),
        person_labels=np.concatenate(all_person_labels),
        **({"group_preds":  np.concatenate(all_group_preds),
            "group_labels": np.concatenate(all_group_labels)}
           if conf.MODEL_ARCHITECTURE == "end_to_end" else {})
    )

    results = {
        f"{split_name}_person_loss": person_loss_sum / len(loader),
        f"{split_name}_person_acc":  person_correct / person_total,
    }
    if conf.MODEL_ARCHITECTURE == "end_to_end":
        results[f"{split_name}_group_loss"] = group_loss_sum / len(loader)
        results[f"{split_name}_group_acc"]  = group_correct / group_total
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

                if conf.MODEL_ARCHITECTURE == "end_to_end":
                    group_loss = group_criterion(group_logits, group_labels)
                    loss = conf.PERSON_LOSS_FACTOR * person_loss + group_loss
                else:
                    loss = person_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                person_preds = person_logits.argmax(dim=1)
                train_person_correct += (person_preds == person_labels).sum().item()
                train_person_total += person_labels.size(0)
                train_person_loss_sum += person_loss.item()

                if conf.MODEL_ARCHITECTURE == "end_to_end":
                    group_preds = group_logits.argmax(dim=1)
                    train_group_correct += (group_preds == group_labels).sum().item()
                    train_group_total += group_labels.size(0)
                    train_group_loss_sum += group_loss.item()

            train_person_acc = train_person_correct / train_person_total
            train_person_loss = train_person_loss_sum / len(train_loader)
            if conf.MODEL_ARCHITECTURE == "end_to_end":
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
            if conf.MODEL_ARCHITECTURE == "end_to_end":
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
            if conf.MODEL_ARCHITECTURE == "end_to_end":
                print(f"  Group   Train: loss={train_group_loss:.4f}  acc={train_group_acc:.4f}")
                print(f"  Group   Val:   loss={val_results['val_group_loss']:.4f}  acc={val_results['val_group_acc']:.4f}")
            print("--------------------------------------------------------------")

            if val_results["val_person_acc"] > p1_best_acc:
                p1_best_acc = val_results["val_person_acc"]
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
                print(f"  [P1] Best model saved at epoch {best_epoch} (val_acc={p1_best_acc:.4f})")
            else:
                p1_epochs_no_improve += 1

            if p1_epochs_no_improve >= patience:
                print(f"  [P1] Early stopping triggered at epoch {epoch+1}. Best epoch = {best_epoch}")
                break

        with open(os.path.join(logs_dir, "phase1_result.json"), "w") as f:
            json.dump({"best_epoch": best_epoch, "best_val_acc": p1_best_acc}, f, indent=4)

        print(f"\n{'='*60}")
        print(f"  PHASE 1 COMPLETE — best epoch: {best_epoch}  val_acc: {p1_best_acc:.4f}")
        print(f"{'='*60}\n")

    # ────────────────────────────────────────────────────────
    # PHASE 2: Retrain on train+val for best_epoch epochs
    # ────────────────────────────────────────────────────────

    print("\n" + "="*60)
    print(f"  PHASE 2: Final training for {best_epoch} epochs on train+val")
    print("="*60 + "\n")

    if resume_epoch == 0:
        model = build_model()
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable_params, lr=conf.LEARNING_RATE, weight_decay=conf.WEIGHT_DECAY)
        p2_best_acc = 0.0
        p2_batch_counter = 0
    else:
        p2_best_acc = best_acc
        p2_batch_counter = batch_counter

    for epoch in range(resume_epoch, best_epoch):

        # --- TRAIN on combined loader ---
        model.train()
        train_person_correct = train_person_total = 0
        train_person_loss_sum = 0.0
        train_group_correct = train_group_total = 0
        train_group_loss_sum = 0.0

        for batch in tqdm(combined_loader, desc=f"[P2] Epoch {epoch+1}"):
            p2_batch_counter += 1

            frames = batch["frames"].to(device)
            boxes = [b.to(device) for b in batch["batch_boxes_list"]]
            person_labels = torch.cat([a.to(device) for a in batch["batch_actions_list"]], 0) - 1
            group_labels = torch.stack([g[0].to(device) for g in batch["batch_group_activities_list"]]) - 1
            group_ids = torch.cat([g.to(device) for g in batch["batch_group_ids_list"]], 0) if conf.DATASET == "CAD" else None

            person_logits, group_logits = model(frames, boxes, group_ids=group_ids)
            person_loss = person_criterion(person_logits, person_labels)

            if conf.MODEL_ARCHITECTURE == "end_to_end":
                group_loss = group_criterion(group_logits, group_labels)
                loss = conf.PERSON_LOSS_FACTOR * person_loss + group_loss
            else:
                loss = person_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            person_preds = person_logits.argmax(dim=1)
            train_person_correct += (person_preds == person_labels).sum().item()
            train_person_total += person_labels.size(0)
            train_person_loss_sum += person_loss.item()

            if conf.MODEL_ARCHITECTURE == "end_to_end":
                group_preds = group_logits.argmax(dim=1)
                train_group_correct += (group_preds == group_labels).sum().item()
                train_group_total += group_labels.size(0)
                train_group_loss_sum += group_loss.item()

        train_person_acc = train_person_correct / train_person_total
        train_person_loss = train_person_loss_sum / len(combined_loader)
        if conf.MODEL_ARCHITECTURE == "end_to_end":
            train_group_acc = train_group_correct / train_group_total
            train_group_loss = train_group_loss_sum / len(combined_loader)

        epoch_entry = {
            "phase": 2,
            "epoch": epoch + 1,
            "train_person_loss": train_person_loss,
            "train_person_acc": train_person_acc,
        }
        if conf.MODEL_ARCHITECTURE == "end_to_end":
            epoch_entry.update({
                "train_group_loss": train_group_loss,
                "train_group_acc": train_group_acc,
            })
        train_log.append(epoch_entry)

        with open(epoch_log_path, "w") as f:
            json.dump(train_log, f, indent=4)

        if train_person_acc > p2_best_acc:
            p2_best_acc = train_person_acc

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
        if conf.MODEL_ARCHITECTURE == "end_to_end":
            print(f"  Group   Train: loss={train_group_loss:.4f}  acc={train_group_acc:.4f}")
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
    ckpt_path = os.path.join(weights_dir, "phase2", "best_model.pth")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Test checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    saved_acc = ckpt.get('best_acc')
    print(f"  Loaded best model (val_acc={f'{saved_acc:.4f}' if saved_acc is not None else '?'})")

    test_results = run_eval(test_loader, "test", "final")

    with open(os.path.join(logs_dir, "test_results.json"), "w") as f:
        json.dump(test_results, f, indent=4)

    print(f"\n{'='*60}")
    print(f"  TEST COMPLETE")
    print(f"  Person acc: {test_results['test_person_acc']:.4f}  loss: {test_results['test_person_loss']:.4f}")
    if conf.MODEL_ARCHITECTURE == "end_to_end":
        print(f"  Group  acc: {test_results['test_group_acc']:.4f}  loss: {test_results['test_group_loss']:.4f}")
    print(f"{'='*60}\n")
