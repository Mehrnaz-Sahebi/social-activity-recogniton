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
from social_cad_datahelper import SocialCADDataHelper
from social_cad_dataset import SocialCADDataset
from individual_activity_recognition.individual_activity_recognition_model import IndividualActivityRecognitionModel
from conf import RESUME_RUN_ID
from conf import START_EPOCH

# ============================================================
#             1. RUN MANAGEMENT + LOG DIRECTORY
# ============================================================

if RESUME_RUN_ID is not None:
    RUN_ID    = RESUME_RUN_ID
    SAVE_ROOT = os.path.join(paths.RUNS_DIR, conf.MODEL_ARCHITECTURE, RUN_ID)
    assert os.path.isdir(SAVE_ROOT), f"Resume directory not found: {SAVE_ROOT}"
else:
    RUN_ID    = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    SAVE_ROOT = os.path.join(paths.RUNS_DIR, conf.MODEL_ARCHITECTURE, RUN_ID)
    os.makedirs(SAVE_ROOT, exist_ok=True)

SAVE_MODEL_EPOCH  = conf.SAVE_MODEL_EPOCH
ENABLE_CHECKPOINTS = conf.ENABLE_CHECKPOINTS

print("\n=== STARTING PERSON ACTIVITY RECOGNITION TRAINING ===")
print(f"Run ID      : {RUN_ID}")
print(f"Saving to   : {SAVE_ROOT}")
print(f"Device      : {'cuda' if torch.cuda.is_available() else 'cpu'}")
if RESUME_RUN_ID:
    print(f"Resuming    : epoch {START_EPOCH}")
print("--------------------------------------------------------------\n")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
#          2. SPECIFY TRAIN AND TEST SEQUENCES
# ============================================================

# TODO: Replace these with your actual train/test sequences
TEST_SEQUENCES = [11, 15, 16, 21, 25, 28, 29, 32, 33, 34, 35, 36, 44]  # Example: specify your training sequences
TRAIN_SEQUENCES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
12, 13, 14, 17, 18, 19, 20,
22, 23, 24, 26, 27, 30, 31,
37, 38, 39, 40, 41, 42, 43]  # Example: specify your test sequences

print(f"Train sequences: {TRAIN_SEQUENCES}")
print(f"Test sequences: {TEST_SEQUENCES}\n")

# ============================================================
#                  3. LOAD DATASET
# ============================================================
datahelper = SocialCADDataHelper(paths.CAD_SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=True)

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.45]*3, std=[0.225]*3)
])

dataset        = SocialCADDataset(datahelper, num_frames=16, transform=transform)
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
        "batch_group_ids_list": [b["annotations"]["group_ids"] for b in batch],
    }

def get_label_distribution(indices, annotations_df, label_col):
    counts = Counter()
    for idx in indices:
        counts[str(annotations_df.iloc[idx][label_col])] += 1
    return dict(counts)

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
    for p in m.i3d_feature_extractor.parameters():
        p.requires_grad = False
    return m

# ============================================================
#                  4. TRAIN/TEST SPLIT
# ============================================================

train_seqs_set = set(TRAIN_SEQUENCES)
test_seqs_set = set(TEST_SEQUENCES)

seq_to_indices = {}
for idx in range(len(dataset)):
    seq = annotations_df.iloc[idx]["sequence"]
    seq_to_indices.setdefault(seq, []).append(idx)

train_indices, test_indices = [], []
for seq, idxs in seq_to_indices.items():
    if seq in train_seqs_set:
        train_indices.extend(idxs)
    elif seq in test_seqs_set:
        test_indices.extend(idxs)

weights_dir     = os.path.join(SAVE_ROOT, "weights")
logs_dir        = os.path.join(SAVE_ROOT, "logs")
predictions_dir = os.path.join(logs_dir, "predictions")
for d in [weights_dir, logs_dir, predictions_dir]:
    os.makedirs(d, exist_ok=True)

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

# ============================================================
#                  5. MODEL SETUP
# ============================================================

model          = build_model()
trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer      = torch.optim.Adam(trainable_params, lr=conf.LEARNING_RATE, weight_decay=conf.WEIGHT_DECAY)
person_criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
group_criterion  = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

epoch_log_path = os.path.join(logs_dir, "epoch_metrics.json")
train_log      = []
best_acc       = 0.0
batch_counter  = 0
resume_epoch   = 0
patience = conf.PATIENCE
epochs_no_improve = 0

if START_EPOCH > 1:
    ckpt_path = os.path.join(weights_dir, f"epoch_{START_EPOCH - 1:03d}.pth")
    if os.path.isfile(ckpt_path):
        print(f"  Resuming from epoch {START_EPOCH} (loading {ckpt_path})")
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        best_acc      = ckpt.get("best_acc", 0.0)
        batch_counter = ckpt.get("batch_counter", 0)
        epochs_no_improve = ckpt.get("epochs_no_improve", 0)
        resume_epoch  = START_EPOCH - 1
        if os.path.isfile(epoch_log_path):
            with open(epoch_log_path) as f:
                train_log = json.load(f)
            train_log = [e for e in train_log if e["epoch"] < START_EPOCH]
    else:
        print(f"  WARNING: checkpoint {ckpt_path} not found. Starting from epoch 1.")

experiment_config = {
    "run_id":         RUN_ID,
    "train_mode":     conf.MODEL_ARCHITECTURE,
    "num_epochs":     conf.NUM_EPOCHS,
    "batch_size":     conf.BATCH_SIZE,
    "learning_rate":  conf.LEARNING_RATE,
    "weight_decay":   conf.WEIGHT_DECAY,
    "optimizer":      "Adam",
    "label_smoothing": 0.05,
    "timestamp":      datetime.now().isoformat(),
    "resumed_from_epoch": resume_epoch,
    "train_sequences": sorted(int(s) for s in train_seqs_set),
    "test_sequences": sorted(int(s) for s in test_seqs_set),
}
with open(os.path.join(logs_dir, "experiment_config.json"), "w") as f:
    json.dump(experiment_config, f, indent=4)

# ============================================================
#                  6. TRAINING LOOP
# ============================================================

for epoch in range(resume_epoch, conf.NUM_EPOCHS):

    # --- TRAIN ---
    model.train()
    train_person_correct = train_person_total = 0
    train_person_loss_sum = 0.0
    train_group_correct = train_group_total = 0
    train_group_loss_sum = 0.0

    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        batch_counter += 1

        frames        = batch["frames"].to(device)
        boxes         = [b.to(device) for b in batch["batch_boxes_list"]]
        person_labels = torch.cat([a.to(device) for a in batch["batch_actions_list"]], 0) - 1
        group_labels  = torch.stack([g[0].to(device) for g in batch["batch_group_activities_list"]]) - 1

        group_ids = torch.cat([g.to(device) for g in batch["batch_group_ids_list"]], 0)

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
        train_person_correct  += (person_preds == person_labels).sum().item()
        train_person_total    += person_labels.size(0)
        train_person_loss_sum += person_loss.item()

        if conf.MODEL_ARCHITECTURE == "end_to_end":
            group_preds = group_logits.argmax(dim=1)
            train_group_correct  += (group_preds == group_labels).sum().item()
            train_group_total    += group_labels.size(0)
            train_group_loss_sum += group_loss.item()

    train_person_acc  = train_person_correct / train_person_total
    train_person_loss = train_person_loss_sum / len(train_loader)
    if conf.MODEL_ARCHITECTURE == "end_to_end":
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

            if conf.MODEL_ARCHITECTURE == "end_to_end":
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
           if conf.MODEL_ARCHITECTURE == "end_to_end" else {})
    )

    test_person_acc  = test_person_correct / test_person_total
    test_person_loss = test_person_loss_sum / len(test_loader)
    if conf.MODEL_ARCHITECTURE == "end_to_end":
        test_group_acc  = test_group_correct / test_group_total
        test_group_loss = test_group_loss_sum / len(test_loader)

    epoch_entry = {
        "epoch":            epoch + 1,
        "train_person_loss": train_person_loss,
        "train_person_acc":  train_person_acc,
        "test_person_loss":  test_person_loss,
        "test_person_acc":   test_person_acc,
    }
    if conf.MODEL_ARCHITECTURE == "end_to_end":
        epoch_entry.update({
            "train_group_loss": train_group_loss,
            "train_group_acc":  train_group_acc,
            "test_group_loss":  test_group_loss,
            "test_group_acc":   test_group_acc,
        })
    train_log.append(epoch_entry)

    with open(epoch_log_path, "w") as f:
        json.dump(train_log, f, indent=4)

    has_improved = test_person_acc > best_acc

    if has_improved:
        best_acc = test_person_acc
        epochs_no_improve = 0

        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "batch_counter": batch_counter,
            "best_acc": best_acc,
            "experiment_config": experiment_config,
            "epochs_no_improve": epochs_no_improve,
        }, os.path.join(weights_dir, "best_model.pth"))

        print(f"  Best model saved (acc={best_acc:.4f})")

    else:
        epochs_no_improve += 1

    if SAVE_MODEL_EPOCH:
        torch.save({
            "model":             model.state_dict(),
            "optimizer":         optimizer.state_dict(),
            "epoch":             epoch,
            "batch_counter":     batch_counter,
            "best_acc":          best_acc,
            "experiment_config": experiment_config,
            "epochs_no_improve": epochs_no_improve,
        }, os.path.join(weights_dir, f"epoch_{epoch+1:03d}.pth"))

    print(f"\nEpoch {epoch+1}/{conf.NUM_EPOCHS}")
    print(f"  Person  Train: loss={train_person_loss:.4f}  acc={train_person_acc:.4f}")
    print(f"  Person  Test:  loss={test_person_loss:.4f}  acc={test_person_acc:.4f}")
    if conf.MODEL_ARCHITECTURE == "end_to_end":
        print(f"  Group   Train: loss={train_group_loss:.4f}  acc={train_group_acc:.4f}")
        print(f"  Group   Test:  loss={test_group_loss:.4f}  acc={test_group_acc:.4f}")
    print("--------------------------------------------------------------")

    if epochs_no_improve >= patience:
        print(f"  Early stopping at epoch {epoch + 1}")
        break

# ============================================================
#                  7. FINAL SUMMARY
# ============================================================
print(f"\n{'='*60}")
print(f"  TRAINING COMPLETE")
print(f"  Best test accuracy: {best_acc:.4f}")
print(f"{'='*60}\n")


import torch.nn as nn
import torch
import conf
from individual_activity_recognition.I3D_feature_extractor import I3DFeatureExtractor
from individual_activity_recognition.individual_activity_classifier import PersonClassifier
from individual_activity_recognition.person_level_feature_extractor import PersonFeatureExtractor
from individual_activity_recognition.group_activity_classifier import GroupClassifier
from individual_activity_recognition.group_attention import GroupGATLayer


class IndividualActivityRecognitionModel(nn.Module):
    def __init__(
        self,
        use_self_attention,
        use_gat,
        num_individual_classes = conf.CAD_NUM_INDIVIDUAL_ACTIVITY_CLASSES,
        num_group_classes = conf.CAD_NUM_GROUP_ACTIVITY_CLASSES,
        feat4_dim=1024,
        feat5_dim=2048,
        dropout=conf.DROPOUT,
    ):
        super().__init__()

        self.use_self_attention = use_self_attention
        self.use_gat = use_gat
        self.i3d_feature_extractor = I3DFeatureExtractor()
        self.person_extract = PersonFeatureExtractor()

        self.context_proj = nn.Sequential(
            nn.Linear(feat5_dim, feat4_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat4_dim, feat4_dim),
            nn.Dropout(dropout),
        )
        self.person_fuse_norm = nn.LayerNorm(feat4_dim)

        self.person_clf = PersonClassifier(num_classes=num_individual_classes, input_dim=feat4_dim)

        self.context_fuse_norm = nn.LayerNorm(feat4_dim)
        self.ctx_alpha = nn.Parameter(torch.tensor(0.5))

        if use_gat:
            self.group_gat = GroupGATLayer(feat_dim=feat4_dim, dropout=dropout)

        self.group_clf = GroupClassifier(num_classes=num_group_classes, input_dim=feat4_dim)


    def forward(self, x, boxes, group_ids=None):

        f4, c5, center = self.i3d_feature_extractor(x)

        batch_indices, person_feats = self.person_extract(f4, boxes)

        g = c5.mean(dim=[2, 3, 4])  # [B,2048]
        global_ctx = self.context_proj(g)  # [B,1024]

        person_feats = self.person_fuse_norm(person_feats)

        # ?
        g_expanded = self.context_fuse_norm(global_ctx[batch_indices])
        fused = person_feats + self.ctx_alpha * g_expanded

        if self.use_gat:
            if group_ids is not None:
                fused = self.group_gat(fused, batch_indices, group_ids)

        person_logits = self.person_clf(fused)

        group_logits = None
        g_expanded = self.context_fuse_norm(global_ctx)
        group_logits = self.group_clf(g_expanded)

        return person_logits, group_logits
