import os
from collections import deque

import torch
from tqdm import tqdm

import conf
import paths
from individual_activity_recognition.I3D_feature_extractor import I3DFeatureExtractor
from datahelper import DataHelper
from individual_activity_recognition.I3D_feature_dataset import I3DFeatureDataset
from individual_activity_recognition.individual_activity_recognition_model import IndividualActivityRecognitionModel
from social_cad_dataset import SocialCADDataset
import torchvision.transforms as T
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold


print("\n=== STARTING PERSON ACTIVITY RECOGNITION PIPELINE ===")
print(f"Sequences dir: {paths.SEQUENCES_DIR}")
print(f"Annotations:   {paths.SOCIAL_CAD_ANNOTATIONS_DIR}")
print(f"Batch size:     {conf.BATCH_SIZE}")
print(f"Num workers:    {conf.NUM_WORKERS}")
print(f"Pin memory:     {conf.PIN_MEMORY}")
print("----------------------------------------------------\n")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

datahelper = DataHelper(paths.SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=False)

i3d_transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.45]*3, std=[0.225]*3)
])

original_dataset = SocialCADDataset(datahelper, mode="fixed", num_frames=17, transform=i3d_transform)

print(f"Dataset loaded: {len(original_dataset)} sequences available.")
print("Sample annotation keys:", original_dataset[0].keys())
print("----------------------------------------------------\n")

def collate_fn(batch):
    return {
        "sequence_id": [b["sequence_id"] for b in batch],
        "frames": torch.stack([b["frames"] for b in batch]),
        "annotations": [b["annotations"] for b in batch],
    }

original_dataloader = DataLoader(
    original_dataset,
    batch_size=conf.BATCH_SIZE,
    shuffle=conf.SHUFFLE,
    num_workers=conf.NUM_WORKERS,
    pin_memory=conf.PIN_MEMORY,
    collate_fn=collate_fn,
)

print("Dataloader created.")

if conf.compute_i3d_output:
    i3d_feature_extractor = I3DFeatureExtractor().to(device)
    print("Beginning I3D feature extraction...\n")
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(original_dataloader, desc="Processing batches")):

            print(f"\n>>> Processing batch {batch_idx}")
            print(f"Batch sequence IDs: {batch['sequence_id']}")
            print(f"Frames batch tensor shape: {batch['frames'].shape}")

            frames = batch["frames"].to(device)  # [B, 3, T, H, W]

            current_4f, current_5c, center_frame = i3d_feature_extractor(frames)

            print(f"Extracted features: 4f={current_4f.shape}, 5c={current_5c.shape}")
            print(f"Center frame index: {center_frame}")

            annotations = batch["annotations"]
            seq_ids = batch["sequence_id"]

            for i in range(frames.shape[0]):

                seq_id = seq_ids[i]
                seq_dir = os.path.join(paths.I3D_OUTPUT_DIR, f"seq{seq_id:02d}")
                os.makedirs(seq_dir, exist_ok=True)

                center_frame_id = annotations[i][center_frame]["frame_id"]

                f4_path = os.path.join(seq_dir, f"4f_{center_frame_id:04d}.pth")
                f5_path = os.path.join(seq_dir, f"5c_{center_frame_id:04d}.pth")

                torch.save(current_4f[i].cpu(), f4_path)
                torch.save(current_5c[i].cpu(), f5_path)

                # print("4f mean", current_4f.mean().item())
                # print("4f std", current_4f.std().item())
                # print("5c mean", current_5c.mean().item())
                # print("5c std", current_5c.std().item())

                print(f"Saved features for sequence {seq_id}:")
                print(f"   4f -> {f4_path}")
                print(f"   5c -> {f5_path}")
    print("\n=== FEATURE EXTRACTION COMPLETE ===\n")

def collate_i3d(batch):
    # Batch is a list of items returned by __getitem__

    seq_ids = [item["seq_id"] for item in batch]

    # Stack fixed-size tensors
    f4 = torch.stack([item["f4"] for item in batch])     # [B, 1024,14,14]
    c5 = torch.stack([item["c5"] for item in batch])     # [B, 2048,7,7]

    # Keep variable-sized stuff as lists (not stacked)
    boxes = [item["boxes"] for item in batch]
    labels = [item["labels"] for item in batch]

    return {
        "seq_id": seq_ids,
        "f4": f4,
        "c5": c5,
        "boxes": boxes,
        "labels": labels
    }

all_ids = [i + 1 for i in range(len(datahelper.sequences))]
kf = KFold(n_splits=5, shuffle=True, random_state=45)

fold_num = 1
fold_results = []

for train_idx, test_idx in kf.split(all_ids):

    print("=" * 60)
    print(f"Fold {fold_num}:")
    print("Train IDs:", [all_ids[i] for i in train_idx])
    print("Test  IDs:", [all_ids[i] for i in test_idx])
    print("=" * 60)

    train_ids = [all_ids[i] for i in train_idx]
    test_ids  = [all_ids[i] for i in test_idx]

    train_dataset = I3DFeatureDataset(datahelper, paths.I3D_OUTPUT_DIR, split_ids=train_ids)
    test_dataset  = I3DFeatureDataset(datahelper, paths.I3D_OUTPUT_DIR, split_ids=test_ids)

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=collate_i3d)
    test_loader  = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_i3d)

    from collections import Counter

    train_labels_all = []
    for batch in train_loader:
        labels = torch.cat(batch["labels"], dim=0)
        train_labels_all.extend(labels.tolist())

    print("Train distribution:", Counter(train_labels_all))

    test_labels_all = []
    for batch in test_loader:
        labels = torch.cat(batch["labels"], dim=0)
        test_labels_all.extend(labels.tolist())

    print("Test distribution:", Counter(test_labels_all))



    model = IndividualActivityRecognitionModel(conf.NUM_INDIVIDUAL_ACTIVITY_CLASSES).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

    # --- Early Stopping Variables ---
    best_test_acc = 0.0
    epochs_no_improve = 0
    patience = 10

    # ----------------------
    # Training loop
    # ----------------------
    for epoch in range(conf.NUM_EPOCHS):

        # ---------------- TRAIN -----------------
        model.train()
        total_correct = 0
        total_samples = 0
        total_loss = 0.0

        for batch in train_loader:
            f4 = batch["f4"].to(device)
            c5 = batch["c5"].to(device)
            boxes = [b.to(device) for b in batch["boxes"]]
            labels = torch.cat([l.to(device) for l in batch["labels"]], dim=0) - 1

            logits = model(f4, c5, boxes)
            loss = criterion(logits, labels)

            preds = torch.argmax(logits, dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)
            total_loss += loss.item()

            optim.zero_grad()
            loss.backward()
            optim.step()

        train_acc = total_correct / total_samples
        train_loss = total_loss / len(train_loader)

        # ---------------- TEST ----------------
        model.eval()
        test_correct = 0
        test_total = 0
        test_loss_total = 0.0

        with torch.no_grad():
            for batch in test_loader:
                f4 = batch["f4"].to(device)
                c5 = batch["c5"].to(device)
                boxes = [b.to(device) for b in batch["boxes"]]
                labels = torch.cat([l.to(device) for l in batch["labels"]], dim=0) - 1

                logits = model(f4, c5, boxes)
                loss = criterion(logits, labels)

                preds = torch.argmax(logits, dim=1)

                test_correct += (preds == labels).sum().item()
                test_total += labels.size(0)
                test_loss_total += loss.item()

        test_acc = test_correct / test_total if test_total > 0 else 0.0
        test_loss = test_loss_total / len(test_loader)

        print(
            f"[Fold {fold_num} | Epoch {epoch}] "
            f"Train: {total_correct}/{total_samples} "
            f"({train_acc:.4f}), Loss {train_loss:.4f} | "
            f"Test: {test_correct}/{test_total} "
            f"({test_acc:.4f}), Loss {test_loss:.4f}"
        )

        # --- Early Stopping Logic ---
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            epochs_no_improve = 0
            # Optional: Add torch.save(model.state_dict(), f'best_model_fold_{fold_num}.pth')
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered (no improvement for {patience} epochs)")
                break

    # save best accuracy for this fold
    fold_results.append(best_test_acc)
    fold_num += 1

# After all folds
print("============================================")
print("K-FOLD RESULTS:")
for i, acc in enumerate(fold_results):
    print(f"Fold {i+1} Best Test Acc: {acc:.4f}")
print(f"Average Best Accuracy: {sum(fold_results)/len(fold_results):.4f}")
print("============================================")
