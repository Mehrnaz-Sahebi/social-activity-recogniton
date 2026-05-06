import os
from collections import deque

import torch
from tqdm import tqdm

import conf
import paths
from datahelper import DataHelper
from individual_activity_recognition.individual_activity_recognition_model import IndividualActivityRecognitionModel
from social_cad_dataset import SocialCADDataset
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torch.utils.data import random_split
from collections import Counter

print("\n=== STARTING PERSON ACTIVITY RECOGNITION PIPELINE ===")
print(f"Sequences dir: {paths.SEQUENCES_DIR}")
print(f"Annotations:   {paths.SOCIAL_CAD_ANNOTATIONS_DIR}")
print(f"Batch size:     {conf.BATCH_SIZE}")
print(f"Num workers:    {conf.NUM_WORKERS}")
print(f"Pin memory:     {conf.PIN_MEMORY}")
print("----------------------------------------------------\n")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

datahelper = DataHelper(paths.SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=True)

# i3d_transform = T.Compose([
#     T.Resize(256),
#     T.CenterCrop(224),
#     T.ToTensor(),
#     T.Normalize(mean=[0.45]*3, std=[0.225]*3)
# ])
i3d_transform = T.Compose([
    T.Resize((224, 224)),     # force exact size, no crop, but changes aspect ratio
    T.ToTensor(),
    T.Normalize(mean=[0.45]*3, std=[0.225]*3)
])


original_dataset = SocialCADDataset(datahelper, mode="fixed", num_frames=16, transform=i3d_transform)

print(f"Dataset loaded: {len(original_dataset)} samples available.")
print("Sample annotation keys:", original_dataset[0].keys())
print("----------------------------------------------------\n")


def collate_fn(batch):
    # 'batch' is a list of dictionaries, where each dict is a return value from __getitem__
    # Each 'b' in 'batch' is:
    # {
    #     "sequence_id": seq_id,
    #     "frames": frames, # [3, T, H, W]
    #     "annotations": ann_dict # {frame_id, boxes, actions, track_ids, group_ids}
    # }

    batched_frames = torch.stack([b["frames"] for b in batch])  # Shape: [B, 3, T, H, W]

    # Collect all annotation dictionaries from the batch
    batched_annotations = [b["annotations"] for b in batch]

    # Collect individual boxes and actions from each sample's central frame
    # These will be lists of tensors, one tensor per sample in the batch
    batch_boxes_list = [ann["boxes"] for ann in batched_annotations]
    batch_actions_list = [ann["actions"] for ann in batched_annotations]

    return {
        "sequence_id": [b["sequence_id"] for b in batch],
        # "central_frame_num" is now inside each ann_dict
        "frames": batched_frames,
        "annotations": batched_annotations,  # List of ann_dict for each sample
        "batch_boxes_list": batch_boxes_list,  # List of tensors: [num_people_in_sample_i, 4]
        "batch_actions_list": batch_actions_list  # List of tensors: [num_people_in_sample_i]
    }

print("Dataloader created.")

all_ids = [i + 1 for i in range(len(original_dataset))]

train_size = int(0.8 * len(original_dataset))
test_size = len(original_dataset) - train_size

train_dataset, test_dataset = random_split(
    original_dataset,
    [train_size, test_size],
    generator=torch.Generator().manual_seed(42)  # reproducible split
)
train_loader = DataLoader(
    train_dataset,
    batch_size=conf.BATCH_SIZE,
    shuffle=True,
    num_workers=conf.NUM_WORKERS,
    pin_memory=conf.PIN_MEMORY,
    collate_fn=collate_fn
)

test_loader = DataLoader(
    test_dataset,
    batch_size=conf.BATCH_SIZE,
    shuffle=False,
    num_workers=conf.NUM_WORKERS,
    pin_memory=conf.PIN_MEMORY,
    collate_fn=collate_fn
)
print(f"Train samples: {len(train_dataset)}")
print(f"Test samples: {len(test_dataset)}")

model = IndividualActivityRecognitionModel(conf.NUM_INDIVIDUAL_ACTIVITY_CLASSES).to(device)
optim = torch.optim.Adam(model.parameters(), lr=conf.LEARNING_RATE, weight_decay=conf.WEIGHT_DECAY)
criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

# --- Early Stopping Variables ---
best_test_acc = 0.0
epochs_no_improve = 0
patience = conf.PATIENCE
print("Training started.")
# ----------------------
# Training loop
# ----------------------
for epoch in range(conf.NUM_EPOCHS):

    # ---------------- TRAIN -----------------
    model.train()
    total_correct = 0
    total_samples = 0
    total_loss = 0.0

    for batch_idx, batch in enumerate(tqdm(train_loader, desc="Processing batches")):
        # frames: [B, 3, T, H, W]
        frames = batch["frames"].to(device)  # [B, 3, T, H, W]

        # boxes/actions as lists: one tensor per sample in the batch  # <<< CHANGED
        batch_boxes_list = [b.to(device) for b in batch["batch_boxes_list"]]
        batch_actions_list = [a.to(device) for a in batch["batch_actions_list"]]

        # Concatenate all person labels in the batch into a single 1D tensor
        # Original annotations are 1-based, so we convert to 0-based for CrossEntropy
        labels = torch.cat(batch_actions_list, dim=0) - 1  # [total_people_in_batch]

        # Forward pass: model returns logits for all persons in all clips in batch
        logits = model(frames, batch_boxes_list)  # [total_people_in_batch, num_classes]
        loss = criterion(logits, labels)

        # Compute accuracy for this batch
        preds = torch.argmax(logits, dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)
        total_loss += loss.item()

        optim.zero_grad()
        loss.backward()
        optim.step()

    train_acc = total_correct / total_samples if total_samples > 0 else 0.0
    train_loss = total_loss / len(train_loader)

    # ---------------- TEST ----------------
    model.eval()
    test_correct = 0
    test_total = 0
    test_loss_total = 0.0

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Processing batches")):
            frames = batch["frames"].to(device)  # [B, 3, T, H, W]

            # boxes/actions as lists: one tensor per sample in the batch  # <<< CHANGED
            batch_boxes_list = [b.to(device) for b in batch["batch_boxes_list"]]
            batch_actions_list = [a.to(device) for a in batch["batch_actions_list"]]

            labels = torch.cat(batch_actions_list, dim=0) - 1  # [total_people_in_batch]

            logits = model(frames, batch_boxes_list)
            loss = criterion(logits, labels)

            preds = torch.argmax(logits, dim=1)

            test_correct += (preds == labels).sum().item()
            test_total += labels.size(0)
            test_loss_total += loss.item()

    test_acc = test_correct / test_total if test_total > 0 else 0.0
    test_loss = test_loss_total / len(test_loader)

    print(
        f"Epoch {epoch+1}/{conf.NUM_EPOCHS} | "  # <<< small helpful context (optional)
        f"Train: {total_correct}/{total_samples} "
        f"({train_acc:.4f}), Loss {train_loss:.4f} | "
        f"Test: {test_correct}/{test_total} "
        f"({test_acc:.4f}), Loss {test_loss:.4f}"
    )

    # --- Early Stopping Logic ---
    if test_acc > best_test_acc:
        best_test_acc = test_acc
        epochs_no_improve = 0
        # Optional: Add torch.save(model.state_dict(), 'best_model.pth')
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print(f"Early stopping triggered (no improvement for {patience} epochs)")
            break

print("============================================")
