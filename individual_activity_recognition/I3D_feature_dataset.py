import torch
import os

class I3DFeatureDataset(torch.utils.data.Dataset):
    def __init__(self, datahelper, feature_dir, transform=None, split_ids=None):
        self.datahelper = datahelper
        self.feature_dir = feature_dir
        self.transform = transform

        # Use only given sequences
        self.seq_ids = split_ids

    def __len__(self):
        return len(self.seq_ids)

    def __getitem__(self, idx):
        seq_id = self.seq_ids[idx]
        seq_dir = os.path.join(self.feature_dir, f"seq{seq_id:02d}")

        # Load 4f + 5c
        # Both are saved as .pth files, one per center frame
        # Normally you saved only 1 center frame => easy
        f4_path = sorted([f for f in os.listdir(seq_dir) if f.startswith("4f")])[0]
        c5_path = sorted([f for f in os.listdir(seq_dir) if f.startswith("5c")])[0]

        f4 = torch.load(os.path.join(seq_dir, f4_path))  # [1024,14,14]
        c5 = torch.load(os.path.join(seq_dir, c5_path))  # [2048,7,7]

        # Load annotations from your datahelper (one frame — center frame)
        frame_id = int(f4_path.split("_")[1].split(".")[0])
        # labels come from the annotations
        ann = self.datahelper.annotations[
            (self.datahelper.annotations["frame"] == frame_id) &
            (self.datahelper.annotations["sequence"] == seq_id)
            ]
        labels = torch.tensor(ann["action"].values, dtype=torch.long)
        # bounding boxes come from the person detection that we have already done
        detections = self.datahelper.get_detection_predictions()[
            (self.datahelper.get_detection_predictions()["frame"] == frame_id) &
            (self.datahelper.get_detection_predictions()["sequence"] == seq_id)
        ]
        boxes = torch.tensor(detections[["x1", "y1", "x2", "y2"]].values, dtype=torch.float32)

        return {
            "seq_id": seq_id,
            "f4": f4,
            "c5": c5,
            "boxes": boxes,
            "labels": labels
        }

