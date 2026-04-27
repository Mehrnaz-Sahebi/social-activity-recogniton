import torch
import os
# a class which provides the dataset for training the model for individual activity recognition
# what it does is that in addition to the data itself it also loads the features extracted from the I3D layers
class I3DFeatureDataset(torch.utils.data.Dataset):
    def __init__(self, datahelper, feature_dir, transform=None, split_ids=None):
        # a datahelper instance
        self.datahelper = datahelper
        # where the extracted features are saved
        self.feature_dir = feature_dir
        # the transforms that are needed to be done on the retrieved data
        # it is not used for now and may be unnecessary at all
        self.transform = transform

        # Use only given sequences, why? because we are using some sequences for training and other for test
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
        # labels for individual actions come from the annotations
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

