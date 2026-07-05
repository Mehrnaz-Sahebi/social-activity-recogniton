import os
import torch
from torch.utils.data import Dataset
from PIL import Image

from volleyball_datahepler import VolleyballDataHelper


class VolleyballFRCNNDataset(Dataset):
    """One sample = one annotated frame + all person boxes in it."""

    def __init__(self, datahelper: VolleyballDataHelper, sequence_ids, transforms=None):
        self.dh = datahelper
        self.transforms = transforms

        ann = datahelper.annotations
        ann = ann[ann["sequence"].isin(sequence_ids)]
        self.ann = ann

        self.frames = (
            ann[["sequence", "frame"]]
            .drop_duplicates()
            .reset_index(drop=True)
        )

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        seq_id = int(self.frames.iloc[idx]["sequence"])
        frame_id = int(self.frames.iloc[idx]["frame"])

        img_path = os.path.join(
            self.dh.sequences_dir, str(seq_id), str(frame_id), f"{frame_id}.jpg"
        )
        img = Image.open(img_path).convert("RGB")

        rows = self.ann[(self.ann.sequence == seq_id) & (self.ann.frame == frame_id)]

        w = float(rows["img_width"].iloc[0])
        h = float(rows["img_height"].iloc[0])

        # de-normalize 0-100% -> absolute pixels
        x1 = (rows["x1"].values / 100.0) * w
        y1 = (rows["y1"].values / 100.0) * h
        x2 = (rows["x2"].values / 100.0) * w
        y2 = (rows["y2"].values / 100.0) * h

        boxes = torch.tensor(
            list(zip(x1, y1, x2, y2)), dtype=torch.float32
        )
        labels = torch.ones((len(rows),), dtype=torch.int64)  # single class: person

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "sequence": seq_id,
            "frame": frame_id,
        }

        if self.transforms:
            img = self.transforms(img)
        else:
            import torchvision.transforms.functional as F
            img = F.to_tensor(img)

        return img, target


def collate_fn(batch):
    return tuple(zip(*batch))
