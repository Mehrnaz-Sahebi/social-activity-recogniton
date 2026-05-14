import os

import torch
from torch.utils.data import Dataset
import cv2
from PIL import Image
import numpy as np

from datahelper import DataHelper


class SocialCADDataset(Dataset):
    def __init__(self,
                 reader: DataHelper,
                 mode: str = "fixed",
                 num_frames: int = 16,
                 transform=None):
        self.reader = reader
        self.mode = mode
        self.num_frames = num_frames
        self.transform = transform

        # Sequences available (e.g., [1,2,3, ...])
        self.sequences = reader.sequences

        # Pre-load annotations DataFrame
        self.ann = reader.annotations

    def __len__(self):
        return len(self.ann)

    def __getitem__(self, idx):
        # --- 1) get list of frame file paths for this clip ---
        central_frame_num, frame_files = self.reader.get_frames_paths_for_clip(idx)
        seq_id = int(self.ann.iloc[idx]["sequence"])

        frames = []
        annotation_for_clip = []

        if self.mode == "fixed":
            selected_frames = self.sample_frames(frame_files, self.num_frames, mode="uniform")
        elif self.mode == "full":
            selected_frames = frame_files
        else:
            raise ValueError(f"Unknown mode {self.mode}")

        for f in selected_frames:
            frame_id = int(os.path.splitext(os.path.basename(f))[0].replace("frame", ""))
            frame_path = f

            # --- 2) Load image ---
            img = cv2.imread(frame_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)

            if self.transform:
                img = self.transform(img)
            else:
                img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0

            frames.append(img)

        # --- 3) Load annotation for this clip ---
        ann = self.ann[
            (self.ann.sequence == seq_id) &
            (self.ann.frame == central_frame_num)
        ]

        ann_dict = {
            "frame_id": central_frame_num,
            "boxes": torch.tensor(ann[['x1','y1','x2','y2']].values, dtype=torch.float32),
            "person_actions": torch.tensor(ann['action'].values, dtype=torch.int64),
            "social_activity": torch.tensor(ann['social_activity'].values, dtype=torch.int64),
            "track_ids": torch.tensor(ann['track_id'].values, dtype=torch.int64),
            "group_ids": torch.tensor(ann['group_id'].values, dtype=torch.int64),
            "group_activity": torch.tensor(ann['collective_activity'].values, dtype=torch.int64),
        }

        # --- Convert list -> tensor
        frames = torch.stack(frames)  # [T, 3, H, W]
        frames = frames.permute(1, 0, 2, 3)  # [3, T, H, W]

        return {
            "sequence_id": seq_id,
            "frames": frames,
            "annotations": ann_dict
        }


    def sample_frames(self, frame_paths, num_frames, mode="uniform"):
        n = len(frame_paths)

        if n >= num_frames:
            if mode == "uniform":
                idxs = np.linspace(0, n - 1, num_frames, dtype=int)
            elif mode == "random":
                start = np.random.randint(0, max(1, n - num_frames + 1))
                idxs = range(start, start + num_frames)
        else:
            idxs = list(range(n)) + [n - 1] * (num_frames - n)

        return [frame_paths[i] for i in idxs]
