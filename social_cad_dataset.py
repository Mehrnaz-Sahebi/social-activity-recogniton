import os

import torch
from torch.utils.data import Dataset
import cv2
from PIL import Image
import numpy as np
import pandas as pd

from social_cad_datahelper import SocialCADDataHelper


class SocialCADDataset(Dataset):
    def __init__(self,
                 reader: SocialCADDataHelper,
                 num_frames: int = 17,
                 transform=None):
        self.reader = reader
        self.num_frames = num_frames
        self.transform = transform

        self.sequences = reader.sequences
        self.ann = reader.annotations

        self.clips = reader.annotations.copy()[['sequence', 'frame']].drop_duplicates().reset_index(drop=True)

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        seq_id = int(self.clips.iloc[idx]["sequence"])
        frame = int(self.clips.iloc[idx]["frame"])
        frame_files = self.reader.get_frames_paths_for_clip(seq_id, frame)

        frames = []

        selected_frames = frame_files


        for f in selected_frames:
            frame_path = f

            img = cv2.imread(frame_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)

            if self.transform:
                img = self.transform(img)
            else:
                img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0

            frames.append(img)

        ann = self.ann[
            (self.ann.sequence == seq_id) &
            (self.ann.frame == frame)
        ]

        # Separate valid boxes from FN boxes
        valid_mask = ~pd.isna(ann['x1'])
        valid_ann = ann[valid_mask]
        fn_ann = ann[~valid_mask]

        ann_dict = {
            "frame_id": frame,
            "boxes": torch.tensor(valid_ann[['x1', 'y1', 'x2', 'y2']].values, dtype=torch.float32),
            "person_actions": torch.tensor(valid_ann['action'].values, dtype=torch.int64),
            "social_activity": torch.tensor(valid_ann['social_activity'].values, dtype=torch.int64),
            "track_ids": torch.tensor(valid_ann['track_id'].values, dtype=torch.int64),
            "group_ids": torch.tensor(valid_ann['group_id'].values, dtype=torch.int64),
            "group_activity": torch.tensor(valid_ann['group_activity'].values, dtype=torch.int64),
            "scores": torch.tensor(
                valid_ann['score'].values if 'score' in valid_ann.columns
                else np.ones(len(valid_ann)),
                dtype=torch.float32
            ),
            "predicted_group_ids": torch.tensor(
              valid_ann['predicted_group_id'].values if 'predicted_group_id' in valid_ann.columns
                else np.zeros(len(valid_ann)),
                dtype=torch.int64
            ),
            "fn_action_labels": fn_ann['action'].tolist(),  # FN labels for mAP denominator
        }

        frames = torch.stack(frames)  # [T, 3, H, W]
        frames = frames.permute(1, 0, 2, 3)  # [3, T, H, W]

        return {
            "sequence_id": seq_id,
            "frames": frames,
            "annotations": ann_dict
        }
