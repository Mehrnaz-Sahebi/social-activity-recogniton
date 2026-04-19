import os

import torch
from tqdm import tqdm

import conf
import paths
from I3D_feature_extractor import I3DFeatureExtractor
from datareader import SocialCADDataReader
from dataset import SocialCADDataset
import torchvision.transforms as T
from torch.utils.data import DataLoader


use_cached_i3d_outputs = True

datareader = SocialCADDataReader(paths.SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=False)
i3d_transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),  # converts to (C, H, W) and scales to [0,1]
    T.Normalize(mean=[0.45]*3, std=[0.225]*3)
])
dataset = SocialCADDataset(datareader, mode="fixed", num_frames=32, transform=i3d_transform)
i3d_feature_extractor = I3DFeatureExtractor()

def collate_fn(batch):
    return {
        "sequence_id": [b["sequence_id"] for b in batch],
        "frames": torch.stack([b["frames"] for b in batch]),
        "annotations": [b["annotations"] for b in batch],
    }

dataloader = DataLoader(
    dataset,
    batch_size=conf.BATCH_SIZE,
    shuffle=conf.SHUFFLE,
    num_workers=conf.NUM_WORKERS,
    pin_memory=conf.PIN_MEMORY,
    collate_fn=collate_fn,
)
sample = dataset[0]
print(sample["frames"].shape)
print(len(sample["annotations"]))
print(sample["annotations"][0])

with torch.no_grad():
    for batch in dataloader:

        frames = batch["frames"].cuda()  # [B, 3, T, H, W]

        current_4f, current_5c, center_frame = i3d_feature_extractor(frames)

        annotations = batch["annotations"]

        seq_ids = batch["sequence_id"]

        for i in range(frames.shape[0]):

            seq_dir = os.path.join(paths.I3D_OUTPUT_DIR, str(seq_ids[i]))
            os.makedirs(seq_dir, exist_ok=True)

            torch.save(current_4f[i].cpu(), os.path.join(seq_dir, f"4f_{annotations[i][center_frame]['frame_id']:04d}.pth"))
            torch.save(current_5c[i].cpu(), os.path.join(seq_dir, f"5c_{annotations[i][center_frame]['frame_id']:04d}.pth"))

