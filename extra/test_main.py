import cv2

import paths
from social_cad_datahelper import SocialCADDataHelper
from visualizer import Visualizer

datahelper = SocialCADDataHelper(paths.CAD_SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=True)
#!/usr/bin/env python3
"""
Count total number of frame images in Social-CAD sequences.

Assumptions:
- sequences live in paths.CAD_SEQUENCES_DIR (or paths.SEQUENCE_DIR if that's your name)
- each sequence folder is named like: seq01, seq02, ...
- frames inside are PNG files named like: frame0001.png (i.e., frame####.png)

Usage:
  python count_frames_png.py
"""

import os
import re
from collections import defaultdict

import paths  # must define CAD_SEQUENCES_DIR (or SEQUENCE_DIR)

SEQ_DIR_ATTR_CANDIDATES = ["CAD_SEQUENCES_DIR", "SEQUENCE_DIR"]
FRAME_RE = re.compile(r"^frame\d{4}\.png$", re.IGNORECASE)


def get_sequences_dir():
    for attr in SEQ_DIR_ATTR_CANDIDATES:
        if hasattr(paths, attr):
            return getattr(paths, attr)
    raise AttributeError(
        f"paths must define one of: {', '.join(SEQ_DIR_ATTR_CANDIDATES)}"
    )


def count_frames(sequences_dir: str):
    total = 0
    per_seq = defaultdict(int)

    for name in sorted(os.listdir(sequences_dir)):
        seq_path = os.path.join(sequences_dir, name)
        print(seq_path)

        for f in os.listdir(seq_path):
            if f.endswith("jpg"):
                per_seq[name] += 1
                total += 1

    return total, dict(per_seq)


def main():
    sequences_dir = get_sequences_dir()
    total, per_seq = count_frames(sequences_dir)

    print(f"Sequences dir: {sequences_dir}")
    print(f"Total frames (frame####.png): {total}")
    print("Frames per sequence:")
    for seq, cnt in per_seq.items():
        print(f"  {seq}: {cnt}")


if __name__ == "__main__":
    main()

# # get the 1st frame of sequence 44
# print(datahelper.annotations[44][1])
# # this is what's printed
# # [{'frame': 1, 'x1': 575, 'y1': 153, 'x2': 631, 'y2': 265, 'action': 2, 'social_activity': 1, 'track_id': 1, 'group_id': 1, 'sequence': 44}, {'frame': 1, 'x1': 637, 'y1': 161, 'x2': 681, 'y2': 249, 'action': 2, 'social_activity': 1, 'track_id': 2, 'group_id': 2, 'sequence': 44}]
# frame = datahelper.get_frame_data(2, 60)
# cv2.imshow("", frame[0])
# cv2.waitKey(0)
# cv2.destroyAllWindows()
# visualizer = Visualizer(datahelper.annotations, paths.CAD_SEQUENCES_DIR, paths.VISUALIZED_WITH_GROUND_TRUTH_DIR)
# visualizer.save_sequence(12)
# # visualizer.play_sequence(22)
# import cv2
# #
# img = cv2.imread("/home/mehrnaz/my-projects/BC/HAR/data/seq22/frame0008.jpg")   # path to any frame in the dataset
# print(img.shape)
# import os
# import pandas as pd
#
# import paths
#
# # CONFIG ---------------------------
# annotations_dir = paths.SOCIAL_CAD_ANNOTATIONS_DIR  # <-- CHANGE THIS
# cols = [
#     "frame",
#     "x1", "y1", "x2", "y2",
#     "action",
#     "social_activity",
#     "track_id",
#     "group_id"
# ]
# # ----------------------------------
#
# all_dfs = []
#
# print("Loading annotation files...\n")
#
# for file in os.listdir(annotations_dir):
#     if file.endswith(".txt"):
#         path = os.path.join(annotations_dir, file)
#         try:
#             df = pd.read_csv(path, sep="\t", names=cols)
#             df["source_file"] = file
#             all_dfs.append(df)
#         except Exception as e:
#             print(f"Failed to read {file}: {e}")
#
# if not all_dfs:
#     print("No annotation files found.")
#     exit()
#
# # Combine all annotations
# all_annotations = pd.concat(all_dfs, ignore_index=True)
#
# print("\n=== COLUMN VALUE CHECK SUMMARY ===\n")
#
# for col in cols:
#     print(f"--- {col} ---")
#
#     # numeric columns -> show min/max/count unique
#     if pd.api.types.is_numeric_dtype(all_annotations[col]):
#         print(f"min: {all_annotations[col].min()}")
#         print(f"max: {all_annotations[col].max()}")
#         print(f"unique count: {all_annotations[col].nunique()}")
#
#         # if few unique values, print them
#         if all_annotations[col].nunique() <= 20:
#             print("unique values:", sorted(all_annotations[col].unique()))
#         print()
#
#     # non-numeric -> list unique values (limit for safety)
#     else:
#         unique_vals = all_annotations[col].unique()
#         print(f"unique count: {len(unique_vals)}")
#
#         if len(unique_vals) <= 20:
#             print("unique values:", unique_vals)
#         else:
#             print("unique values (first 20 shown):", unique_vals[:20])
#         print()
#
# print("\n=== DONE ===")
import matplotlib.pyplot as plt

ACTION_LABELS = {
    'waiting': 1, 'setting': 2, 'digging': 3, 'falling': 4,
    'spiking': 5, 'blocking': 6, 'jumping': 7, 'moving': 8, 'standing': 9
}
ACTIVITY_LABELS = {
    'r_set': 1, 'r_spike': 2, 'r_pass': 3, 'r-pass': 3,
    'r_winpoint': 4, 'l_winpoint': 5, 'l_pass': 6, 'l-pass': 6,
    'l_spike': 7, 'l-spike': 7, 'l_set': 8
}
labels = ["Right Set" , "Right Spike", "Right Pass", "Right Win-Point", "Left Win-Point", "Left Pass", "Left Spike", "Left Set"]
counts = [644, 623, 801, 295, 367, 826, 642, 632]

# Colors
colors = [ "red" ,"blue", "green", "orange", "purple", "cyan", "yellow", "pink"]

# Plot
plt.figure(figsize=(10, 6))
bars = plt.bar(labels, counts, color=colors, edgecolor="black")

# Add value labels on top
for bar, count in zip(bars, counts):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 10,
        str(count),
        ha="center",
        va="bottom",
        fontsize=10
    )

plt.ylabel("Count")
plt.xlabel("Group Activity Class")
plt.xticks(rotation=30)
plt.ylim(0, 900)
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("volleyball_group_activity_distro.png")

