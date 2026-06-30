import os
import logging
import cv2
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)

COLS = ["frame", "x1", "y1", "x2", "y2", "action", "group_activity"]

ACTION_LABELS = {
    'waiting': 1, 'setting': 2, 'digging': 3, 'falling': 4,
    'spiking': 5, 'blocking': 6, 'jumping': 7, 'moving': 8, 'standing': 9
}

ACTIVITY_LABELS = {
    'r_set': 1, 'r_spike': 2, 'r_pass': 3, 'r-pass': 3,
    'r_winpoint': 4, 'l_winpoint': 5, 'l_pass': 6, 'l-pass': 6,
    'l_spike': 7, 'l-spike': 7, 'l_set': 8
}


class VolleyballDataHelper:

    def __init__(self, sequences_dir, annotations_dir, csv_name="volleyball_annotations.csv", reload=True):
        """
        Parameters
        ----------
        sequences_dir : str
            Root directory containing sequence folders (0/, 1/, ..., 54/)
        annotations_dir : str
            Directory where the processed CSV will be saved
        csv_name : str
            Name of the processed CSV file
        reload : bool
            If True, re-parse raw annotation files. If False, load from CSV.
        """
        self.sequences_dir = sequences_dir
        self.csv_path = os.path.join(annotations_dir, csv_name)
        self.annotations = None
        self.sequences = []
        self._load_annotations(reload)

    def _load_annotations(self, reload):
        if reload:
            all_rows = []

            for sequence_name in sorted(os.listdir(self.sequences_dir)):
                sequence_dir = os.path.join(self.sequences_dir, sequence_name)
                if not os.path.isdir(sequence_dir) or not sequence_name.isdigit():
                    continue

                sequence_id = int(sequence_name)
                ann_file = os.path.join(sequence_dir, "annotations.txt")

                if not os.path.exists(ann_file):
                    logging.warning(f"No annotations.txt for sequence {sequence_id}")
                    continue

                with open(ann_file, "r") as f:
                    for line in f:
                        rows = self._parse_line(line, sequence_id)
                        all_rows.extend(rows)

            all_annotations_df = pd.DataFrame(all_rows)
            all_annotations_df = all_annotations_df.astype({
                "sequence": "int64", "frame": "int64",
                "x1": "float64", "y1": "float64", "x2": "float64", "y2": "float64",
                "action": "int64", "group_activity": "int64"
            })

            self.summarize_annotations(all_annotations_df, "before")
            # all_annotations_df = self.preprocess_annotations(all_annotations_df)
            # self.summarize_annotations(all_annotations_df, "after")

            all_annotations_df = all_annotations_df.sort_values(["sequence", "frame"]).reset_index(drop=True)

            all_annotations_df.to_csv(self.csv_path, index=False)
            self.sequences = all_annotations_df["sequence"].unique().tolist()
            logging.info(f"Loaded {len(self.sequences)} sequences, saved CSV to {self.csv_path}")

        else:
            all_annotations_df = pd.read_csv(self.csv_path)
            self.sequences = all_annotations_df["sequence"].unique().tolist()

        self.annotations = all_annotations_df

    def _parse_line(self, line, sequence_id):
        parts = line.strip().split()
        if len(parts) < 2:
            return []

        frame_id = int(parts[0].replace(".jpg", ""))
        group_activity = ACTIVITY_LABELS.get(parts[1], -1)

        rows = []
        i = 2
        while i + 4 < len(parts):
            x = float(parts[i])
            y = float(parts[i + 1])
            w = float(parts[i + 2])
            h = float(parts[i + 3])
            action = ACTION_LABELS.get(parts[i + 4], -1)
            rows.append({
                "sequence": sequence_id,
                "frame": frame_id,
                "x1": x,
                "y1": y,
                "x2": x + w,
                "y2": y + h,
                "action": action,
                "group_activity": group_activity
            })
            i += 5

        return rows
    def get_frames_paths_for_seq(self, seq_id):
        frames_paths = []
        frame_ids = []
        seq_dir = os.path.join(self.sequences_dir, f"{seq_id}")

        for file in os.listdir(seq_dir):
            frame_ids.append(file)

        for frame_id in frame_ids:
            frames_paths.append(os.path.join(seq_dir, frame_id, frame_id + ".jpg"))

        frames_paths.sort(
            key=lambda p: int(os.path.basename(p).replace(seq_dir, "").replace("frame", "").replace(".jpg", ""))
        )
        print(f"Frame paths for seq {seq_id}: {len(frames_paths)} were found.")
        return frames_paths

    def get_frames_paths_for_clip(self, sequence_id, frame_id):
        frame_dir = os.path.join(self.sequences_dir, str(sequence_id), str(frame_id))
        frame_files = sorted(
            [os.path.join(frame_dir, f) for f in os.listdir(frame_dir) if f.endswith(".jpg")]
        )

        if len(frame_files) != 41:
            logging.warning(f"Expected 41 frames in {frame_dir}, found {len(frame_files)}")

        return frame_files

    def preprocess_annotations(self, df):
        df = df.copy()

        # Remove invalid labels
        df = df[(df["action"] >= 0) & (df["group_activity"] >= 0)]

        # Remove rows with negative coordinates
        df = df[(df[["x1", "y1", "x2", "y2"]] >= 0).all(axis=1)]

        # Normalize coordinates to [0, 100] using the center frame image dimensions
        processed = []
        for (sequence_id, frame_id), group in df.groupby(["sequence", "frame"]):
            frame_dir = os.path.join(self.sequences_dir, str(sequence_id), str(frame_id))
            center_path = os.path.join(frame_dir, f"{frame_id}.jpg")

            if not os.path.exists(center_path):
                # Fallback: use the middle file
                files = sorted([f for f in os.listdir(frame_dir) if f.endswith(".jpg")])
                if not files:
                    logging.warning(f"No images in {frame_dir}, skipping")
                    continue
                center_path = os.path.join(frame_dir, files[len(files) // 2])

            img = cv2.imread(center_path)
            if img is None:
                logging.warning(f"Could not read {center_path}, skipping")
                continue

            h, w = img.shape[:2]
            group = group.copy()
            group["x1"] = (group["x1"] / w) * 100.0
            group["x2"] = (group["x2"] / w) * 100.0
            group["y1"] = (group["y1"] / h) * 100.0
            group["y2"] = (group["y2"] / h) * 100.0
            group["img_width"] = w
            group["img_height"] = h
            processed.append(group)

        return pd.concat(processed, ignore_index=True)

    def summarize_annotations(self, df, title):
        logging.info(f"--- {title} ---")
        logging.info(f"Sequences: {df['sequence'].nunique()}")
        logging.info(f"Rows: {len(df)}")
        logging.info(f"Unique (sequence, frame) pairs: {df[['sequence','frame']].drop_duplicates().shape[0]}")
        logging.info(f"Rows per action:\n{df['action'].value_counts()}")
        if "group_activity" in df.columns:
            frames_df = df[["sequence", "frame", "group_activity"]].drop_duplicates()
            logging.info(f"Frames per group activity:\n{frames_df['group_activity'].value_counts()}")

    def get_bbox_width_stats_per_sequence(self):
        df = self.annotations.copy()
        df["bbox_width"] = df["x2"] - df["x1"]
        return df.groupby("sequence")["bbox_width"].agg(["min", "max"])
