import os

import numpy as np
import pandas as pd
from collections import defaultdict
import cv2
import logging

import paths
from conf import cols

logging.basicConfig(level=logging.INFO)


class DataHelper:
    """
        DataHelper

        A utility class for reading Social-CAD video sequences and their associated
        per-frame annotations. Handles reading raw annotation text files, converting
        them into a DataFrame, preprocessing images, and providing
        easy access to frame-level or sequence-level data.

        Parameters
        ----------
        sequences_dir : str
            Directory containing video sequence folders (e.g., seq01/, seq02/).
        annotations_dir : str
            Directory containing annotation files (*.txt) and/or the exported CSV.
        reload : bool, optional
            If True, annotation text files are parsed and a new CSV is generated.
            If False, annotations are loaded from the saved CSV.

        Attributes
        ----------
        annotations : dict
            dataframe with the columns which are configured in conf.py + a column for sequence id named "sequence"
        sequences : list
            List of available sequence IDs.
    """

    def __init__(self, sequences_dir, annotations_dir, reload=True):

        self.sequences_dir = sequences_dir
        self.annotations_dir = annotations_dir
        self.reload = reload

        self.annotations = {}
        self.sequences = []
        self._load_annotations()

    # def _load_annotations(self):
    #     csv_path = os.path.join(self.annotations_dir, "social_cad_annotations.csv")
    #     all_annotations = []
    #
    #     if self.reload:
    #         for file in os.listdir(self.annotations_dir):
    #             if not file.endswith(".txt"):
    #                 continue
    #
    #             seq_id = int(file.split("_")[0])
    #             path = os.path.join(self.annotations_dir, file)
    #             df = pd.read_csv(path, sep="\t", names=cols)
    #             df["sequence"] = seq_id
    #             df = self.preprocess_annotation(df)
    #             all_annotations.append(df)
    #             self.sequences.append(seq_id)
    #
    #         all_annotations_df = pd.concat(all_annotations, ignore_index=True)
    #         all_annotations_df = (
    #             all_annotations_df.sort_values(by=["sequence", "frame"])
    #             .reset_index(drop=True)
    #         )
    #
    #         # -------------------------------
    #         # BALANCING SECTION
    #         # -------------------------------
    #         # remove the N/A class first (assuming it's coded as 1)
    #         na_class = 1
    #         all_annotations_df = all_annotations_df[
    #             all_annotations_df["action"] != na_class
    #             ]
    #
    #         # count samples per action
    #         class_counts = all_annotations_df["action"].value_counts().to_dict()
    #         print("Before balancing:", class_counts)
    #
    #         min_count = min(class_counts.values())
    #         print(f"Balancing per class to {min_count} samples")
    #
    #         # downsample each class to min_count
    #         balanced_parts = []
    #         rng = np.random.default_rng(seed=42)  # reproducible shuffle
    #
    #         for action, df_class in all_annotations_df.groupby("action"):
    #             if len(df_class) > min_count:
    #                 df_balanced = df_class.sample(n=min_count, random_state=42)
    #             else:
    #                 df_balanced = df_class
    #             balanced_parts.append(df_balanced)
    #
    #         all_annotations_df = pd.concat(balanced_parts).sample(frac=1, random_state=42).reset_index(drop=True)
    #
    #         class_counts_bal = all_annotations_df["action"].value_counts().to_dict()
    #         print("After balancing:", class_counts_bal)
    #         # -------------------------------
    #
    #         all_annotations_df.to_csv(csv_path, index=False)
    #
    #         logging.info(
    #             f"Loaded {len(self.sequences)} sequences from {self.annotations_dir}"
    #         )
    #         logging.info(f"Saved *balanced* annotations CSV in '{csv_path}'")
    #
    #     else:
    #         all_annotations_df = pd.read_csv(csv_path)
    #         all_annotations_df = all_annotations_df[all_annotations_df["action"] != 1]
    #         for seq_id, seq_df in all_annotations_df.groupby("sequence"):
    #             self.sequences.append(seq_id)
    #         logging.info(f"Reloaded {len(self.sequences)} sequences from {csv_path}")
    #
    #     self.annotations = all_annotations_df

    def _load_annotations(self):
        csv_path = os.path.join(self.annotations_dir, "social_cad_annotations.csv")
        all_annotations = []

        if self.reload:
            for file in os.listdir(self.annotations_dir):
                if not file.endswith(".txt"):
                    continue

                seq_id = int(file.split("_")[0])
                path = os.path.join(self.annotations_dir, file)
                df = pd.read_csv(path, sep="\t", names=cols)
                df["sequence"] = seq_id
                df = self.preprocess_annotation(df)
                all_annotations.append(df)
                self.sequences.append(seq_id)

            all_annotations_df = pd.concat(all_annotations, ignore_index=True)
            all_annotations_df = (
                all_annotations_df.sort_values(by=["sequence", "frame"])
                .reset_index(drop=True)
            )

            # -------------------------------
            # SEQUENCE LENGTH NORMALIZATION
            # -------------------------------
            # remove the N/A class first (assuming it's coded as 1)
            na_class = 1
            all_annotations_df = all_annotations_df[
                all_annotations_df["action"] != na_class
                ]

            # compute sequence lengths (length = max frame number)
            seq_lengths = all_annotations_df.groupby("sequence")["frame"].max()
            min_len = seq_lengths.min()
            max_allowed_len = 2 * min_len

            print(f"Shortest sequence length: {min_len}")
            print(f"Max allowed sequence length: {max_allowed_len}")

            # trim sequences longer than allowed length
            trimmed_sequences = []
            for seq_id, seq_df in all_annotations_df.groupby("sequence"):
                trimmed_df = seq_df[seq_df["frame"] <= max_allowed_len]
                trimmed_sequences.append(trimmed_df)

            all_annotations_df = (
                pd.concat(trimmed_sequences, ignore_index=True)
                .sort_values(by=["sequence", "frame"])
                .reset_index(drop=True)
            )

            # -------------------------------
            # PRINT STATS AFTER TRIMMING
            # -------------------------------
            # action distribution
            class_counts_after = all_annotations_df["action"].value_counts().to_dict()
            print("After trimming:", class_counts_after)

            # frames per sequence (length = max frame)
            seq_lengths_after = (
                all_annotations_df.groupby("sequence")["frame"]
                .max()
                .sort_index()
            )
            print("Frames per sequence after trimming:")
            print(seq_lengths_after.to_string())
            # -------------------------------

            all_annotations_df.to_csv(csv_path, index=False)

            logging.info(
                f"Loaded {len(self.sequences)} sequences from {self.annotations_dir}"
            )
            logging.info(f"Saved processed annotations CSV in '{csv_path}'")

        else:
            all_annotations_df = pd.read_csv(csv_path)
            all_annotations_df = all_annotations_df[all_annotations_df["action"] != 1]
            for seq_id, _ in all_annotations_df.groupby("sequence"):
                self.sequences.append(seq_id)

            logging.info(f"Reloaded {len(self.sequences)} sequences from {csv_path}")

        self.annotations = all_annotations_df

    def get_frames_paths_for_seq(self, seq_id):
        frames_paths = []
        seq_dir = os.path.join(self.sequences_dir, f"seq{seq_id:02d}")

        for file in os.listdir(seq_dir):
            if not file.endswith(".jpg"):
                continue

            frame_id = int(file.replace("frame", "").replace(".jpg", ""))
            if frame_id % 10 == 1:
                frames_paths.append(os.path.join(seq_dir, file))

        frames_paths.sort(
            key=lambda p: int(os.path.basename(p).replace(seq_dir, "").replace("frame", "").replace(".jpg", ""))
        )
        print(f"Frame paths for seq {seq_id}: {len(frames_paths)} were found.")
        return frames_paths

    def get_frames_paths_for_clip(self, clip_id):
        frames_paths = []
        seq_id = int(self.annotations.iloc[clip_id]["sequence"])
        frame_num = int(self.annotations.iloc[clip_id]["frame"])
        seq_dir = os.path.join(self.sequences_dir, f"seq{seq_id:02d}")
        clip_center_path = os.path.join(seq_dir, f"frame{frame_num:04d}.jpg")

        for i in range(-7, 9):
            frame_path = os.path.join(seq_dir, f"frame{frame_num+i:04d}.jpg")
            if os.path.exists(frame_path):
                frames_paths.append(frame_path)
            else:
                frames_paths.append("empty")

        # Find first and last non-empty frames
        first_valid = next(f for f in frames_paths if f != "empty")
        last_valid = next(f for f in reversed(frames_paths) if f != "empty")

        # Fill left empties with first valid frame
        for i in range(len(frames_paths)):
            if frames_paths[i] == "empty":
                frames_paths[i] = first_valid
            else:
                break

        # Fill right empties with last valid frame
        for i in range(len(frames_paths) - 1, -1, -1):
            if frames_paths[i] == "empty":
                frames_paths[i] = last_valid
            else:
                break

        frames_paths.sort(
            key=lambda p: int(os.path.basename(p).replace(seq_dir, "").replace("frame", "").replace(".jpg", ""))
        )
        print(f"Frame paths for clip {clip_id}: {len(frames_paths)} were found.")
        return frame_num, frames_paths

    def get_detection_predictions(self):
        return pd.read_csv(os.path.join(paths.RESULTS_DIR, "fake_tracking_results.csv"))

    def preprocess_image(self, image):
        """
            Applies normalization and color conversion to a loaded image.

            Steps:
                - convert BGR → RGB
                - convert to float32
                - scale to [0, 1]
                - normalize with ImageNet mean/std

            Parameters
            ----------
            image : np.ndarray

            Returns
            -------
            np.ndarray
                Preprocessed image tensor.
        """
        # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # image = image.astype("float32") / 255.0
        # # img = cv2.resize(img, (new_W, new_H))
        # mean = [0.485, 0.456, 0.406]
        # std = [0.229, 0.224, 0.225]
        #
        # image = (image - mean) / std
        return image

    def preprocess_annotation(self, df):
        """
        Converts annotation columns into consistent numerical types.

        Parameters
        ----------
        df : pandas.DataFrame
            Raw annotations.

        Returns
        -------
        pandas.DataFrame
            Cleaned and typed annotation DataFrame.
        """

        df = df.copy()

        df = df.astype({
            "frame": "int64",
            "x1": "float64",
            "y1": "float64",
            "x2": "float64",
            "y2": "float64",
            "action": "int64",
            "social_activity": "int64",
            "track_id": "int64",
            "group_id": "int64",
            "sequence": "int64",
        })

        return df
