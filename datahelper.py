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

                # all preprocessing is now inside preprocess_annotation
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
            # NOTE: class 1 rows are already removed in preprocess_annotation

            # compute sequence lengths (length = max frame number)
            seq_lengths = all_annotations_df.groupby("sequence")["frame"].max()
            min_len = seq_lengths.min()
            max_allowed_len = 10 * min_len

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
            # -------------------------------
            # COLLECTIVE ACTIVITY
            # -------------------------------
            # For each (sequence, frame), find the most frequent action
            collective_activity = (
                all_annotations_df.groupby(["sequence", "frame"])["action"]
                .agg(lambda x: x.value_counts().idxmax())
                .reset_index(name="collective_activity")
            )

            # merge back into dataframe
            all_annotations_df = all_annotations_df.merge(
                collective_activity,
                on=["sequence", "frame"],
                how="left",
            )

            all_annotations_df.to_csv(csv_path, index=False)

            logging.info(
                f"Loaded {len(self.sequences)} sequences from {self.annotations_dir}"
            )
            logging.info(f"Saved processed annotations CSV in '{csv_path}'")

        else:
            all_annotations_df = pd.read_csv(csv_path)
            # N/A class (1) was already removed on creation, but keep this for safety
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
        print(f"Frame paths for clip {clip_id}: {len(frames_paths)} were found. This is seq {seq_id} and frame {frame_num}")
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
        # mean = [0.485, 0.456, 0.406]
        # std = [0.229, 0.224, 0.225]
        # image = (image - mean) / std
        return image

    def preprocess_annotation(self, df):
        """
        Full preprocessing of a single sequence's annotations.

        Steps:
            - fix dtypes
            - remove frames where action == 1 (N/A class)
              and remove all rows with the same (sequence, frame)
            - remove frames where any coordinate < 0
              and remove all rows with the same (sequence, frame)
            - shift remaining action classes: 2→1, 3→2, ..., 6→5
            - rescale x1, y1, x2, y2 to [0, 100] per sequence using image size

        Parameters
        ----------
        df : pandas.DataFrame
            Raw annotations for one sequence.

        Returns
        -------
        pandas.DataFrame
            Cleaned and normalized annotation DataFrame.
        """

        df = df.copy()

        # -------------------------------------------------------
        # 1) Fix types
        # -------------------------------------------------------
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

        # -------------------------------------------------------
        # 2) Remove frames containing action == 1
        #    AND remove all rows with the same (sequence, frame)
        # -------------------------------------------------------
        na_mask = df["action"] == 1
        if na_mask.any():
            bad_frames = df.loc[na_mask, ["sequence", "frame"]].drop_duplicates()
            bad_frame_index = pd.MultiIndex.from_frame(bad_frames)

            full_index = pd.MultiIndex.from_arrays([df["sequence"], df["frame"]])
            keep_mask = ~full_index.isin(bad_frame_index)
            df = df.loc[keep_mask].reset_index(drop=True)

        # -------------------------------------------------------
        # 3) Remove ANY frame that contains negative coords
        #    same logic: drop entire (sequence, frame)
        # -------------------------------------------------------
        coord_cols = ["x1", "y1", "x2", "y2"]
        neg_mask = (df[coord_cols] < 0).any(axis=1)

        if neg_mask.any():
            bad_frames = df.loc[neg_mask, ["sequence", "frame"]].drop_duplicates()
            bad_frame_index = pd.MultiIndex.from_frame(bad_frames)

            full_index = pd.MultiIndex.from_arrays([df["sequence"], df["frame"]])
            keep_mask = ~full_index.isin(bad_frame_index)
            df = df.loc[keep_mask].reset_index(drop=True)

        # -------------------------------------------------------
        # 4) Now shift action labels:
        #    Remaining classes were 2..6 → subtract 1 → 1..5
        # -------------------------------------------------------
        df["action"] = df["action"] - 1

        # -------------------------------------------------------
        # 5) Save original image size and rescale coordinates to [0, 100]
        # -------------------------------------------------------
        seq_id = int(df["sequence"].iloc[0])
        seq_dir = os.path.join(self.sequences_dir, f"seq{seq_id:02d}")

        # load a sample frame from this sequence
        frame_sample = int(df["frame"].iloc[0])
        frame_path = os.path.join(seq_dir, f"frame{frame_sample:04d}.jpg")

        img = cv2.imread(frame_path)
        if img is None:
            logging.warning(
                f"Could not read image for sequence {seq_id} at {frame_path}; "
                f"skipping coordinate scaling for this sequence."
            )
            return df

        height, width = img.shape[:2]

        # save original dimensions so boxes can be reconstructed later
        df["img_width"] = width
        df["img_height"] = height

        # normalize coordinates to [0, 100]
        df["x1"] = (df["x1"] / width) * 100.0
        df["x2"] = (df["x2"] / width) * 100.0
        df["y1"] = (df["y1"] / height) * 100.0
        df["y2"] = (df["y2"] / height) * 100.0

        return df


