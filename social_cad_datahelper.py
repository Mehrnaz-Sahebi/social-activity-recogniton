import os
import pandas as pd
import cv2
import logging

import conf
import paths

logging.basicConfig(level=logging.INFO)

cols = [
                "frame",
                "x1", "y1", "x2", "y2",
                "action",
                "social_activity",
                "track_id",
                "group_id",
            ]

PERSON_LABEL_NAMES = [
    "Crossing", "Waiting", "Queueing", "Walking", "Talking",
]
GROUP_LABEL_NAMES = [
    "Crossing", "Waiting", "Queueing", "Walking", "Talking",
]

class SocialCADDataHelper:
    """
        SocialCADDataHelper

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

    def __init__(self, sequences_dir, annotations_dir, csv_name="social_cad_annotations.csv", reload=True):

        self.sequences_dir = sequences_dir
        self.annotations_dir = annotations_dir
        self.csv_name = csv_name
        self.reload = reload

        self.annotations = {}
        self.sequences = []
        self._load_annotations()

    def _load_annotations(self):
        csv_path = os.path.join(self.annotations_dir, self.csv_name)
        all_annotations = []

        if self.reload:
            for file in os.listdir(self.annotations_dir):
                if not file.endswith(".txt"):
                    continue

                seq_id = int(file.split("_")[0])
                path = os.path.join(self.annotations_dir, file)
                df = pd.read_csv(path, sep="\t", names=cols)
                df["sequence"] = seq_id

                all_annotations.append(df)
                self.sequences.append(seq_id)

            all_annotations_df = pd.concat(all_annotations, ignore_index=True)
            # self.summarize_annotations(all_annotations_df, "before")
            # self.get_bbox_width_stats_per_sequence()
            all_annotations_df = self.preprocess_annotation(all_annotations_df)
            # self.summarize_annotations(all_annotations_df, "after")
            all_annotations_df = (
                all_annotations_df.sort_values(by=["sequence", "frame"])
                .reset_index(drop=True)
            )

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

            class_counts_after = all_annotations_df["action"].value_counts().to_dict()
            print("After trimming:", class_counts_after)

            seq_lengths_after = (
                all_annotations_df.groupby("sequence")["frame"]
                .max()
                .sort_index()
            )
            print("Frames per sequence after trimming:")
            print(seq_lengths_after.to_string())

            group_activity = (
                all_annotations_df.groupby(["sequence", "frame"])["action"]
                .agg(lambda x: x.value_counts().idxmax())
                .reset_index(name="group_activity")
            )

            all_annotations_df = all_annotations_df.merge(
                group_activity,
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

    # def get_frames_paths_for_clip(self, clip_id):
    #     frames_paths = []
    #     seq_id = int(self.annotations.iloc[clip_id]["sequence"])
    #     frame_num = int(self.annotations.iloc[clip_id]["frame"])
    #     seq_dir = os.path.join(self.sequences_dir, f"seq{seq_id:02d}")
    #     clip_center_path = os.path.join(seq_dir, f"frame{frame_num:04d}.jpg")
    #
    #     for i in range(-7, 9):
    #         frame_path = os.path.join(seq_dir, f"frame{frame_num+i:04d}.jpg")
    #         if os.path.exists(frame_path):
    #             frames_paths.append(frame_path)
    #         else:
    #             frames_paths.append("empty")
    #
    #     # Find first and last non-empty frames
    #     first_valid = next(f for f in frames_paths if f != "empty")
    #     last_valid = next(f for f in reversed(frames_paths) if f != "empty")
    #
    #     # Fill left empties with first valid frame
    #     for i in range(len(frames_paths)):
    #         if frames_paths[i] == "empty":
    #             frames_paths[i] = first_valid
    #         else:
    #             break
    #
    #     # Fill right empties with last valid frame
    #     for i in range(len(frames_paths) - 1, -1, -1):
    #         if frames_paths[i] == "empty":
    #             frames_paths[i] = last_valid
    #         else:
    #             break
    #
    #     frames_paths.sort(
    #         key=lambda p: int(os.path.basename(p).replace(seq_dir, "").replace("frame", "").replace(".jpg", ""))
    #     )
    #     print(f"Frame paths for clip {clip_id}: {len(frames_paths)} were found. This is seq {seq_id} and frame {frame_num}")
    #     return frame_num, frames_paths

    def get_frames_paths_for_clip(self, seq_id, frame_num):
        frames_paths = []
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
        print(f"Frame paths for clip {seq_id, frame_num}: {len(frames_paths)} were found. This is seq {seq_id} and frame {frame_num}")
        return frames_paths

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
        # na_mask = df["action"] == 1
        # if na_mask.any():
        #     bad_frames = df.loc[na_mask, ["sequence", "frame"]].drop_duplicates()
        #     bad_frame_index = pd.MultiIndex.from_frame(bad_frames)
        #
        #     full_index = pd.MultiIndex.from_arrays([df["sequence"], df["frame"]])
        #     keep_mask = ~full_index.isin(bad_frame_index)
        #     df = df.loc[keep_mask].reset_index(drop=True)

        # -------------------------------------------------------
        # 3) Remove ANY frame that contains negative coords
        #    same logic: drop entire (sequence, frame)
        # -------------------------------------------------------
        # coord_cols = ["x1", "y1", "x2", "y2"]
        # neg_mask = (df[coord_cols] < 0).any(axis=1)
        #
        # if neg_mask.any():
        #     bad_frames = df.loc[neg_mask, ["sequence", "frame"]].drop_duplicates()
        #     bad_frame_index = pd.MultiIndex.from_frame(bad_frames)
        #
        #     full_index = pd.MultiIndex.from_arrays([df["sequence"], df["frame"]])
        #     keep_mask = ~full_index.isin(bad_frame_index)
        #     df = df.loc[keep_mask].reset_index(drop=True)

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


    def summarize_annotations(self, df: pd.DataFrame, title: str = "Summary"):
        # rows = person instances; frames = unique (sequence, frame)
        n_rows = len(df)
        n_frames = df[["sequence", "frame"]].drop_duplicates().shape[0]
        n_seqs = df["sequence"].nunique()

        logging.info("========================================")
        logging.info(title)
        logging.info(f"Sequences: {n_seqs}")
        logging.info(f"Rows (person annotations): {n_rows}")
        logging.info(f"Unique frames (sequence, frame): {n_frames}")

        # Rows per action (person-level distribution)
        if "social_activity" in df.columns:
            rows_per_action = df["social_activity"].value_counts(dropna=False).sort_index()
            logging.info("Rows per action (person-level):")
            logging.info("\n" + rows_per_action.to_string())

        # Frames per group activity (frame-level distribution)
        if "group_activity" in df.columns:
            frames_df = df[["sequence", "frame", "group_activity"]].drop_duplicates()
            frames_per_group = (
                frames_df["group_activity"].value_counts(dropna=False).sort_index()
            )
            logging.info("Unique frames per group_activity (frame-level):")
            logging.info("\n" + frames_per_group.to_string())
        people_per_frame = (
            df.groupby(["sequence", "frame"])
            .size()
            .rename("num_people")
            .reset_index()
        )

        stats = {
            "min_people_per_frame": int(people_per_frame["num_people"].min()),
            "max_people_per_frame": int(people_per_frame["num_people"].max()),
            "mean_people_per_frame": float(people_per_frame["num_people"].mean()),
        }
        logging.info("People per frame statistics:")
        logging.info(f"Min people in a frame: {stats['min_people_per_frame']}")
        logging.info(f"Max people in a frame: {stats['max_people_per_frame']}")
        logging.info(f"Mean people per frame: {stats['mean_people_per_frame']:.2f}")
        logging.info("========================================")

    def get_bbox_width_stats_per_sequence(self):
        """
        Compute min and max bounding-box width for each sequence.

        Returns
        -------
        pandas.DataFrame
            Columns:
            - sequence
            - min_width
            - max_width
        """

        df = self.annotations.copy()

        # compute bbox width
        df["bbox_width"] = df["x2"] - df["x1"]

        stats = (
            df.groupby("sequence")["bbox_width"]
            .agg(min_width="min", max_width="max")
            .reset_index()
            .sort_values("sequence")
        )

        return stats

datahelper = SocialCADDataHelper(paths.CAD_SEQUENCES_DIR, annotations_dir=paths.SOCIAL_CAD_ANNOTATIONS_DIR)