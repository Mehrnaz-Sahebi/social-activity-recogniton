import os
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

    def _load_annotations(self):
        """
            Loads and parses annotations.

            If reload=True:
                - Reads all .txt annotation files in annotations_dir.
                - Parses per-frame bounding boxes and activity labels.
                - Stores structured annotations in memory.
                - Exports a combined CSV `social_cad_annotations.csv`.

            If reload=False:
                - Loads from the existing CSV instead of parsing raw .txt files.
        """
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
            all_annotations_df = all_annotations_df.sort_values(by=["sequence", "frame"]).reset_index(drop=True)

            all_annotations_df.to_csv(csv_path, index=False)

            logging.info("Loaded {} sequences from {}.".format(len(self.sequences), self.annotations_dir))
            logging.info("Saved all annotations in a csv in '{}'.".format(csv_path))

        else:
            all_annotations_df = pd.read_csv(csv_path)
            for seq_id, seq_df in all_annotations_df.groupby("sequence"):
                self.sequences.append(seq_id)
            print(f"Loaded ground truth: {len(all_annotations_df)} rows")
            logging.info("Reloaded {} sequences from {}.".format(len(self.sequences), csv_path))
        # print(all_annotations_df.head(n=5))
        self.annotations = all_annotations_df


    def load_frame(self, seq_id, frame_id):
        """
            Loads a single frame image and applies preprocessing (if any is defined).

            Parameters
            ----------
            seq_id : int
                ID of the video sequence (e.g. 1 for seq01).
            frame_id : int
                Frame number inside the sequence.

            Returns
            -------
            np.ndarray
                Preprocessed frame.
        """
        frame_path = os.path.join(
            self.sequences_dir,
            "seq" + f"{seq_id:02d}",
            "frame" + f"{frame_id:04d}.jpg"
        )

        return self.preprocess_image(cv2.imread(frame_path))

    def get_frame_data(self, seq_id, frame_id):
        """
            Returns both the preprocessed frame and annotation df for that frame.

            Parameters
            ----------
            seq_id : int
            frame_id : int

            Returns
            -------
            tuple
                (image, annotations_df)
        """

        frame = self.load_frame(seq_id, frame_id)

        people = self.annotations[self.annotations["frame"] == frame_id]
        if len(people) == 0:
            logging.info("No annotations for seq {} frame {}".format(seq_id, frame_id))
        return frame, people

    def load_seq(self, seq_id):
        """
            Loads all frames of a sequence, sorted by frame number.

            Parameters
            ----------
            seq_id : int

            Returns
            -------
            list[dict]
                List of frames where each entry is:
                {
                    "frame_num": int,
                    "frame": np.ndarray
                }
        """
        seq_path = os.path.join(
            self.sequences_dir,
            "seq" + f"{seq_id:02d}",
        )
        sequence = []
        for file in os.listdir(seq_path):
            if not file.endswith(".jpg"):
                continue
            frame_num = (int)(file.split(".")[0].split("e")[1])
            frame_path = os.path.join(seq_path, file)
            frame = self.preprocess_image(cv2.imread(frame_path))
            frame_dic = {"frame_num": frame_num, "frame": frame}
            sequence.append(frame_dic)
        sequence.sort(key=lambda x: x["frame_num"])
        return sequence

    def get_seq_data(self, seq_id):
        """
            Returns all frames + annotation dfs for an entire sequence.

            Parameters
            ----------
            seq_id : int

            Returns
            -------
            tuple
                (list_of_frames, list_of_frame_annotation_dfs)
        """
        sequence = self.load_seq(seq_id)
        frames = []
        frames_data = []
        for frame_dic in sequence:
            frames.append(frame_dic["frame"])
            frames_data.append(self.annotations[self.annotations["frame"] == frame_dic["frame_num"]])
        return frames, frames_data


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

        for i in range(-8, 9):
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
        return frames_paths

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
