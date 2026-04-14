import os
import pandas as pd
from collections import defaultdict
import cv2
import logging

logging.basicConfig(level=logging.INFO)


class SocialCADDataLoader:
    """
        SocialCADDataLoader

        A utility class for loading Social-CAD video sequences and their associated
        per-frame annotations. Handles reading raw annotation text files, converting
        them into a structured dictionary format, preprocessing images, and providing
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
            Nested dictionary with structure:
                annotations[seq_id][frame_id] = [list_of_person_annotation_dicts]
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
            cols = [
                "frame",
                "x1", "y1", "x2", "y2",
                "action",
                "social_activity",
                "track_id",
                "group_id"
            ]
            for file in os.listdir(self.annotations_dir):
                if not file.endswith(".txt"):
                    continue

                seq_id = file.split("_")[0]
                path = os.path.join(self.annotations_dir, file)
                df = pd.read_csv(path, sep="\t", names=cols)

                # add sequence id column
                df["sequence"] = seq_id

                # store for csv export
                all_annotations.append(df)

                # group annotations by frame
                frames = defaultdict(list)

                for _, row in df.iterrows():
                    frames[row.frame].append(self.preprocess_annotation(row.to_dict()))

                self.annotations[int(seq_id)] = frames
                self.sequences.append(seq_id)

            # combine all annotation files
            all_annotations_df = pd.concat(all_annotations, ignore_index=True)

            # save csv
            all_annotations_df.to_csv(csv_path, index=False)

            logging.info("Loaded {} sequences from {}.".format(len(self.sequences), self.annotations_dir))
            logging.info("Saved all annotations in a csv in '{}'.".format(csv_path))

        else:
            all_annotations_df = pd.read_csv(csv_path)
            for seq_id, seq_df in all_annotations_df.groupby("sequence"):
                frames = defaultdict(list)
                # group inside the sequence
                for frame_id, frame_df in seq_df.groupby("frame"):
                    # convert rows to dictionaries for easy access
                    frames[frame_id] = frame_df.to_dict("records")

                self.annotations[seq_id] = frames
                self.sequences.append(seq_id)

            logging.info("Reloaded {} sequences from {}.".format(len(self.sequences), csv_path))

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
            Returns both the preprocessed frame and annotation list for that frame.

            Parameters
            ----------
            seq_id : int
            frame_id : int

            Returns
            -------
            tuple
                (image, list_of_annotations)
        """

        frame = self.load_frame(seq_id, frame_id)

        people = self.annotations[seq_id].get(frame_id, [])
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
            Returns all frames + annotation lists for an entire sequence.

            Parameters
            ----------
            seq_id : int

            Returns
            -------
            tuple
                (list_of_frames, list_of_frame_annotation_lists)
        """
        sequence = self.load_seq(seq_id)
        frames = []
        frames_data = []
        for frame_dic in sequence:
            frames.append(frame_dic["frame"])
            frames_data.append(self.annotations[seq_id].get(frame_dic["frame_num"], []))
        return frames, frames_data

    import os
    import re

    def get_frames_paths_for_seq(self, seq_id):
        frames_paths = []
        seq_dir = os.path.join(self.sequences_dir, f"seq{seq_id:02d}")

        for file in os.listdir(seq_dir):
            if not file.endswith(".jpg"):
                continue

            frame_id = int(file.replace("frame", "").replace(".jpg", ""))
            if frame_id % 2 == 1:
                frames_paths.append(os.path.join(seq_dir, file))
            # frames_paths.append(os.path.join(seq_dir, file))

        frames_paths.sort(
            key=lambda p: int(os.path.basename(p).replace(seq_dir, "").replace("frame", "").replace(".jpg", ""))
        )

        return frames_paths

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
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype("float32") / 255.0
        # img = cv2.resize(img, (new_W, new_H))
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

        image = (image - mean) / std
        return image

    def preprocess_annotation(self, person_annotation):
        """
            Converts annotation values into consistent numerical types.

            Parameters
            ----------
            person_annotation : dict
                Raw annotation row read from DataFrame.

            Returns
            -------
            dict
                Cleaned and typed annotation dictionary.
        """
        person_annotation["frame"] = int(person_annotation["frame"])
        person_annotation["x1"] = float(person_annotation["x1"])
        person_annotation["y1"] = float(person_annotation["y1"])
        person_annotation["x2"] = float(person_annotation["x2"])
        person_annotation["y2"] = float(person_annotation["y2"])

        person_annotation["action"] = int(person_annotation["action"])
        person_annotation["social_activity"] = int(person_annotation["social_activity"])
        person_annotation["track_id"] = int(person_annotation["track_id"])
        person_annotation["group_id"] = int(person_annotation["group_id"])

        return person_annotation

    def load_all_tracking_results(self):

        csv_path = os.path.join(self.annotations_dir, "social_cad_annotations.csv")

        if not os.path.exists(csv_path):
            print("gt not found.")
            return None

        df = pd.read_csv(csv_path)

        print(f"Loaded gt: {len(df)} rows")

        # Return only rows where frame % 10 == 1
        df = df[df['frame'] % 10 == 1]

        # print(f"Filtered rows (frame % 10 == 1): {len(df)} rows")

        return df