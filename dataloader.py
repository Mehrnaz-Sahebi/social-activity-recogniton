import os
import pandas as pd
from collections import defaultdict
import cv2
import logging

logging.basicConfig(level=logging.INFO)

class SocialCADDataLoader:

    def __init__(self, sequences_dir, annotations_dir, reload=True):

        self.sequences_dir = sequences_dir
        self.annotations_dir = annotations_dir
        self.reload = reload

        self.annotations = {}
        self.sequences = []

        self._load_annotations()

    def _load_annotations(self):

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
                    frames[row.frame].append(row.to_dict())

                self.annotations[seq_id] = frames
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

            logging.info("Reloaded {} sequences from {}.".format(len(self.sequences),csv_path))


    def load_frame(self, seq_id, frame_id):

        frame_path = os.path.join(
            self.sequences_dir,
            "seq" + f"{seq_id:02d}",
            "frame" + f"{frame_id:04d}.jpg"
        )

        return cv2.imread(frame_path)

    def get_frame_data(self, seq_id, frame_id):

        frame = self.load_frame(seq_id, frame_id)

        people = self.annotations[seq_id].get(frame_id, [])
        if len(people) == 0:
            logging.info("No annotations for seq {} frame {}".format(seq_id, frame_id))
        return frame, people

    def load_seq(self, seq_id):
        seq_path = os.path.join(
            self.sequences_dir,
            "seq" + f"{seq_id:02d}",
        )
        sequence = []
        for file in os.listdir(seq_path):
            if not file.endswith(".jpg"):
                continue
            frame_num = (int) (file.split(".")[0].split("e")[1])
            frame_path = os.path.join(seq_path, file)
            frame = cv2.imread(frame_path)
            frame_dic = {"frame_num": frame_num, "frame": frame}
            sequence.append(frame_dic)
        sequence.sort(key=lambda x: x["frame_num"])
        return sequence

    def get_seq_data(self, seq_id):
        sequence = self.load_seq(seq_id)
        frames = []
        frames_data = []
        for frame_dic in sequence:
            frames.append(frame_dic["frame"])
            frames_data.append(self.annotations[seq_id].get(frame_dic["frame_num"], []))
        return frames, frames_data



