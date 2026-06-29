#TODO a huge ass mess. the logic is fine but needs serious refactoring.

import cv2
import numpy as np
import os

import paths
from social_cad_datahelper import SocialCADDataHelper

class Visualizer:

    def __init__(self, annotations, sequences_dir, output_dir):
        self.sequences_dir = sequences_dir
        self.annotations = annotations
        self.output_dir = output_dir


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
        return frame, people

    def save_sequence(self, seq_id):

        seq_dir = os.path.join(self.output_dir, f"seq{seq_id:02d}")
        os.makedirs(seq_dir, exist_ok=True)
        frames = sorted(self.annotations[seq_id].keys())

        for f in frames:
            img = self.visualize_frame(seq_id, f)

            cv2.imwrite(
                os.path.join(seq_dir, f"{f:04d}.jpg"),
                img
            )



    def visualize_frame(self, seq_id, frame_id):

        def color_from_group(group_id):
            np.random.seed(int(group_id))
            color = np.random.randint(0, 255, 3).tolist()
            return tuple(int(c) for c in color)

        frame, people = self.get_frame_data(seq_id, frame_id)

        for p in people:

            x1,y1,x2,y2 = map(int,[p["x1"],p["y1"],p["x2"],p["y2"]])

            group = int(p["group_id"])
            track = int(p["track_id"])
            action = int(p["action"])

            color = color_from_group(group)

            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)

            label = f"G{group} T{track} A{action}"

            cv2.putText(frame,label,
                        (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        1)

        return frame

    def play_sequence(self, seq_id):

        frames = sorted(self.annotations[seq_id].keys())

        for f in frames:

            img = self.visualize_frame(seq_id, f)

            cv2.imshow("sequence {}".format(seq_id), img)

            if cv2.waitKey(30) == 27:
                break

        cv2.destroyAllWindows()

datahelper = SocialCADDataHelper(sequences_dir=paths.CAD_SEQUENCES_DIR, annotations_dir=paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=True)
# visualizer = Visualizer(datahelper.annotations, paths.CAD_SEQUENCES_DIR, paths.VISUALIZED_WITH_GROUND_TRUTH_DIR)
# visualizer.visualize_frame("12",481)
print(datahelper.get_bbox_width_stats_per_sequence())