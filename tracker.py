import os
import pandas as pd
from ultralytics import YOLO


class Tracker:
    def __init__(self, model_path, tracking_results_dir, conf=0.3):
        self.model = YOLO(model_path)
        self.tracking_results_dir = tracking_results_dir
        self.conf = conf

    def _extract_frame_id(self, path):
        """
        Extract frame number from filename
        frame0001.jpg -> 1
        """
        name = os.path.basename(path)
        frame_id = int(name.split(".")[0].replace("frame", ""))
        return frame_id

    def track_sequence(self, frame_paths, seq_id):

        results = self.model.track(
            source=frame_paths,
            conf=self.conf,
            tracker="bytetrack.yaml",
            stream=True,
            imgsz=320,
            device="cpu"
        )

        rows = []

        for path, result in zip(frame_paths, results):

            frame_id = self._extract_frame_id(path)

            if result.boxes.id is None:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.cpu().numpy().astype(int)
            classes = result.boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), track_id, cls in zip(boxes, ids, classes):

                if cls != 0:  # keep only person detections
                    continue

                row = {
                    "frame": frame_id,
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x2),
                    "y2": float(y2),

                    "action": -1,
                    "social_activity": -1,
                    "track_id": int(track_id),
                    "group_id": -1,

                    "sequence": seq_id
                }

                rows.append(row)

        return rows

    def save_predictions_for_seq(self, rows, seq_id):
        df = pd.DataFrame(rows)

        # Ensure correct column order
        df = df[[
            "frame",
            "x1", "y1", "x2", "y2",
            "action",
            "social_activity",
            "track_id",
            "group_id",
            "sequence"
        ]]
        csv_path = os.path.join(self.tracking_results_dir, "tracking_results_" + f"seq{seq_id:02d}.csv")
        df.to_csv(csv_path, index=False)
        print(f"Saved predictions to {csv_path}")

    def combine_all_results(self):

        csv_files = [
            f for f in os.listdir(self.tracking_results_dir)
            if f.startswith("tracking_results_seq") and f.endswith(".csv")
        ]

        csv_files = sorted(csv_files)

        dfs = []

        for f in csv_files:
            path = os.path.join(self.tracking_results_dir, f)
            df = pd.read_csv(path)
            dfs.append(df)

        if not dfs:
            print("No tracking result files found.")
            return

        merged_df = pd.concat(dfs, ignore_index=True)

        out_path = os.path.join(self.tracking_results_dir, "tracking_results_all_sequences.csv")

        merged_df.to_csv(out_path, index=False)

        print(f"Merged {len(csv_files)} files → {out_path}")

    def load_all_tracking_results(self):

        path = os.path.join(
            self.tracking_results_dir,
            "tracking_results_all_sequences.csv"
        )

        if not os.path.exists(path):
            print("Merged tracking results file not found.")
            return None

        df = pd.read_csv(path)

        print(f"Loaded merged tracking results: {len(df)} rows")

        return df
