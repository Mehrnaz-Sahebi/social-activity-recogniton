from ultralytics import YOLO

import paths


class Tracker:

    def __init__(self, model_path=paths.YOLO8_PATH, conf=0.3):

        self.model = YOLO(model_path)
        self.conf = conf


    def track_sequence(self, frames):

        results = self.model.track(
            source=frames,
            conf=self.conf,
            tracker="bytetrack.yaml",
            stream=True
        )

        tracks = []

        for frame_idx, result in enumerate(results):

            if result.boxes.id is None:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.cpu().numpy().astype(int)
            classes = result.boxes.cls.cpu().numpy().astype(int)

            for box, track_id, cls in zip(boxes, ids, classes):

                if cls != 0:  # class 0 = person
                    continue

                x1, y1, x2, y2 = box

                tracks.append({
                    "frame": frame_idx,
                    "track_id": track_id,
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x2),
                    "y2": float(y2)
                })

        return tracks
