import os
import re
import pandas as pd
from PIL import Image
from ultralytics import YOLO

import conf
import paths
from datahelper import DataHelper

datahelper = DataHelper(paths.SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=True)

model = YOLO(paths.YOLO8_PATH)

NUM_SEQUENCES = conf.NUM_SEQUENCES
PERSON_CLASS_ID = 0

rows = []

for seq_id in range(1, NUM_SEQUENCES + 1):
    frame_paths = datahelper.get_frames_paths_for_seq(seq_id)

    for img_path in frame_paths:
        filename = os.path.basename(img_path)
        frame_num = int(re.sub(r"[^\d]", "", filename))  # extract digits from e.g. "frame0001.jpg"

        img = Image.open(img_path)
        img_width, img_height = img.size

        results = model(img_path,conf=0.3, iou=0.45, verbose=False)[0]

        for box in results.boxes:
            cls = int(box.cls.item())
            if cls != PERSON_CLASS_ID:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])

            rows.append({
                "frame":      frame_num,
                "x1":         round(x1 / img_width  * 100, 4),
                "y1":         round(y1 / img_height * 100, 4),
                "x2":         round(x2 / img_width  * 100, 4),
                "y2":         round(y2 / img_height * 100, 4),
                "sequence":   seq_id,
                "img_width":  img_width,
                "img_height": img_height,
                "confidence_score": conf,
            })

df = pd.DataFrame(rows, columns=["frame", "x1", "y1", "x2", "y2", "sequence", "img_width", "img_height", "confidence_score"])
df = (
                df.sort_values(by=["sequence", "frame"])
                .reset_index(drop=True)
            )
df.to_csv(os.path.join(paths.TRACKING_RESULTS_DIR, "raw_tracking_results.csv"), index=False)
print(f"Total detections: {len(df)}")
