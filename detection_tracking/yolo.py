# run_yolo_inference.py

import os
import re

import pandas as pd
from PIL import Image
from ultralytics import YOLO

import conf
import paths
from social_cad_datahelper import SocialCADDataHelper

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
CONF_THRESH     = 0.40
NMS_IOU         = 0.45
MIN_WIDTH_PX    = 26
PERSON_CLASS_ID = 0
IOU_EVAL_THRESH = 0.26
MAX_DET = 9

OUTPUT_FILENAME = "raw_tracking_results.csv"


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def frame_id_from_path(img_path: str) -> int:
    match = re.search(r"frame(\d+)\.jpg", os.path.basename(img_path))
    if match is None:
        raise ValueError(f"Cannot parse frame id from: {img_path}")
    return int(match.group(1))


def _box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def evaluate(df_dets: pd.DataFrame, datahelper, iou_thresh: float = IOU_EVAL_THRESH):
    gt_df = datahelper.annotations[["sequence", "frame", "x1", "y1", "x2", "y2"]].copy()

    total_tp = total_fp = total_fn = 0
    all_scores, all_tp_flags = [], []

    for seq_id, seq_det in df_dets.groupby("sequence"):
        seq_gt = gt_df[gt_df["sequence"] == seq_id]

        for frame_id, frame_det in seq_det.groupby("frame"):
            gt_boxes = seq_gt[seq_gt["frame"] == frame_id][["x1", "y1", "x2", "y2"]].values.tolist()
            dets = frame_det.sort_values("confidence_score", ascending=False)

            matched_gt = set()
            for _, det in dets.iterrows():
                det_box = [det.x1, det.y1, det.x2, det.y2]
                best_iou, best_idx = 0.0, -1
                for i, gt in enumerate(gt_boxes):
                    if i in matched_gt:
                        continue
                    iou = _box_iou(det_box, gt)
                    if iou > best_iou:
                        best_iou, best_idx = iou, i

                is_tp = best_iou >= iou_thresh and best_idx != -1
                if is_tp:
                    matched_gt.add(best_idx)
                    total_tp += 1
                else:
                    total_fp += 1
                all_scores.append(float(det.confidence_score))
                all_tp_flags.append(int(is_tp))

            total_fn += len(gt_boxes) - len(matched_gt)

    # AP via 11-point Pascal VOC interpolation
    order = sorted(range(len(all_scores)), key=lambda i: -all_scores[i])
    total_gt = total_tp + total_fn
    tp_cum = fp_cum = 0
    precisions, recalls = [], []
    for i in order:
        tp_cum += all_tp_flags[i]
        fp_cum += 1 - all_tp_flags[i]
        precisions.append(tp_cum / (tp_cum + fp_cum))
        recalls.append(tp_cum / total_gt if total_gt > 0 else 0.0)

    ap = sum(
        max((p for p, r in zip(precisions, recalls) if r >= t), default=0.0)
        for t in [i / 10 for i in range(11)]
    ) / 11

    prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    rec  = total_tp / total_gt              if total_gt               > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec)   if (prec + rec)           > 0 else 0.0

    print(f"\n── Evaluation (IoU ≥ {iou_thresh}) ──────────────")
    print(f"  TP={total_tp}  FP={total_fp}  FN={total_fn}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1        : {f1:.4f}")
    print(f"  AP@{iou_thresh} : {ap:.4f}")

    return {"TP": total_tp, "FP": total_fp, "FN": total_fn,
            "precision": prec, "recall": rec, "f1": f1, "AP": ap}



# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    os.makedirs(paths.TRACKING_RESULTS_DIR, exist_ok=True)

    datahelper = SocialCADDataHelper(
        sequences_dir=paths.CAD_SEQUENCES_DIR,
        annotations_dir=paths.SOCIAL_CAD_ANNOTATIONS_DIR,
        reload=False,
    )
    model = YOLO(paths.YOLO8_PATH)

    records = []

    for seq_id in range(1, conf.CAD_NUM_SEQUENCES + 1):
        frame_paths = datahelper.get_frames_paths_for_seq(seq_id)
        if not frame_paths:
            print(f"[seq {seq_id:02d}] No frames, skipping.")
            continue
        print(f"[seq {seq_id:02d}] {len(frame_paths)} frames …")

        for img_path in frame_paths:
            frame_id = frame_id_from_path(img_path)
            img = Image.open(img_path)
            img_w, img_h = img.size

            for result in model.predict(source=img_path, conf=CONF_THRESH,iou=NMS_IOU, max_det=MAX_DET, verbose=False):
                for box in result.boxes:
                    if int(box.cls.item()) != PERSON_CLASS_ID:
                        continue
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    if (x2 - x1) < MIN_WIDTH_PX:
                        continue
                    records.append({
                        "sequence":         seq_id,
                        "frame":            frame_id,
                        "x1":               (x1 / img_w) * 100,
                        "y1":               (y1 / img_h) * 100,
                        "x2":               (x2 / img_w) * 100,
                        "y2":               (y2 / img_h) * 100,
                        "confidence_score": float(box.conf.item()),
                        "img_width":        img_w,
                        "img_height":       img_h,
                    })

    if not records:
        print("No detections found.")
        return

    df = (pd.DataFrame(records)
          .sort_values(["sequence", "frame"])
          .reset_index(drop=True))

    out_path = os.path.join(paths.TRACKING_RESULTS_DIR, OUTPUT_FILENAME)
    df.to_csv(out_path, index=False)
    print(f"\n{len(df)} detections → {out_path}")

    evaluate(df, datahelper)


if __name__ == "__main__":
    main()
