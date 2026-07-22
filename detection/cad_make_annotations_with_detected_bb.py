# run_yolo_inference.py

import os
import re
import numpy as np
import pandas as pd
import torch
from PIL import Image
from ultralytics import YOLO

import conf
import paths
from social_cad_datahelper import SocialCADDataHelper

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
# yolov11m
CONF_THRESH     = 0
NMS_IOU         = 0.45
MIN_WIDTH_PX    = 26
PERSON_CLASS_ID = 0
IOU_EVAL_THRESH = 0.3
MAX_DET = 9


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

def compute_ap_all_points(precisions, recalls):
    if len(precisions) == 0:
        return 0.0

    precisions = np.asarray(precisions)
    recalls = np.asarray(recalls)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))

    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    changed = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[changed + 1] - mrec[changed]) * mpre[changed + 1])
    return float(ap)

def evaluate(df_dets: pd.DataFrame, datahelper, iou_thresh: float = IOU_EVAL_THRESH):
    gt_df = datahelper.annotations[["sequence", "frame", "x1", "y1", "x2", "y2",
                                    "action", "social_activity", "track_id",
                                    "group_id", "group_activity", "img_width", "img_height"]].copy()
    all_records = []

    total_tp = total_fp = total_fn = 0
    all_scores, all_tp_flags = [], []

    for seq_id, seq_det in df_dets.groupby("sequence"):
        seq_gt = gt_df[gt_df["sequence"] == seq_id]

        for frame_id, frame_det in seq_det.groupby("frame"):
            gt_rows = seq_gt[seq_gt["frame"] == frame_id]
            gt_boxes = gt_rows[["x1", "y1", "x2", "y2"]].values.tolist()
            dets = frame_det

            matched_gt = set()

            # Process detections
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

                # record score + tp/fp flag for PR curve
                all_scores.append(det.score)
                all_tp_flags.append(1 if is_tp else 0)

                if is_tp:
                    matched_gt.add(best_idx)
                    gt_row = gt_rows.iloc[best_idx]
                    all_records.append({
                        "sequence": seq_id,
                        "frame": frame_id,
                        "x1": det.x1,
                        "y1": det.y1,
                        "x2": det.x2,
                        "y2": det.y2,
                        "action": gt_row["action"],
                        "social_activity": gt_row["social_activity"],
                        "track_id": gt_row["track_id"],
                        "group_id": gt_row["group_id"],
                        "group_activity": gt_row["group_activity"],
                        "img_width": gt_row["img_width"],
                        "img_height": gt_row["img_height"],
                        "detection_type": "TP",
                        "score": det.score,  # ADD
                    })
                    total_tp += 1
                else:
                    all_records.append({
                        "sequence": seq_id,
                        "frame": frame_id,
                        "x1": det.x1,
                        "y1": det.y1,
                        "x2": det.x2,
                        "y2": det.y2,
                        "action": -1,
                        "social_activity": -1,
                        "track_id": -1,
                        "group_id": -1,
                        "group_activity": -1,
                        "img_width": -1,
                        "img_height": -1,
                        "detection_type": "FP",
                        "score": det.score,  # ADD
                    })
                    total_fp += 1

            # FN: unmatched GT boxes
            for i, gt_row in gt_rows.iterrows():
                if gt_rows.index.get_loc(i) not in matched_gt:
                    all_records.append({
                        "sequence": seq_id,
                        "frame": frame_id,
                        "x1": np.nan,
                        "y1": np.nan,
                        "x2": np.nan,
                        "y2": np.nan,
                        "action": gt_row["action"],
                        "social_activity": gt_row["social_activity"],
                        "track_id": gt_row["track_id"],
                        "group_id": gt_row["group_id"],
                        "group_activity": gt_row["group_activity"],
                        "img_width": gt_row["img_width"],
                        "img_height": gt_row["img_height"],
                        "detection_type": "FN",
                        "score": np.nan,  # ADD — no detection, no score
                    })
                    total_fn += 1

    order = sorted(range(len(all_scores)), key=lambda i: -all_scores[i])
    total_gt = total_tp + total_fn
    tp_cum = fp_cum = 0
    precisions, recalls = [], []
    for i in order:
        tp_cum += all_tp_flags[i]
        fp_cum += 1 - all_tp_flags[i]
        precisions.append(tp_cum / (tp_cum + fp_cum))
        recalls.append(tp_cum / total_gt if total_gt > 0 else 0.0)

    ap = compute_ap_all_points(precisions, recalls)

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
            "precision": prec, "recall": rec, "f1": f1, "AP": ap}, pd.DataFrame(all_records)



# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    os.makedirs(paths.DETECTION_RESULTS_DIR, exist_ok=True)

    datahelper = SocialCADDataHelper(
        sequences_dir=paths.CAD_SEQUENCES_DIR,
        annotations_dir=paths.SOCIAL_CAD_ANNOTATIONS_DIR,
        reload=True,
    )
    model = YOLO(paths.YOLO8_PATH)

    device_str = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device       : {device_str}")
    print(f"Model        : {paths.YOLO8_PATH}")
    print(f"CONF_THRESH  : {CONF_THRESH}")
    print(f"NMS_IOU      : {NMS_IOU}")
    print(f"IOU_EVAL     : {IOU_EVAL_THRESH}")
    print(f"MAX_DET      : {MAX_DET}")
    print(f"MIN_WIDTH_PX : {MIN_WIDTH_PX}")

    records = []
    sequences = conf.CAD_TEST_SEQUENCES
    for seq_id in sequences:
        frame_paths = datahelper.get_frames_paths_for_seq(seq_id)
        if not frame_paths:
            print(f"[seq {seq_id:02d}] No frames, skipping.")
            continue
        print(f"[seq {seq_id:02d}] {len(frame_paths)} frames …")

        for img_path in frame_paths:
            frame_id = frame_id_from_path(img_path)
            img = Image.open(img_path)
            img_w, img_h = img.size

            for result in model.predict(
                source=img_path,
                conf=CONF_THRESH,
                iou=NMS_IOU,
                max_det=MAX_DET,
                verbose=False,
            ):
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
                        "img_width":        img_w,
                        "img_height":       img_h,
                        "score":            float(box.conf.item()),
                    })

    if not records:
        print("No detections found.")


    df = (pd.DataFrame(records)
          .sort_values(["sequence", "frame"])
          .reset_index(drop=True))


    metrics, eval_df = evaluate(df, datahelper)

    # Apply datahelper post-processing
    na_mask = eval_df["action"] == 0
    if na_mask.any():
        bad_frames = eval_df.loc[na_mask, ["sequence", "frame"]].drop_duplicates()
        bad_frame_index = pd.MultiIndex.from_frame(bad_frames)
        full_index = pd.MultiIndex.from_arrays([eval_df["sequence"], eval_df["frame"]])
        keep_mask = ~full_index.isin(bad_frame_index)
        eval_df = eval_df.loc[keep_mask].reset_index(drop=True)

    # Save the enriched eval_df instead of df
    out_path_eval = os.path.join(paths.SOCIAL_CAD_ANNOTATIONS_DIR, "social_cad_annotations_with_detection.csv")
    eval_df.to_csv(out_path_eval, index=False)
    print(f"\nEnriched detections (TP/FP/FN) → {out_path_eval}")


if __name__ == "__main__":
    main()
