# run_faster_rcnn_inference.py

import os
import re
import json
import time

import numpy as np
import pandas as pd
import torch
import torchvision
print(torchvision.__version__)
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn_v2,
    FasterRCNN_ResNet50_FPN_V2_Weights,
)
from PIL import Image

import conf
import paths
from social_cad_datahelper import SocialCADDataHelper

#──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
CONF_THRESH          = 0
NMS_IOU              = 0.45
MAX_DETS_PER_IMAGE   = 9
MIN_WIDTH_PX         = 26
PERSON_CLASS_ID      = 1
IOU_EVAL_THRESH      = 0.3

INCLUDE_SPLITS = "test"
# INCLUDE_SPLITS = "train"
# INCLUDE_SPLITS = "all"

OUTPUT_FILENAME = "CAD_faster_rcnn_detection_results_" + INCLUDE_SPLITS + ".csv"
OUTPUT_JSON     = "CAD_faster_rcnn_detection_results_" + INCLUDE_SPLITS + ".json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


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
            "precision": prec, "recall": rec, "f1": f1, "AP": ap}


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

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model = fasterrcnn_resnet50_fpn_v2(weights=weights)

    model.roi_heads.score_thresh       = CONF_THRESH
    model.roi_heads.nms_thresh         = NMS_IOU
    model.roi_heads.detections_per_img = MAX_DETS_PER_IMAGE
    print("ROI score thresh:", model.roi_heads.score_thresh)
    print("ROI NMS:", model.roi_heads.nms_thresh)
    print("ROI max dets:", model.roi_heads.detections_per_img)
    print("RPN NMS:", model.rpn.nms_thresh)

    model.to(DEVICE)
    model.eval()

    transform = weights.transforms()

    records = []
    per_image_times = []
    sequences = []
    if INCLUDE_SPLITS == "test":
        sequences = conf.CAD_TEST_SEQUENCES
    elif INCLUDE_SPLITS == "train":
        sequences = conf.CAD_TRAIN_SEQUENCES
    elif INCLUDE_SPLITS == "all":
        sequences = np.arange(1, conf.CAD_NUM_SEQUENCES + 1).tolist()

    for seq_id in sequences:
        frame_paths = datahelper.get_frames_paths_for_seq(seq_id)
        if not frame_paths:
            print(f"[seq {seq_id:02d}] No frames, skipping.")
            continue
        print(f"[seq {seq_id:02d}] {len(frame_paths)} frames …")

        for img_path in frame_paths:
            frame_id = frame_id_from_path(img_path)
            img_pil = Image.open(img_path).convert("RGB")
            img_w, img_h = img_pil.size

            # Time from preprocessing through inference (mirrors YOLO timing scope)
            t0 = time.perf_counter()
            img_tensor = transform(img_pil).to(DEVICE)
            with torch.no_grad():
                outputs = model([img_tensor])[0]
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            per_image_times.append(time.perf_counter() - t0)

            boxes  = outputs["boxes"].cpu()
            scores = outputs["scores"].cpu()
            labels = outputs["labels"].cpu()

            for box, score, label in zip(boxes, scores, labels):
                if int(label) != PERSON_CLASS_ID:
                    continue
                x1, y1, x2, y2 = box.tolist()
                if (x2 - x1) < MIN_WIDTH_PX:
                    continue
                records.append({
                    "sequence":         seq_id,
                    "frame":            frame_id,
                    "x1":               (x1 / img_w) * 100,
                    "y1":               (y1 / img_h) * 100,
                    "x2":               (x2 / img_w) * 100,
                    "y2":               (y2 / img_h) * 100,
                    "confidence_score": float(score),
                    "img_width":        img_w,
                    "img_height":       img_h,
                })

    if not records:
        print("No detections found.")
        return

    df = (pd.DataFrame(records)
          .sort_values(["sequence", "frame"])
          .reset_index(drop=True))

    out_path = os.path.join(paths.DETECTION_RESULTS_DIR, OUTPUT_FILENAME)
    df.to_csv(out_path, index=False)
    print(f"\n{len(df)} detections → {out_path}")

    metrics = evaluate(df, datahelper)

    # Time stats
    total_time = sum(per_image_times)
    mean_time = total_time / len(per_image_times)
    min_time = min(per_image_times)
    max_time = max(per_image_times)
    std_time = float(np.std(per_image_times))
    fps = 1.0 / mean_time if mean_time > 0 else float("inf")

    print(f"\n── Inference Time ────────────────────────────")
    print(f"  Total : {total_time:.4f} s")
    print(f"  Mean  : {mean_time:.4f} s/image")
    print(f"  Std/image  : {std_time * 1000:.2f} ms")
    print(f"  Min   : {min_time:.4f} s/image")
    print(f"  Max   : {max_time:.4f} s/image")
    print(f"  FPS   : {fps:.2f} images/s")

    # Export JSON
    result_json = {
        "configuration": {
            "model": "FasterRCNN-ResNet50-FPN-v2",
            "weights": "COCO_V1",
            "conf_thresh": CONF_THRESH,
            "nms_iou": NMS_IOU,
            "max_det": MAX_DETS_PER_IMAGE,
            "min_width_px": MIN_WIDTH_PX,
            "person_class_id": PERSON_CLASS_ID,
            "iou_eval_thresh": IOU_EVAL_THRESH,
        },
        "device": {
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        },
        "metrics": metrics,
        "inference_time": {
            "total_seconds":           round(total_time, 6),
            "mean_seconds_per_image":  round(mean_time,  6),
            "std_seconds_per_image":   round(std_time,   6),
            "min_seconds_per_image":   round(min_time,   6),
            "max_seconds_per_image":   round(max_time,   6),
            "fps":                     round(fps, 4),
            "num_images":              len(per_image_times),
        },
    }

    json_path = os.path.join(paths.DETECTION_RESULTS_DIR, OUTPUT_JSON)
    with open(json_path, "w") as f:
        json.dump(result_json, f, indent=2)
    print(f"\nResults exported → {json_path}")


if __name__ == "__main__":
    main()
