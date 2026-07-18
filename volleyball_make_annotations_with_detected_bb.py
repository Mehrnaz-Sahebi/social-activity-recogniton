import os
import time
import json

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn_v2,
    FasterRCNN_ResNet50_FPN_V2_Weights,
)
import torchvision.transforms.functional as F
from PIL import Image

import conf
import paths
from volleyball_datahepler import VolleyballDataHelper

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
CONF_THRESH          = 0
NMS_IOU              = 0.5
MAX_DETS_PER_IMAGE   = 40
MIN_WIDTH_PX         = 5
PERSON_CLASS_ID      = 1          # COCO class id for person
IOU_EVAL_THRESH      = 0.5

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def transform(img_pil):
    return F.to_tensor(img_pil)  # PIL -> float tensor scaled to [0,1]; model handles normalization/resize internally

USE_COURT_FILTER  = False
SAVE_DEBUG_IMAGES = True

DEBUG_DIR = os.path.join(paths.DETECTION_RESULTS_DIR, "court_debug")

LOWER_PINK        = np.array([0,  70, 200], dtype=np.uint8)
UPPER_PINK        = np.array([6, 195, 255], dtype=np.uint8)
MORPH_KERNEL_SIZE = 75

OUTPUT_JSON = "volleyball_faster_rcnn_finetuned_results_test.json"

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def bottom_center(box):
    x1, y1, x2, y2 = box
    return (int((x1 + x2) / 2), int(y2))


def get_court_hull(image):
    """image : RGB numpy array"""
    hsv  = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, LOWER_PINK, UPPER_PINK)

    kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), np.uint8)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    margin_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.dilate(mask, margin_kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels <= 1:
        return None, mask

    largest      = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    largest_mask = np.uint8(labels == largest) * 255

    contours, _ = cv2.findContours(largest_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return None, largest_mask

    largest_contour = max(contours, key=cv2.contourArea)
    hull    = cv2.convexHull(largest_contour)
    epsilon = 0.02 * cv2.arcLength(hull, True)
    polygon = cv2.approxPolyDP(hull, epsilon, True)

    if len(polygon) < 4 or len(polygon) > 6:
        polygon = hull

    return polygon, largest_mask


def point_in_court(point, hull):
    if hull is None:
        return True
    return cv2.pointPolygonTest(hull, point, False) >= 0


def save_debug_image(image, hull, kept_boxes, removed_boxes, save_path):
    vis = image.copy()
    if hull is not None:
        cv2.polylines(vis, [hull], True, (0, 255, 0), 3)

    for box in kept_boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(vis, bottom_center(box), 5, (0, 255, 0), -1)

    for box in removed_boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.circle(vis, bottom_center(box), 5, (255, 0, 0), -1)

    cv2.imwrite(save_path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

def frame_id_from_path(img_path: str) -> int:
    return int(os.path.splitext(os.path.basename(img_path))[0])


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
                                    "action", "group_activity"]].copy()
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

                if best_iou >= iou_thresh and best_idx != -1:
                    # TP: use GT metadata + detection coordinates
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
                        "group_activity": gt_row["group_activity"],
                        "detection_type": "TP",
                        "score": det.confidence_score,
                    })
                    total_tp += 1
                    all_scores.append(float(det.confidence_score))
                    all_tp_flags.append(1)
                else:
                    # FP: detection coordinates + metadata = -1
                    all_records.append({
                        "sequence": seq_id,
                        "frame": frame_id,
                        "x1": det.x1,
                        "y1": det.y1,
                        "x2": det.x2,
                        "y2": det.y2,
                        "action": -1,
                        "group_activity": -1,
                        "detection_type": "FP",
                        "score": det.confidence_score,
                    })
                    total_fp += 1
                    all_scores.append(float(det.confidence_score))
                    all_tp_flags.append(0)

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
                        "group_activity": gt_row["group_activity"],
                        "detection_type": "FN",
                        "score": np.nan,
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

    datahelper = VolleyballDataHelper(
        sequences_dir=paths.VOLLEYBALL_SEQUENCES_DIR,
        annotations_dir=paths.VOLLEYBALL_ANNOTATIONS_DIR,
        reload=True,
    )

    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    NUM_CLASSES = 2  # background + person
    CHECKPOINT_PATH = os.path.join(paths.DETECTION_RESULTS_DIR, "frcnn_finetuned.pth")

    model = fasterrcnn_resnet50_fpn_v2(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cuda"))

    model.roi_heads.score_thresh = CONF_THRESH
    model.roi_heads.nms_thresh = NMS_IOU
    model.roi_heads.detections_per_img = MAX_DETS_PER_IMAGE

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device_str)
    model.eval()

    print(f"Device       : {device_str}")
    print(f"Model        : FasterRCNN-ResNet50-FPN-v2 (fine-tuned)")
    print(f"CONF_THRESH  : {CONF_THRESH}")
    print(f"NMS_IOU      : {NMS_IOU}")
    print(f"IOU_EVAL     : {IOU_EVAL_THRESH}")
    print(f"MAX_DET      : {MAX_DETS_PER_IMAGE}")
    print(f"MIN_WIDTH_PX : {MIN_WIDTH_PX}")
    print(f"COURT_FILTER : {USE_COURT_FILTER}")

    records = []
    per_image_times = []
    sequences = conf.VOLLEYBALL_TEST_SEQUENCES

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
            img_np = np.array(img_pil)

            t0 = time.perf_counter()

            if USE_COURT_FILTER:
                hull, court_mask = get_court_hull(img_np)
            else:
                hull = None
                court_mask = None

            # ── Timed region: transform + inference ──
            img_tensor = transform(img_pil).to(device_str)
            with torch.no_grad():
                outputs = model([img_tensor])[0]
            if device_str == "cuda":
                torch.cuda.synchronize()
            per_image_times.append(time.perf_counter() - t0)
            # ──────────────────────────────────────────

            boxes = outputs["boxes"].cpu()
            scores = outputs["scores"].cpu()
            labels = outputs["labels"].cpu()
            kept_boxes = []
            removed_boxes = []

            for box, score, label in zip(boxes, scores, labels):
                if int(label) != PERSON_CLASS_ID:
                    continue
                x1, y1, x2, y2 = box.tolist()
                if (x2 - x1) < MIN_WIDTH_PX:
                    continue
                box_xyxy = (x1, y1, x2, y2)

                if USE_COURT_FILTER:
                    bc = bottom_center(box_xyxy)
                    if not point_in_court(bc, hull):
                        removed_boxes.append(box_xyxy)
                        continue

                kept_boxes.append(box_xyxy)
                records.append({
                    "sequence": seq_id,
                    "frame": frame_id,
                    "x1": (x1 / img_w) * 100,
                    "y1": (y1 / img_h) * 100,
                    "x2": (x2 / img_w) * 100,
                    "y2": (y2 / img_h) * 100,
                    "img_width": img_w,
                    "img_height": img_h,
                    "confidence_score": float(score),
                })

    if not records:
        print("No detections found.")
        return

    df = (pd.DataFrame(records)
          .sort_values(["sequence", "frame"])
          .reset_index(drop=True))

    metrics, eval_df = evaluate(df, datahelper)

    # Save the enriched eval_df
    out_path_eval = os.path.join(paths.VOLLEYBALL_ANNOTATIONS_DIR, "volleyball_annotations_with_detection.csv")
    eval_df.to_csv(out_path_eval, index=False)
    print(f"\nEnriched detections (TP/FP/FN) → {out_path_eval}")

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

    result_json = {
        "configuration": {
            "model":           "FasterRCNN-ResNet50-FPN-v2 (fine-tuned)",
            "conf_thresh":     CONF_THRESH,
            "nms_iou":         NMS_IOU,
            "max_det":         MAX_DETS_PER_IMAGE,
            "min_width_px":    MIN_WIDTH_PX,
            "person_class_id": PERSON_CLASS_ID,
            "iou_eval_thresh": IOU_EVAL_THRESH,
            "court_filter":    USE_COURT_FILTER,
        },
        "device": {
            "cuda_available": torch.cuda.is_available(),
            "device_name":    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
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
