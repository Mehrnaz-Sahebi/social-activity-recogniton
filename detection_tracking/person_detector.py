import os
import re
import pandas as pd
from PIL import Image
from ultralytics import YOLO
from skopt import gp_minimize
from skopt.space import Real, Integer
import numpy as np

import conf
import paths
from social_cad_datahelper import SocialCADDataHelper


def compute_iou(box1, box2, img_width, img_height):
    """
    box1, box2: dict with keys x1, y1, x2, y2 (in percentage)
    Returns IoU in [0, 1]
    """
    x1_a = box1["x1"] * img_width / 100
    y1_a = box1["y1"] * img_height / 100
    x2_a = box1["x2"] * img_width / 100
    y2_a = box1["y2"] * img_height / 100

    x1_b = box2["x1"] * img_width / 100
    y1_b = box2["y1"] * img_height / 100
    x2_b = box2["x2"] * img_width / 100
    y2_b = box2["y2"] * img_height / 100

    x1_i = max(x1_a, x1_b)
    y1_i = max(y1_a, y1_b)
    x2_i = min(x2_a, x2_b)
    y2_i = min(y2_a, y2_b)

    if x2_i < x1_i or y2_i < y1_i:
        return 0.0

    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    area_a = (x2_a - x1_a) * (y2_a - y1_a)
    area_b = (x2_b - x1_b) * (y2_b - y1_b)
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def compute_ap(precisions, recalls):
    """
    Compute Average Precision using the 101-point interpolation (COCO-style).
    precisions, recalls: 1-D arrays sorted by ascending recall.
    """
    precisions = np.array(precisions)
    recalls = np.array(recalls)

    # Append sentinel values
    precisions = np.concatenate(([0.0], precisions, [0.0]))
    recalls = np.concatenate(([0.0], recalls, [1.0]))

    # Make precision monotonically decreasing from right
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    # Integrate using step function (area under PR curve)
    indices = np.where(recalls[1:] != recalls[:-1])[0] + 1
    ap = np.sum((recalls[indices] - recalls[indices - 1]) * precisions[indices])
    return float(ap)


def compute_map(detections_df, ground_truth_df, iou_thresh):
    """
    Compute mAP@iou_thresh for the person class.

    detections_df must have columns:
        frame, x1, y1, x2, y2, sequence, img_width, img_height, confidence_score

    ground_truth_df must have columns:
        frame, x1, y1, x2, y2, sequence, img_width, img_height

    Returns (mAP, precision_at_best_f1, recall_at_best_f1)
    """
    total_gt = len(ground_truth_df)
    if total_gt == 0:
        return 0.0, 0.0, 0.0

    # Sort all detections by confidence descending — this is required for PR curve
    detections_sorted = detections_df.sort_values("confidence_score", ascending=False).reset_index(drop=True)

    # Track which GT boxes have already been matched to avoid double-counting
    # Key: (sequence, frame, gt_index)
    matched_gt = set()

    tp_cumulative = []
    fp_cumulative = []
    tp_running = 0
    fp_running = 0

    for _, det in detections_sorted.iterrows():
        seq_id = det["sequence"]
        frame_num = det["frame"]
        img_width = det["img_width"]
        img_height = det["img_height"]

        gt_group = ground_truth_df[
            (ground_truth_df["sequence"] == seq_id) &
            (ground_truth_df["frame"] == frame_num)
        ]

        if gt_group.empty:
            fp_running += 1
        else:
            gt_boxes = gt_group.reset_index()  # keep original index for tracking

            best_iou = 0.0
            best_gt_key = None

            for _, gt_row in gt_boxes.iterrows():
                gt_key = (seq_id, frame_num, gt_row["index"])
                if gt_key in matched_gt:
                    continue
                iou = compute_iou(det.to_dict(), gt_row.to_dict(), img_width, img_height)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_key = gt_key

            if best_iou >= iou_thresh and best_gt_key is not None:
                tp_running += 1
                matched_gt.add(best_gt_key)
            else:
                fp_running += 1

        tp_cumulative.append(tp_running)
        fp_cumulative.append(fp_running)

    tp_arr = np.array(tp_cumulative)
    fp_arr = np.array(fp_cumulative)

    precisions = tp_arr / (tp_arr + fp_arr + 1e-9)
    recalls = tp_arr / (total_gt + 1e-9)

    ap = compute_ap(precisions.tolist(), recalls.tolist())

    # Also surface precision/recall at the point of best F1 for logging
    f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-9)
    best_idx = int(np.argmax(f1_scores))
    best_precision = float(precisions[best_idx])
    best_recall = float(recalls[best_idx])

    return ap, best_precision, best_recall


def run_detection_and_evaluation(conf_thresh, min_width_px, iou_thresh):
    """
    Run YOLO detection with given hyperparameters and evaluate against ground truth.
    Returns (mAP, precision, recall)
    """
    datahelper = SocialCADDataHelper(paths.CAD_SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=False)
    model = YOLO(paths.YOLO8_PATH)

    NUM_SEQUENCES = conf.CAD_NUM_SEQUENCES
    PERSON_CLASS_ID = 0

    rows = []

    for seq_id in range(1, NUM_SEQUENCES + 1):
        frame_paths = datahelper.get_frames_paths_for_seq(seq_id)

        for img_path in frame_paths:
            filename = os.path.basename(img_path)
            frame_num = int(re.sub(r"[^\d]", "", filename))

            img = Image.open(img_path)
            img_width, img_height = img.size

            results = model(img_path, conf=conf_thresh, iou=0.45, verbose=False)[0]

            for box in results.boxes:
                cls = int(box.cls.item())
                if cls != PERSON_CLASS_ID:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                box_conf = float(box.conf[0])

                box_width = x2 - x1
                if box_width < min_width_px:
                    continue

                rows.append({
                    "frame": frame_num,
                    "x1": round(x1 / img_width * 100, 4),
                    "y1": round(y1 / img_height * 100, 4),
                    "x2": round(x2 / img_width * 100, 4),
                    "y2": round(y2 / img_height * 100, 4),
                    "sequence": seq_id,
                    "img_width": img_width,
                    "img_height": img_height,
                    "confidence_score": box_conf,
                })

    detections = pd.DataFrame(
        rows,
        columns=["frame", "x1", "y1", "x2", "y2", "sequence", "img_width", "img_height", "confidence_score"]
    )

    # Load ground truth
    ground_truth = datahelper.annotations
    gt_cols = ["frame", "x1", "y1", "x2", "y2", "sequence", "img_width", "img_height"]
    ground_truth = ground_truth[gt_cols]

    if detections.empty:
        return 0.0, 0.0, 0.0

    map_score, precision, recall = compute_map(detections, ground_truth, iou_thresh)
    return map_score, precision, recall


def objective(params):
    """
    Objective function for Bayesian optimization.
    Returns negative mAP (because we minimize).
    """
    conf_thresh, min_width_px, iou_thresh = params

    print(f"\nTrying: conf={conf_thresh:.3f}, min_width={min_width_px}, iou={iou_thresh:.3f}")

    map_score, precision, recall = run_detection_and_evaluation(conf_thresh, min_width_px, iou_thresh)

    print(f"  mAP={map_score:.4f}, Precision={precision:.4f}, Recall={recall:.4f}")

    return -map_score  # Negative because we minimize


if __name__ == "__main__":
    print("Starting Bayesian Optimization for hyperparameter tuning...")
    print("This will run ~40 evaluations. Each takes a few minutes.\n")

    # Define search space
    space = [
        Real(0.3, 0.7, name='conf_thresh'),
        Integer(20, 60, name='min_width_px'),
        Real(0.3, 0.7, name='iou_thresh')
    ]

    # Run optimization
    result = gp_minimize(
        objective,
        space,
        n_calls=40,
        random_state=42,
        verbose=False
    )

    # Best parameters
    best_conf = result.x[0]
    best_min_width = result.x[1]
    best_iou = result.x[2]
    best_map = -result.fun

    print("\n" + "=" * 60)
    print("OPTIMIZATION COMPLETE")
    print("=" * 60)
    print(f"Best confidence threshold: {best_conf:.3f}")
    print(f"Best min width (px): {best_min_width}")
    print(f"Best IoU threshold: {best_iou:.3f}")
    print(f"Best mAP: {best_map:.4f}")
    print("=" * 60)

    # Run final detection with best params and save
    print("\nRunning final detection with best parameters...")
    datahelper = SocialCADDataHelper(paths.CAD_SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=True)
    model = YOLO(paths.YOLO8_PATH)

    NUM_SEQUENCES = conf.CAD_NUM_SEQUENCES
    PERSON_CLASS_ID = 0

    rows = []

    for seq_id in range(1, NUM_SEQUENCES + 1):
        frame_paths = datahelper.get_frames_paths_for_seq(seq_id)

        for img_path in frame_paths:
            filename = os.path.basename(img_path)
            frame_num = int(re.sub(r"[^\d]", "", filename))

            img = Image.open(img_path)
            img_width, img_height = img.size

            results = model(img_path, conf=best_conf, iou=0.45, verbose=False)[0]

            for box in results.boxes:
                cls = int(box.cls.item())
                if cls != PERSON_CLASS_ID:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                box_conf = float(box.conf[0])

                box_width = x2 - x1
                if box_width < best_min_width:
                    continue

                rows.append({
                    "frame": frame_num,
                    "x1": round(x1 / img_width * 100, 4),
                    "y1": round(y1 / img_height * 100, 4),
                    "x2": round(x2 / img_width * 100, 4),
                    "y2": round(y2 / img_height * 100, 4),
                    "sequence": seq_id,
                    "img_width": img_width,
                    "img_height": img_height,
                    "confidence_score": box_conf,
                })

    df = pd.DataFrame(
        rows,
        columns=["frame", "x1", "y1", "x2", "y2", "sequence", "img_width", "img_height", "confidence_score"]
    )

    df = df.sort_values(by=["sequence", "frame"]).reset_index(drop=True)
    df.to_csv(os.path.join(paths.TRACKING_RESULTS_DIR, "raw_tracking_results_optimized.csv"), index=False)

    print(f"\nTotal detections: {len(df)}")
    print(f"Saved to: raw_tracking_results_optimized.csv")
