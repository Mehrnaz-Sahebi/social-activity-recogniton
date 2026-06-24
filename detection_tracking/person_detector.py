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
from datahelper import DataHelper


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


def run_detection_and_evaluation(conf_thresh, min_width_px, iou_thresh):
    """
    Run YOLO detection with given hyperparameters and evaluate against ground truth.
    Returns (TP, FP, FN, F1)
    """
    datahelper = DataHelper(paths.SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=False)
    model = YOLO(paths.YOLO8_PATH)

    NUM_SEQUENCES = conf.NUM_SEQUENCES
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

    # Evaluation
    tp_total = 0
    fp_total = 0
    fn_total = 0

    for (seq_id, frame_num), group in detections.groupby(["sequence", "frame"]):
        gt_group = ground_truth[
            (ground_truth["sequence"] == seq_id) & (ground_truth["frame"] == frame_num)
            ]

        if gt_group.empty:
            fp_total += len(group)
            continue

        img_width = group.iloc[0]["img_width"]
        img_height = group.iloc[0]["img_height"]

        pred_boxes = group.to_dict("records")
        gt_boxes = gt_group.to_dict("records")

        matched_gt = set()
        matched_pred = set()

        for i, pred in enumerate(pred_boxes):
            best_iou = 0.0
            best_gt_idx = -1

            for j, gt in enumerate(gt_boxes):
                if j in matched_gt:
                    continue
                iou = compute_iou(pred, gt, img_width, img_height)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = j

            if best_iou >= iou_thresh:
                tp_total += 1
                matched_pred.add(i)
                matched_gt.add(best_gt_idx)
            else:
                fp_total += 1

        fn_total += len(gt_boxes) - len(matched_gt)

    # Compute metrics
    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0
    recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return tp_total, fp_total, fn_total, f1


def objective(params):
    """
    Objective function for Bayesian optimization.
    Returns negative F1 (because we minimize).
    """
    conf_thresh, min_width_px, iou_thresh = params

    print(f"\nTrying: conf={conf_thresh:.3f}, min_width={min_width_px}, iou={iou_thresh:.3f}")

    tp, fp, fn, f1 = run_detection_and_evaluation(conf_thresh, min_width_px, iou_thresh)

    print(f"  TP={tp}, FP={fp}, FN={fn}, F1={f1:.4f}")

    return -f1  # Negative because we minimize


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
        n_calls=40,  # Number of evaluations
        random_state=42,
        verbose=False
    )

    # Best parameters
    best_conf = result.x[0]
    best_min_width = result.x[1]
    best_iou = result.x[2]
    best_f1 = -result.fun

    print("\n" + "=" * 60)
    print("OPTIMIZATION COMPLETE")
    print("=" * 60)
    print(f"Best confidence threshold: {best_conf:.3f}")
    print(f"Best min width (px): {best_min_width}")
    print(f"Best IoU threshold: {best_iou:.3f}")
    print(f"Best F1 Score: {best_f1:.4f}")
    print("=" * 60)

    # Run final detection with best params and save
    print("\nRunning final detection with best parameters...")
    datahelper = DataHelper(paths.SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=True)
    model = YOLO(paths.YOLO8_PATH)

    NUM_SEQUENCES = conf.NUM_SEQUENCES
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
