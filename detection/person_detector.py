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


# ── Globals loaded once ──────────────────────────────────────────────────────
_model = None
_datahelper = None
_ground_truth = None


def _ensure_loaded():
    global _model, _datahelper, _ground_truth
    if _model is None:
        print("Loading model and data (once)...")
        _model = YOLO(paths.YOLO8_PATH)
        _datahelper = SocialCADDataHelper(
            paths.CAD_SEQUENCES_DIR,
            paths.SOCIAL_CAD_ANNOTATIONS_DIR,
            reload=False,
        )
        gt_cols = ["frame", "x1", "y1", "x2", "y2", "sequence", "img_width", "img_height"]
        _ground_truth = _datahelper.annotations[gt_cols].copy()


# ── IoU / AP helpers ─────────────────────────────────────────────────────────

def compute_iou(box1, box2, img_width, img_height):
    """
    box1, box2: dicts with x1, y1, x2, y2 in percentage.
    Returns IoU in [0, 1].
    """
    def to_px(b):
        return (
            b["x1"] * img_width / 100,
            b["y1"] * img_height / 100,
            b["x2"] * img_width / 100,
            b["y2"] * img_height / 100,
        )

    x1a, y1a, x2a, y2a = to_px(box1)
    x1b, y1b, x2b, y2b = to_px(box2)

    xi1, yi1 = max(x1a, x1b), max(y1a, y1b)
    xi2, yi2 = min(x2a, x2b), min(y2a, y2b)

    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0

    intersection = (xi2 - xi1) * (yi2 - yi1)
    union = (x2a - x1a) * (y2a - y1a) + (x2b - x1b) * (y2b - y1b) - intersection
    return intersection / union if union > 0 else 0.0


def compute_ap(precisions, recalls):
    """
    COCO-style area-under-PR-curve AP.
    precisions, recalls: 1-D lists sorted by ascending recall.
    """
    p = np.concatenate(([0.0], precisions, [0.0]))
    r = np.concatenate(([0.0], recalls,    [1.0]))

    # Monotone decreasing envelope
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])

    step_idxs = np.where(r[1:] != r[:-1])[0] + 1
    return float(np.sum((r[step_idxs] - r[step_idxs - 1]) * p[step_idxs]))


def compute_map(detections_df, ground_truth_df, iou_thresh):
    """
    Returns (mAP, precision_at_best_f1, recall_at_best_f1, tp, fp, fn).
    """
    total_gt = len(ground_truth_df)
    if total_gt == 0:
        return 0.0, 0.0, 0.0, 0, 0, 0

    detections_sorted = detections_df.sort_values(
        "confidence_score", ascending=False
    ).reset_index(drop=True)

    matched_gt: set = set()
    tp_running = fp_running = 0
    tp_cumulative, fp_cumulative = [], []

    for _, det in detections_sorted.iterrows():
        seq_id    = det["sequence"]
        frame_num = det["frame"]
        img_w     = det["img_width"]
        img_h     = det["img_height"]

        gt_group = ground_truth_df[
            (ground_truth_df["sequence"] == seq_id) &
            (ground_truth_df["frame"] == frame_num)
        ]

        if gt_group.empty:
            fp_running += 1
        else:
            gt_boxes = gt_group.reset_index()
            best_iou, best_key = 0.0, None

            for _, gt_row in gt_boxes.iterrows():
                gt_key = (seq_id, frame_num, gt_row["index"])
                if gt_key in matched_gt:
                    continue
                iou = compute_iou(det.to_dict(), gt_row.to_dict(), img_w, img_h)
                if iou > best_iou:
                    best_iou, best_key = iou, gt_key

            if best_iou >= iou_thresh and best_key is not None:
                tp_running += 1
                matched_gt.add(best_key)
            else:
                fp_running += 1

        tp_cumulative.append(tp_running)
        fp_cumulative.append(fp_running)

    tp_arr = np.array(tp_cumulative, dtype=float)
    fp_arr = np.array(fp_cumulative, dtype=float)

    precisions = tp_arr / (tp_arr + fp_arr + 1e-9)
    recalls    = tp_arr / (total_gt + 1e-9)

    ap = compute_ap(precisions.tolist(), recalls.tolist())

    f1 = 2 * precisions * recalls / (precisions + recalls + 1e-9)
    best = int(np.argmax(f1))

    final_tp = tp_running
    final_fp = fp_running
    final_fn = total_gt - final_tp  # GT boxes that were never matched

    return ap, float(precisions[best]), float(recalls[best]), final_tp, final_fp, final_fn


# ── Detection ────────────────────────────────────────────────────────────────

def run_detection(conf_thresh, min_width_px, nms_iou=0.45):
    """
    Run YOLO person detection and return a detections DataFrame.

    conf_thresh   – YOLO confidence gate
    min_width_px  – drop boxes narrower than this (in absolute pixels)
    nms_iou       – IoU threshold passed to YOLO's NMS (separate from eval IoU)
    """
    _ensure_loaded()
    PERSON_CLASS_ID = 0
    rows = []

    for seq_id in range(1, conf.CAD_NUM_SEQUENCES + 1):
        for img_path in _datahelper.get_frames_paths_for_seq(seq_id):
            filename  = os.path.basename(img_path)
            frame_num = int(re.sub(r"[^\d]", "", filename))

            img = Image.open(img_path)
            img_w, img_h = img.size

            results = _model(img_path, conf=conf_thresh, iou=nms_iou, verbose=False)[0]

            for box in results.boxes:
                if int(box.cls.item()) != PERSON_CLASS_ID:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                if (x2 - x1) < min_width_px:
                    continue

                rows.append({
                    "frame":            frame_num,
                    "x1":               round(x1 / img_w * 100, 4),
                    "y1":               round(y1 / img_h * 100, 4),
                    "x2":               round(x2 / img_w * 100, 4),
                    "y2":               round(y2 / img_h * 100, 4),
                    "sequence":         seq_id,
                    "img_width":        img_w,
                    "img_height":       img_h,
                    "confidence_score": float(box.conf[0]),
                })

    cols = ["frame", "x1", "y1", "x2", "y2", "sequence", "img_width", "img_height", "confidence_score"]
    return pd.DataFrame(rows, columns=cols)


def evaluate(conf_thresh, min_width_px, iou_thresh):
    """Returns (mAP, precision, recall, tp, fp, fn)."""
    detections = run_detection(conf_thresh, min_width_px)
    if detections.empty:
        return 0.0, 0.0, 0.0, 0, 0, 0
    return compute_map(detections, _ground_truth, iou_thresh)


def objective(params):
    conf_thresh, min_width_px, iou_thresh = params
    print(f"\nTrying: conf={conf_thresh:.3f}, min_width={min_width_px}, iou_thresh={iou_thresh:.3f}")

    map_score, precision, recall, tp, fp, fn = evaluate(conf_thresh, min_width_px, iou_thresh)
    print(f"  → mAP={map_score:.4f}  P={precision:.4f}  R={recall:.4f}  TP={tp}  FP={fp}  FN={fn}")

    return -map_score



# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _ensure_loaded()  # warm up before optimization starts

    print("Starting Bayesian Optimization (~40 evaluations)...\n")

    space = [
        Real(0.3,  0.7,  name="conf_thresh"),
        Integer(20, 60,  name="min_width_px"),
        Real(0.3,  0.7,  name="iou_thresh"),
    ]

    result = gp_minimize(
        objective,
        space,
        n_calls=40,
        n_initial_points=12,   # ~30% random, rest GP-guided
        random_state=42,
        verbose=False,
    )

    best_conf      = result.x[0]
    best_min_width = result.x[1]
    best_iou       = result.x[2]
    best_map       = -result.fun

    print("\n" + "=" * 60)
    print("OPTIMIZATION COMPLETE")
    print(f"  conf_thresh : {best_conf:.3f}")
    print(f"  min_width_px: {best_min_width}")
    print(f"  iou_thresh  : {best_iou:.3f}")
    print(f"  best mAP    : {best_map:.4f}")
    print("=" * 60)

    # ── Save final detections with best params ───────────────────────────────
    print("\nRunning final detection with best parameters...")
    df = run_detection(best_conf, best_min_width)
    df = df.sort_values(["sequence", "frame"]).reset_index(drop=True)

    out_path = os.path.join(paths.TRACKING_RESULTS_DIR, "raw_tracking_results_optimized.csv")
    df.to_csv(out_path, index=False)

    print(f"Total detections : {len(df)}")
    print(f"Saved to         : {out_path}")
