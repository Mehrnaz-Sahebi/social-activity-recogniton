import os
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import paths

IOU_THRESHOLDS = np.arange(0.5, 1.0, 0.05)


def compute_iou(box_a, box_b):
    """box: [x1, y1, x2, y2] in [0,100] space"""
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    ix1, iy1 = max(xa1, xb1), max(ya1, yb1)
    ix2, iy2 = min(xa2, xb2), min(ya2, yb2)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (xa2 - xa1) * (ya2 - ya1)
    area_b = (xb2 - xb1) * (yb2 - yb1)
    union = area_a + area_b - inter

    return inter / union if union > 0 else 0.0


def compute_ap(pred_df_sorted, gt_df, iou_thresh):
    """
    Compute AP at a single IoU threshold using the 11-point interpolation.
    pred_df_sorted: all predictions sorted by confidence descending.
    gt_df: all ground truth boxes.
    """
    BOX_COLS = ["x1", "y1", "x2", "y2"]

    # count total GT boxes
    total_gt = len(gt_df)
    if total_gt == 0:
        return 0.0

    # track which GT boxes have been matched already
    # key: (sequence, frame, gt_index)
    matched_gt = set()

    # build a lookup for GT boxes per (sequence, frame)
    gt_grouped = gt_df.groupby(["sequence", "frame"])

    tp_list = []
    fp_list = []

    for _, pred_row in pred_df_sorted.iterrows():
        seq, frame = pred_row["sequence"], pred_row["frame"]
        pred_box = [pred_row[c] for c in BOX_COLS]

        try:
            gt_group = gt_grouped.get_group((seq, frame))
        except KeyError:
            # no GT for this frame → FP
            tp_list.append(0)
            fp_list.append(1)
            continue

        best_iou = -1
        best_idx = -1
        for gt_idx, gt_row in gt_group.iterrows():
            gt_box = [gt_row[c] for c in BOX_COLS]
            iou = compute_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_idx = gt_idx

        key = (seq, frame, best_idx)
        if best_iou >= iou_thresh and key not in matched_gt:
            matched_gt.add(key)
            tp_list.append(1)
            fp_list.append(0)
        else:
            tp_list.append(0)
            fp_list.append(1)

    tp_cumsum = np.cumsum(tp_list)
    fp_cumsum = np.cumsum(fp_list)

    recalls    = tp_cumsum / total_gt
    precisions = tp_cumsum / (tp_cumsum + fp_cumsum)

    # 11-point interpolation
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        prec_at_rec = precisions[recalls >= t]
        ap += np.max(prec_at_rec) if len(prec_at_rec) > 0 else 0.0
    ap /= 11

    return ap


def evaluate(pred_df, gt_df, iou_thresholds=IOU_THRESHOLDS):
    BOX_COLS = ["x1", "y1", "x2", "y2"]

    # sort predictions by confidence descending (needed for AP)
    pred_df_sorted = pred_df.sort_values("confidence_score", ascending=False).reset_index(drop=True)

    # for per-threshold P/R/F1, only use frames present in both
    pred_keys = pred_df[["sequence", "frame"]].drop_duplicates()
    gt_keys   = gt_df[["sequence", "frame"]].drop_duplicates()
    common    = pred_keys.merge(gt_keys, on=["sequence", "frame"])

    results_per_thresh = {}

    for iou_thresh in iou_thresholds:
        total_tp = total_fp = total_fn = 0

        for _, row in common.iterrows():
            seq, frame = row["sequence"], row["frame"]

            preds = pred_df[
                (pred_df["sequence"] == seq) & (pred_df["frame"] == frame)
            ][BOX_COLS].values.tolist()

            gts = gt_df[
                (gt_df["sequence"] == seq) & (gt_df["frame"] == frame)
            ][BOX_COLS].values.tolist()

            if len(preds) == 0:
                total_fn += len(gts)
                continue
            if len(gts) == 0:
                total_fp += len(preds)
                continue

            iou_matrix = np.zeros((len(preds), len(gts)))
            for i, p in enumerate(preds):
                for j, g in enumerate(gts):
                    iou_matrix[i, j] = compute_iou(p, g)

            row_ind, col_ind = linear_sum_assignment(-iou_matrix)
            tp = sum(1 for r, c in zip(row_ind, col_ind) if iou_matrix[r, c] >= iou_thresh)
            total_tp += tp
            total_fp += len(preds) - tp
            total_fn += len(gts) - tp

        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        recall    = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        # true AP using confidence ranking
        ap = compute_ap(pred_df_sorted, gt_df, iou_thresh)

        results_per_thresh[round(iou_thresh, 2)] = {
            "TP":        total_tp,
            "FP":        total_fp,
            "FN":        total_fn,
            "Precision": round(precision, 4),
            "Recall":    round(recall, 4),
            "F1":        round(f1, 4),
            "AP":        round(ap, 4),
        }

    metrics_df = pd.DataFrame(results_per_thresh).T
    metrics_df.index.name = "IoU_thresh"

    map_50    = metrics_df.loc[0.5,  "AP"]
    map_50_95 = metrics_df["AP"].mean()

    return metrics_df, map_50, map_50_95


def build_matched_df(pred_df, gt_df, iou_thresh=0.5):
    """
    Hungarian-match predictions to GT at given IoU threshold.
    Returns matched rows with GT labels carried over.
    """
    BOX_COLS = ["x1", "y1", "x2", "y2"]
    gt_label_cols = [c for c in gt_df.columns if c not in ["sequence", "frame"] + BOX_COLS]

    matched_rows = []

    pred_keys = pred_df[["sequence", "frame"]].drop_duplicates()
    gt_keys = gt_df[["sequence", "frame"]].drop_duplicates()
    common = pred_keys.merge(gt_keys, on=["sequence", "frame"])

    for _, row in common.iterrows():
        seq, frame = row["sequence"], row["frame"]

        preds = pred_df[(pred_df["sequence"] == seq) & (pred_df["frame"] == frame)]
        gts = gt_df[(gt_df["sequence"] == seq) & (gt_df["frame"] == frame)]

        pred_boxes = preds[BOX_COLS].values
        gt_boxes = gts[BOX_COLS].values

        iou_matrix = np.array([[compute_iou(p, g) for g in gt_boxes] for p in pred_boxes])
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)

        for r, c in zip(row_ind, col_ind):
            if iou_matrix[r, c] >= iou_thresh:
                pred_row = preds.iloc[r].to_dict()
                for col in gt_label_cols:
                    pred_row[col] = gts.iloc[c][col]  # no gt_ prefix
                matched_rows.append(pred_row)

    result_df = pd.DataFrame(matched_rows).reset_index(drop=True)

    # reorder: match GT column order, confidence_score last
    gt_col_order = list(gt_df.columns)
    final_cols = gt_col_order + ["confidence_score"]
    result_df = result_df[final_cols]

    return result_df


# ── Load data ──────────────────────────────────────────────────────────────────
pred_df = pd.read_csv(os.path.join(paths.TRACKING_RESULTS_DIR, "raw_tracking_results.csv"))

from social_cad_datahelper import SocialCADDataHelper
dh = SocialCADDataHelper(paths.CAD_SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=False)
gt_df = dh.annotations.copy()

# ── Run evaluation ─────────────────────────────────────────────────────────────
metrics_df, map50, map50_95 = evaluate(pred_df, gt_df)

print(metrics_df.to_string())
print(f"\nmAP@0.5:       {map50:.4f}")
print(f"mAP@0.5:0.95:  {map50_95:.4f}")

metrics_df.to_csv(os.path.join(paths.TRACKING_RESULTS_DIR, "detection_evaluation_metrics.csv"))


matched_df = build_matched_df(pred_df, gt_df, iou_thresh=0.5)
matched_df.to_csv(os.path.join(paths.TRACKING_RESULTS_DIR, "matched_detections.csv"), index=False)
print(f"\nMatched detections saved: {len(matched_df)} rows")
