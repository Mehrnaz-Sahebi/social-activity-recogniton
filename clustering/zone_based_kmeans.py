import os.path
import time

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.optimize import linear_sum_assignment

import conf
import paths
from social_cad_datahelper import SocialCADDataHelper


def detect_zones(frame_df, fallback_zones=2):
    data = frame_df.copy()

    data["foot_y"] = data["y2"]
    data["width"] = data["x2"] - data["x1"]

    data = data.sort_values("foot_y")
    y = data["foot_y"].values
    w = data["width"].values

    dividers = []

    if len(y) > 1:
        for i in range(len(y) - 1):
            gap = y[i + 1] - y[i]
            avg_adjacent_width = (w[i] + w[i + 1]) / 2
            threshold = 0.5 * avg_adjacent_width

            if gap > threshold:
                dividers.append((y[i] + y[i + 1]) / 2)

        if len(dividers) < 2 and len(y) > 1:
            y_min, y_max = y.min(), y.max()
            dividers = list(np.linspace(y_min, y_max, fallback_zones + 1)[1:-1])

    zones = np.zeros(len(data), dtype=int)
    for i, d in enumerate(dividers):
        zones[y > d] = i + 1

    data["zone"] = zones
    return data["zone"].reindex(frame_df.index)


def choose_kmeans_k_silhouette(frame_zone_df, max_k=4):
    n = len(frame_zone_df)

    if n <= 2:
        return 1, {}

    points = frame_zone_df[["cx", "cy"]].values

    max_valid_k = min(max_k, n - 1)

    best_k = 2
    best_score = -1
    scores = {}

    for k in range(2, max_valid_k + 1):

        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(points)

        score = silhouette_score(points, labels)

        scores[k] = score

        if score > best_score:
            best_score = score
            best_k = k

    return best_k, scores


def choose_kmeans_k_elbow(frame_zone_df, max_k=4):
    n = len(frame_zone_df)

    if n <= 1:
        return 1, []

    max_valid_k = min(max_k, n)

    points = frame_zone_df[["cx", "cy"]].values

    inertias = []
    for k in range(1, max_valid_k + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(points)
        inertias.append(km.inertia_)

    if max_valid_k == 1:
        return 1, inertias

    if max_valid_k == 2:
        drop_1 = inertias[0] - inertias[1]
        if inertias[0] == 0:
            return 1, inertias
        relative_drop = drop_1 / inertias[0]
        if relative_drop > 0.2:
            return 2, inertias
        return 1, inertias

    drops = []
    for i in range(len(inertias) - 1):
        drops.append(inertias[i] - inertias[i + 1])

    first_drop = drops[0]

    if first_drop <= 0:
        return 1, inertias

    for i in range(1, len(drops)):
        if drops[i] < 0.2 * first_drop:
            return i + 1, inertias

    return max_valid_k, inertias


# zone_based_kmeans: now filters NaN/-1 bboxes before clustering, mirrors zone_based_dbscan
def zone_based_kmeans(frame_df, fallback_zones=2, max_k=4):
    data = frame_df.copy()

    nan_mask = data[["x1", "y1", "x2", "y2"]].isna().any(axis=1) | (data[["x1", "y1", "x2", "y2"]] == -1).any(axis=1)
    valid_data = data[~nan_mask].copy()

    labels = np.full(len(data), -1, dtype=int)
    chosen_ks = []

    if len(valid_data) == 0:
        return pd.Series(labels, index=data.index).reindex(frame_df.index), chosen_ks

    valid_data["foot_y"] = valid_data["y2"]
    valid_data["width"] = valid_data["x2"] - valid_data["x1"]
    valid_data["cx"] = (valid_data["x1"] + valid_data["x2"]) / 2
    valid_data["cy"] = (valid_data["y1"] + valid_data["y2"]) / 2

    valid_data["zone"] = detect_zones(valid_data, fallback_zones=fallback_zones)

    valid_labels = np.full(len(valid_data), -1, dtype=int)
    label_offset = 0

    for z in sorted(valid_data["zone"].unique()):
        zone_mask = valid_data["zone"] == z
        zone_data = valid_data[zone_mask].copy()

        if len(zone_data) == 0:
            continue

        if len(zone_data) == 1:
            valid_labels[zone_mask.values] = label_offset
            label_offset += 1
            chosen_ks.append(1)
            continue

        k_zone, _ = choose_kmeans_k_silhouette(zone_data, max_k=max_k)
        chosen_ks.append(k_zone)

        points = zone_data[["cx", "cy"]].values

        km = KMeans(n_clusters=k_zone, random_state=42, n_init=10)
        zone_labels = km.fit_predict(points)

        zone_labels = zone_labels + label_offset
        valid_labels[zone_mask.values] = zone_labels

        label_offset = valid_labels[valid_labels != -1].max() + 1

    result = pd.Series(labels, index=data.index)
    result.loc[valid_data.index] = valid_labels
    return result.reindex(frame_df.index), chosen_ks


# run_zone_clustering: preserve GT group_id, write KMeans into predicted_group_id, add timing
def run_zone_clustering(df, fallback_zones=2, max_k=4):
    df = df.copy()

    cols_to_keep = ["sequence", "frame", "x1", "y1", "x2", "y2", "group_id"]
    if "img_width" in df.columns and "img_height" in df.columns:
        cols_to_keep += ["img_width", "img_height"]
    if "score" in df.columns:
        cols_to_keep += ["score"]
    df = df[cols_to_keep]

    # DO NOT overwrite group_id — preserve ground truth
    df["predicted_group_id"] = -1  # <-- new column for KMeans output

    df["x1"] = df["x1"] / 100.0 * df["img_width"]
    df["y1"] = df["y1"] / 100.0 * df["img_height"]
    df["x2"] = df["x2"] / 100.0 * df["img_width"]
    df["y2"] = df["y2"] / 100.0 * df["img_height"]

    timing_records = []
    selected_k_records = []

    for (seq, frame), frame_df in df.groupby(["sequence", "frame"]):
        start = time.perf_counter()
        labels, chosen_ks = zone_based_kmeans(frame_df, fallback_zones=fallback_zones, max_k=max_k)
        elapsed = time.perf_counter() - start

        df.loc[frame_df.index, "predicted_group_id"] = labels.values  # <-- write here

        timing_records.append({
            "sequence": seq,
            "frame": frame,
            "n_pedestrians": len(frame_df),
            "time_sec": elapsed
        })

        for zone_idx, k_val in enumerate(chosen_ks):
            selected_k_records.append({
                "sequence": seq,
                "frame": frame,
                "zone_order": zone_idx,
                "chosen_k": k_val
            })

    timing_df = pd.DataFrame(timing_records)

    if timing_df.empty:
        timing_summary = {k: np.nan for k in ["total_time_sec", "mean_time_sec", "median_time_sec", "min_time_sec", "max_time_sec", "std_time_sec"]}
        timing_summary["n_samples"] = 0
    else:
        t = timing_df["time_sec"]
        timing_summary = {
            "n_samples": len(timing_df),
            "total_time_sec": t.sum(), "mean_time_sec": t.mean(),
            "median_time_sec": t.median(), "min_time_sec": t.min(),
            "max_time_sec": t.max(), "std_time_sec": t.std()
        }

    selected_k_df = pd.DataFrame(selected_k_records)

    if selected_k_df.empty:
        avg_k = np.nan
    else:
        avg_k = selected_k_df["chosen_k"].mean()

    return df, timing_df, timing_summary, selected_k_df, avg_k


# evaluate_ari: accept predicted_group_id column from df_clustered
def evaluate_ari(ground_truth_df, predicted_df):
    gt = ground_truth_df[["sequence", "frame", "group_id"]].copy()
    # support both column names
    pred_col = "predicted_group_id" if "predicted_group_id" in predicted_df.columns else "group_id"
    pred = predicted_df[["sequence", "frame", pred_col]].copy()

    gt = gt.rename(columns={"group_id": "true_group_id"})
    pred = pred.rename(columns={pred_col: "pred_group_id"})

    merged = gt.merge(pred, left_index=True, right_index=True, suffixes=("_gt", "_pred"))

    if not (
        (merged["sequence_gt"] == merged["sequence_pred"]).all()
        and (merged["frame_gt"] == merged["frame_pred"]).all()
    ):
        raise ValueError("Ground truth and predicted dataframes are not aligned by index/rows.")

    merged["sequence"] = merged["sequence_gt"]
    merged["frame"] = merged["frame_gt"]

    frame_scores = []
    for (seq, frame), frame_df in merged.groupby(["sequence", "frame"]):
        if len(frame_df) < 2:
            continue
        ari = adjusted_rand_score(frame_df["true_group_id"].to_numpy(), frame_df["pred_group_id"].to_numpy())
        frame_scores.append({"sequence": seq, "frame": frame, "n_pedestrians": len(frame_df), "ari": ari})

    frame_results = pd.DataFrame(frame_scores)
    if frame_results.empty:
        summary = {"frames_evaluated": 0, "mean_ari": np.nan, "median_ari": np.nan, "min_ari": np.nan, "max_ari": np.nan}
    else:
        summary = {
            "frames_evaluated": len(frame_results),
            "mean_ari": frame_results["ari"].mean(), "median_ari": frame_results["ari"].median(),
            "min_ari": frame_results["ari"].min(), "max_ari": frame_results["ari"].max()
        }
    return frame_results, summary


def match_predicted_to_true_labels(true_labels, pred_labels):
    """Return {pred_label: matched_true_label} maximizing overlap via Hungarian algorithm."""
    true_ids = sorted(set(true_labels))
    pred_ids = sorted(set(pred_labels))

    true_idx = {t: i for i, t in enumerate(true_ids)}
    pred_idx = {p: i for i, p in enumerate(pred_ids)}

    cost = np.zeros((len(pred_ids), len(true_ids)))
    for t, p in zip(true_labels, pred_labels):
        cost[pred_idx[p], true_idx[t]] += 1  # overlap count

    row_ind, col_ind = linear_sum_assignment(-cost)  # maximize overlap

    mapping = {pred_ids[r]: true_ids[c] for r, c in zip(row_ind, col_ind)}

    # extra predicted clusters with no true counterpart (more pred clusters than true ones)
    next_id = (max(true_ids) + 1) if true_ids else 0
    for p in pred_ids:
        if p not in mapping:
            mapping[p] = next_id
            next_id += 1

    return mapping


def apply_hungarian_matching(ground_truth_df, predicted_df):
    has_detection_type = "detection_type" in ground_truth_df.columns
    matched = predicted_df["predicted_group_id"].astype(float).copy()

    for (seq, frame), idx in ground_truth_df.groupby(["sequence", "frame"]).groups.items():
        if has_detection_type:
            det_type = ground_truth_df.loc[idx, "detection_type"]
            fp_idx = det_type[det_type == "FP"].index
            fn_idx = det_type[det_type == "FN"].index
            match_idx = det_type[~det_type.isin(["FP", "FN"])].index
        else:
            fp_idx = pd.Index([])
            fn_idx = pd.Index([])
            match_idx = idx

        if len(match_idx) > 0:
            true_labels = ground_truth_df.loc[match_idx, "group_id"].to_numpy()
            pred_labels = predicted_df.loc[match_idx, "predicted_group_id"].to_numpy()

            mapping = match_predicted_to_true_labels(true_labels, pred_labels)
            matched.loc[match_idx] = [mapping[p] for p in pred_labels]

        if len(fp_idx) > 0:
            matched.loc[fp_idx] = -1.0

        if len(fn_idx) > 0:
            matched.loc[fn_idx] = ground_truth_df.loc[fn_idx, "group_id"].values.astype(float)

    return matched


datahelper = None
if conf.BOUNDING_BOXES == "ground_truth":
    datahelper = SocialCADDataHelper(sequences_dir=paths.CAD_SEQUENCES_DIR, annotations_dir=paths.SOCIAL_CAD_ANNOTATIONS_DIR, csv_name="social_cad_annotations.csv", reload=True)
elif conf.BOUNDING_BOXES == "detected":
    datahelper = SocialCADDataHelper(sequences_dir=paths.CAD_SEQUENCES_DIR, annotations_dir=paths.SOCIAL_CAD_ANNOTATIONS_DIR, csv_name="social_cad_annotations_with_detection.csv", reload=False)
df = datahelper.annotations
df_copy = df.copy()

df_clustered, timing_df, timing_summary, selected_k_df, avg_k = run_zone_clustering(df_copy, fallback_zones=2, max_k=4)
print(df_clustered.head())
print(df_clustered[['sequence', 'frame', 'group_id', 'predicted_group_id']])
print(df[['sequence', 'frame', 'group_id']])

print("Timing summary:", timing_summary)
print("Average selected k across all zones:", avg_k)
print(selected_k_df.head())

matched_group_id = apply_hungarian_matching(df, df_clustered)

df_out = df.copy()
df_out["predicted_group_id"] = matched_group_id.values

if conf.BOUNDING_BOXES == "ground_truth":
    df_out.to_csv(os.path.join(paths.SOCIAL_CAD_ANNOTATIONS_DIR, "social_cad_annotations_with_clustering_gt.csv"), index=False)
elif conf.BOUNDING_BOXES == "detected":
    df_out.to_csv(os.path.join(paths.SOCIAL_CAD_ANNOTATIONS_DIR, "social_cad_annotations_with_clustering_detected.csv"), index=False)

timing_df.to_csv(os.path.join(paths.SOCIAL_CAD_ANNOTATIONS_DIR, "clustering_timing_kmeans.csv"), index=False)
selected_k_df.to_csv(os.path.join(paths.SOCIAL_CAD_ANNOTATIONS_DIR, "selected_k_kmeans.csv"), index=False)

frame_results, summary = evaluate_ari(df, df_clustered)
print(summary)
