import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import paths
from datahelper import DataHelper


def detect_zones(frame_df, fallback_zones=2):
    """
    Detect horizontal depth zones using foot_y gaps and bbox width.
    Returns a zone label for each row in frame_df.
    Assumes x1, y1, x2, y2 are already in pixel coordinates.
    """
    data = frame_df.copy()

    data["foot_y"] = data["y2"]
    data["width"] = data["x2"] - data["x1"]

    # Sort only within this frame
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

        # Fallback if too few dividers are found
        if len(dividers) < 2 and len(y) > 1:
            y_min, y_max = y.min(), y.max()
            dividers = list(np.linspace(y_min, y_max, fallback_zones + 1)[1:-1])

    zones = np.zeros(len(data), dtype=int)
    for i, d in enumerate(dividers):
        zones[y > d] = i + 1

    data["zone"] = zones
    return data["zone"].reindex(frame_df.index)

from sklearn.metrics import silhouette_score

def choose_kmeans_k_silhouette(frame_zone_df, max_k=4):
    """
    Automatically choose k using Silhouette score.

    Returns
    -------
    best_k : int
        Selected number of clusters for this zone
    scores : dict
        Silhouette score for each tested k
    """

    n = len(frame_zone_df)

    # Not enough points for clustering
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
    """
    Automatically choose k using an elbow-style heuristic.
    Searches k from 1 to max_k, limited by number of samples.

    Returns
    -------
    best_k : int
        Selected number of clusters for this zone.
    inertias : list
        SSE values for k = 1..max_valid_k
    """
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

    # If only one or two valid k values, choose the one with lowest inertia rule cautiously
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

    # Compute successive drops in SSE
    drops = []
    for i in range(len(inertias) - 1):
        drops.append(inertias[i] - inertias[i + 1])

    # Use first drop as reference
    first_drop = drops[0]

    if first_drop <= 0:
        return 1, inertias

    # Elbow rule:
    # choose the first k where the next drop becomes small
    # compared to the first drop
    for i in range(1, len(drops)):
        if drops[i] < 0.2 * first_drop:
            return i + 1, inertias  # because index i corresponds to k = i+1

    # If no elbow found, choose max valid k
    return max_valid_k, inertias


def zone_based_kmeans(frame_df, fallback_zones=2, max_k=4):
    """
    Runs zone-based K-Means on a single frame.
    Assumes coordinates are already scaled to pixel values.

    Returns
    -------
    labels : pd.Series
        Cluster labels for the frame.
    chosen_ks : list
        List of selected k values for each processed zone in this frame.
    """
    data = frame_df.copy()

    # Basic geometry
    data["foot_y"] = data["y2"]
    data["width"] = data["x2"] - data["x1"]
    data["cx"] = (data["x1"] + data["x2"]) / 2
    data["cy"] = (data["y1"] + data["y2"]) / 2

    # Detect zones
    data["zone"] = detect_zones(data, fallback_zones=fallback_zones)

    labels = np.full(len(data), -1, dtype=int)
    label_offset = 0
    chosen_ks = []

    for z in sorted(data["zone"].unique()):
        zone_mask = data["zone"] == z
        zone_data = data[zone_mask].copy()

        if len(zone_data) == 0:
            continue

        # If only one pedestrian in this zone, assign a unique group
        if len(zone_data) == 1:
            labels[zone_mask] = label_offset
            label_offset += 1
            chosen_ks.append(1)
            continue

        # Choose best k using elbow method
        k_zone, _ = choose_kmeans_k_silhouette(zone_data, max_k=max_k)
        chosen_ks.append(k_zone)

        points = zone_data[["cx", "cy"]].values

        # Run K-Means
        km = KMeans(n_clusters=k_zone, random_state=42, n_init=10)
        zone_labels = km.fit_predict(points)

        # Offset labels so group ids stay unique across zones
        zone_labels = zone_labels + label_offset
        labels[zone_mask] = zone_labels

        label_offset = labels[labels != -1].max() + 1

    result = pd.Series(labels, index=data.index)
    return result.reindex(frame_df.index), chosen_ks


def run_zone_clustering_kmeans(df, fallback_zones=2, max_k=4):
    """
    Processes the entire DataFrame, applying zone-based K-Means per sequence/frame.
    Handles coordinate rescaling from 0-100 to pixels.

    Returns
    -------
    df : pd.DataFrame
        DataFrame with predicted group_id.
    avg_k : float
        Average selected k across all processed zones.
    selected_k_df : pd.DataFrame
        DataFrame listing chosen k for each sequence/frame/zone.
    """
    df = df.copy()

    # Keep only relevant columns
    cols_to_keep = ["sequence", "frame", "x1", "y1", "x2", "y2", "img_width", "img_height", "group_id"]
    df = df[cols_to_keep].copy()

    # Reset ground truth / placeholder group ids
    df["group_id"] = -1

    # Rescale 0-100 coordinates to pixel coordinates
    df["x1"] = df["x1"] / 100.0 * df["img_width"]
    df["y1"] = df["y1"] / 100.0 * df["img_height"]
    df["x2"] = df["x2"] / 100.0 * df["img_width"]
    df["y2"] = df["y2"] / 100.0 * df["img_height"]

    selected_k_records = []

    # Apply clustering per frame
    for (seq, frame), frame_df in df.groupby(["sequence", "frame"]):
        labels, chosen_ks = zone_based_kmeans(frame_df, fallback_zones=fallback_zones, max_k=max_k)
        df.loc[frame_df.index, "group_id"] = labels.values

        for zone_idx, k_val in enumerate(chosen_ks):
            selected_k_records.append({
                "sequence": seq,
                "frame": frame,
                "zone_order": zone_idx,
                "chosen_k": k_val
            })

    selected_k_df = pd.DataFrame(selected_k_records)

    if selected_k_df.empty:
        avg_k = np.nan
    else:
        avg_k = selected_k_df["chosen_k"].mean()

    return df, avg_k, selected_k_df


def evaluate_ari(ground_truth_df, predicted_df):
    """
    Evaluate clustering using Adjusted Rand Index (ARI) per frame.

    Parameters
    ----------
    ground_truth_df : pd.DataFrame
        Original dataframe containing true group_id labels.
    predicted_df : pd.DataFrame
        Dataframe returned by run_zone_clustering_kmeans(), containing predicted group_id.

    Returns
    -------
    frame_results : pd.DataFrame
        ARI score for each (sequence, frame).
    summary : dict
        Aggregate statistics.
    """
    required_cols = {"sequence", "frame", "group_id"}

    if not required_cols.issubset(ground_truth_df.columns):
        raise ValueError(f"ground_truth_df must contain columns: {required_cols}")

    if not required_cols.issubset(predicted_df.columns):
        raise ValueError(f"predicted_df must contain columns: {required_cols}")

    gt = ground_truth_df[["sequence", "frame", "group_id"]].copy()
    pred = predicted_df[["sequence", "frame", "group_id"]].copy()

    gt = gt.rename(columns={"group_id": "true_group_id"})
    pred = pred.rename(columns={"group_id": "pred_group_id"})

    merged = gt.merge(
        pred,
        left_index=True,
        right_index=True,
        suffixes=("_gt", "_pred")
    )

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

        true_labels = frame_df["true_group_id"].to_numpy()
        pred_labels = frame_df["pred_group_id"].to_numpy()

        ari = adjusted_rand_score(true_labels, pred_labels)

        frame_scores.append({
            "sequence": seq,
            "frame": frame,
            "n_pedestrians": len(frame_df),
            "ari": ari
        })

    frame_results = pd.DataFrame(frame_scores)

    if frame_results.empty:
        summary = {
            "frames_evaluated": 0,
            "mean_ari": np.nan,
            "median_ari": np.nan,
            "min_ari": np.nan,
            "max_ari": np.nan
        }
    else:
        summary = {
            "frames_evaluated": len(frame_results),
            "mean_ari": frame_results["ari"].mean(),
            "median_ari": frame_results["ari"].median(),
            "min_ari": frame_results["ari"].min(),
            "max_ari": frame_results["ari"].max()
        }

    return frame_results, summary


# -------------------------
# Example usage
# -------------------------
datahelper = DataHelper(
    sequences_dir=paths.SEQUENCES_DIR,
    annotations_dir=paths.SOCIAL_CAD_ANNOTATIONS_DIR,
    reload=True
)

df = datahelper.annotations
df_copy = df.copy()

# Run zone-based K-Means with automatic elbow-based k selection
df_clustered, avg_k, selected_k_df = run_zone_clustering_kmeans(df_copy, fallback_zones=2, max_k=4)

print(df_clustered.head())
print(df_clustered[["sequence", "frame", "group_id"]])

# Evaluate ARI
frame_results, summary = evaluate_ari(df, df_clustered)
print(summary)
print(frame_results.head())

# Report average selected k
print("Average selected k across all zones:", avg_k)
print(selected_k_df.head())
