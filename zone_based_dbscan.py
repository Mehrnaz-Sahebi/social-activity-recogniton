import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
import paths
from datahelper import DataHelper


def zone_based_dbscan(frame_df, ratio=1.5, fallback_zones=2):
    """
    Runs the Zone-Based DBSCAN algorithm on a single frame's data.
    Assumes coordinates are already scaled to pixel values.
    """
    data = frame_df.copy()

    # Ensure we have pixel coordinates
    data["foot_y"] = data["y2"]  # y2 is already scaled to pixel value
    data["width"] = data["x2"] - data["x1"]  # x2, x1 are already scaled to pixel values
    data["cx"] = (data["x1"] + data["x2"]) / 2
    data["cy"] = (data["y1"] + data["y2"]) / 2

    # Sort by foot location (ONLY within the frame)
    data = data.sort_values("foot_y")

    y = data["foot_y"].values
    w = data["width"].values

    # ---- Zone Detection ----
    dividers = []

    # This loop needs at least 2 points to run. Handle single point case.
    if len(y) > 1:
        for i in range(len(y) - 1):
            gap = y[i + 1] - y[i]
            # Calculate threshold based on average width of adjacent pedestrians
            avg_adjacent_width = (w[i] + w[i + 1]) / 2
            threshold = 0.5 * avg_adjacent_width

            if gap > threshold:
                # Store the mid-point between the two y-coordinates as a divider
                dividers.append((y[i] + y[i + 1]) / 2)

        # Fallback zones if too few dividers are detected (and we have more than 1 person)
        if len(dividers) < 2 and len(y) > 1:
            y_min, y_max = y.min(), y.max()
            # Create fallback zones evenly spaced
            dividers = list(np.linspace(y_min, y_max, fallback_zones + 1)[1:-1])

    # Assign zones
    zones = np.zeros(len(data), dtype=int)
    for i, d in enumerate(dividers):
        # Pedestrians with foot_y greater than the divider are in the next zone
        zones[y > d] = i + 1

    data["zone"] = zones

    # ---- DBSCAN per zone ----
    labels = np.full(len(data), -1)  # Initialize labels with -1 (noise)
    label_offset = 0

    for z in sorted(data["zone"].unique()):
        zone_mask = data["zone"] == z
        zone_data = data[zone_mask]

        if len(zone_data) == 0:
            continue

        # Calculate epsilon for this zone: average width * ratio
        avg_width = zone_data["width"].mean()
        eps = avg_width * ratio

        # Use center coordinates for clustering
        points = zone_data[["cx", "cy"]].values

        # Run DBSCAN with min_samples=1 as per paper
        clustering = DBSCAN(eps=eps, min_samples=1).fit(points)
        zone_labels = clustering.labels_ + label_offset

        labels[zone_mask] = zone_labels
        # Update offset for the next zone's labels
        label_offset = labels.max() + 1 if labels.max() != -1 else label_offset

    # Map labels back to original index
    result = pd.Series(labels, index=data.index)
    return result.reindex(frame_df.index)


def run_zone_clustering(df, ratio=1.5):
    """
    Processes the entire DataFrame, applying zone-based DBSCAN per sequence/frame.
    Handles coordinate rescaling.
    """
    df = df.copy()

    # --- Data Preparation ---
    # 1. Select relevant columns
    cols_to_keep = ["sequence", "frame", "x1", "y1", "x2", "y2", "img_width", "img_height", "group_id"]
    df = df[cols_to_keep]

    # 2. Reset group_id (will be filled by the function)
    df["group_id"] = -1  # Initialize with a placeholder or NaN

    # 3. Rescale coordinates from 0-100 to pixel values
    # This assumes x1, y1, x2, y2 are percentages of img_width/img_height
    df["x1"] = df["x1"] / 100.0 * df["img_width"]
    df["y1"] = df["y1"] / 100.0 * df["img_height"]
    df["x2"] = df["x2"] / 100.0 * df["img_width"]
    df["y2"] = df["y2"] / 100.0 * df["img_height"]

    # --- Clustering ---
    # Apply the clustering function to each frame
    # The function expects columns named 'x1', 'y1', 'x2', 'y2' for coordinates
    # so we will rename them back temporarily inside the function call

    # Store results to update the original df
    all_labels = {}

    for (seq, frame), frame_df in df.groupby(["sequence", "frame"]):
        # Temporarily rename pixel columns to match function's expected names

        labels = zone_based_dbscan(frame_df, ratio=ratio)

        # Store labels with original index to map back correctly
        all_labels[frame_df.index.name] = labels  # This assumes frame_df.index is set by groupby

        # Assign labels to the original dataframe
        df.loc[frame_df.index, "group_id"] = labels.values

    return df

# --- Example Usage ---
# Assuming 'paths' and 'DataHelper' are defined and df is loaded
datahelper = DataHelper(sequences_dir=paths.SEQUENCES_DIR, annotations_dir=paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=True)
df = datahelper.annotations
df_copy = df.copy()


# --- Run the clustering ---
# Ensure your df has columns: sequence, frame, x1, y1, x2, y2, img_width, img_height, group_id
# If 'group_id' is not present, you can add it like this: df['group_id'] = -1
# For example, using the dummy df:
# df['group_id'] = np.nan # Or -1 if you prefer integer initialization

# Process the dataframe
df_clustered = run_zone_clustering(df_copy, ratio=1.5)
print(df_clustered.head())
# Now df_clustered contains the new group_id for each person in each frame
print(df_clustered[['sequence', 'frame', 'group_id']])
print(df[['sequence', 'frame', 'group_id']])

from sklearn.metrics import adjusted_rand_score
import numpy as np
import pandas as pd


def evaluate_ari(ground_truth_df, predicted_df):
    """
    Evaluate clustering using Adjusted Rand Index (ARI) per frame.

    Parameters
    ----------
    ground_truth_df : pd.DataFrame
        Original dataframe containing true group_id labels.
    predicted_df : pd.DataFrame
        Dataframe returned by run_zone_clustering(), containing predicted group_id.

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

    # Keep original row identity by index
    gt = ground_truth_df[["sequence", "frame", "group_id"]].copy()
    pred = predicted_df[["sequence", "frame", "group_id"]].copy()

    gt = gt.rename(columns={"group_id": "true_group_id"})
    pred = pred.rename(columns={"group_id": "pred_group_id"})

    # Merge on row index to compare the exact same detections
    merged = gt.merge(
        pred,
        left_index=True,
        right_index=True,
        suffixes=("_gt", "_pred")
    )

    # Safety check: sequence/frame should still align
    if not (
        (merged["sequence_gt"] == merged["sequence_pred"]).all()
        and (merged["frame_gt"] == merged["frame_pred"]).all()
    ):
        raise ValueError("Ground truth and predicted dataframes are not aligned by index/rows.")

    merged["sequence"] = merged["sequence_gt"]
    merged["frame"] = merged["frame_gt"]

    frame_scores = []

    for (seq, frame), frame_df in merged.groupby(["sequence", "frame"]):
        # ARI is only meaningful if at least 2 detections exist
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

frame_results, summary = evaluate_ari(df, df_clustered)
print(summary)