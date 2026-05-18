import pandas as pd
import numpy as np
from sklearn.metrics import adjusted_rand_score
import paths
from datahelper import DataHelper


def zone_based_grid(frame_df, grid_rows=3, grid_cols=3):
    """
    Runs the Grid-Based method on a single frame's data.
    Assumes coordinates are already scaled to pixel values.
    Each cell of the grid becomes one cluster.
    """

    data = frame_df.copy()

    # Ensure pixel coordinates
    data["cx"] = (data["x1"] + data["x2"]) / 2
    data["cy"] = (data["y1"] + data["y2"]) / 2

    img_w = data["img_width"].iloc[0]
    img_h = data["img_height"].iloc[0]

    # Grid cell size
    cell_w = img_w / grid_cols
    cell_h = img_h / grid_rows

    # Compute grid indices
    col_idx = np.floor(data["cx"] / cell_w).astype(int)
    row_idx = np.floor(data["cy"] / cell_h).astype(int)

    # Clamp values to grid boundaries
    col_idx = np.clip(col_idx, 0, grid_cols - 1)
    row_idx = np.clip(row_idx, 0, grid_rows - 1)

    # Unique "cell ID" for each grid cell
    cell_id = row_idx * grid_cols + col_idx

    # Assign group IDs based on cell ID
    labels = np.full(len(data), -1, dtype=int)
    label_map = {}
    next_label = 0

    for i, cid in zip(data.index, cell_id):
        if cid not in label_map:
            label_map[cid] = next_label
            next_label += 1
        labels[data.index.get_loc(i)] = label_map[cid]

    return pd.Series(labels, index=data.index).reindex(frame_df.index)


def run_zone_clustering(df, grid_rows=3, grid_cols=3):
    """
    Processes the entire DataFrame, applying grid-based clustering per sequence/frame.
    Handles coordinate rescaling.
    """
    df = df.copy()

    # --- Data Preparation ---
    cols_to_keep = ["sequence", "frame", "x1", "y1", "x2", "y2",
                    "img_width", "img_height", "group_id"]
    df = df[cols_to_keep]

    # Reset group_id
    df["group_id"] = -1

    # Rescale coordinates (0–100 → pixel values)
    df["x1"] = df["x1"] / 100.0 * df["img_width"]
    df["y1"] = df["y1"] / 100.0 * df["img_height"]
    df["x2"] = df["x2"] / 100.0 * df["img_width"]
    df["y2"] = df["y2"] / 100.0 * df["img_height"]

    # --- Clustering ---
    for (seq, frame), frame_df in df.groupby(["sequence", "frame"]):
        labels = zone_based_grid(frame_df, grid_rows=grid_rows, grid_cols=grid_cols)
        df.loc[frame_df.index, "group_id"] = labels.values

    return df


# --- ARI Evaluation (same format as your file) ---
def evaluate_ari(ground_truth_df, predicted_df):
    """
    Evaluate clustering using Adjusted Rand Index (ARI) per frame.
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


# --- Example Usage ---
datahelper = DataHelper(
    sequences_dir=paths.SEQUENCES_DIR,
    annotations_dir=paths.SOCIAL_CAD_ANNOTATIONS_DIR,
    reload=True
)
df = datahelper.annotations
df_copy = df.copy()

# Run clustering
df_clustered = run_zone_clustering(df_copy, grid_rows=2, grid_cols=3)
print(df_clustered.head())
print(df_clustered[['sequence', 'frame', 'group_id']])
print(df[['sequence', 'frame', 'group_id']])

# Evaluate ARI
frame_results, summary = evaluate_ari(df, df_clustered)
print(summary)
