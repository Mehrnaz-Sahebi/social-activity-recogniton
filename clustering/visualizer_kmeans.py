import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import paths
from social_cad_datahelper import SocialCADDataHelper

# Import your zone-based K-Means
from zone_based_kmeans import zone_based_kmeans


def visualize_frame_clustering_kmeans(
        df,
        sequence_number,
        frame_number,
        fallback_zones=2,
        max_k=4,
        draw_zones=True,
        draw_groups=True,
        save_filename=None
):
    """
    Visualizes pedestrian clustering and zone boundaries for a specific sequence and frame
    using Zone-Based K-Means.

    Coordinates are assumed to be in 0–100 scale in the dataframe and will be converted
    to pixel coordinates inside this function.
    """

    # 1. Filter frame
    frame_data = df[(df["sequence"] == sequence_number) & (df["frame"] == frame_number)].copy()

    if frame_data.empty:
        print(f"Warning: No data found for {sequence_number}, frame {frame_number}")
        return

    # 2. Convert coordinates to pixels
    img_width = frame_data["img_width"].iloc[0]
    img_height = frame_data["img_height"].iloc[0]

    frame_data["x1"] = frame_data["x1"] / 100.0 * img_width
    frame_data["y1"] = frame_data["y1"] / 100.0 * img_height
    frame_data["x2"] = frame_data["x2"] / 100.0 * img_width
    frame_data["y2"] = frame_data["y2"] / 100.0 * img_height

    # 3. Run Zone-Based K-Means
    pred_labels, chosen_k = zone_based_kmeans(
        frame_data,
        fallback_zones=fallback_zones,
        max_k=max_k
    )

    frame_data["pred_group_id"] = pred_labels.values

    # 4. Recompute zone dividers (same logic as clustering)
    dividers = []
    frame_data["foot_y"] = frame_data["y2"]
    frame_data["width"] = frame_data["x2"] - frame_data["x1"]

    sorted_data = frame_data.sort_values("foot_y")
    y = sorted_data["foot_y"].values
    w = sorted_data["width"].values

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

    # 5. Load image
    frame_file_name = f"frame{frame_number:04d}.jpg"
    image_path = os.path.join(paths.CAD_SEQUENCES_DIR, f"seq{sequence_number:02d}", frame_file_name)

    if os.path.exists(image_path):
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        print(f"Warning: Image file not found at {image_path}")
        img = np.ones((int(img_height), int(img_width), 3), dtype=np.uint8) * 255

    # 6. Plot
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(img)

    # Draw zones
    if draw_zones:
        for d in dividers:
            ax.axhline(
                y=d,
                color="#00FF00",
                linestyle="-",
                linewidth=2,
                label="Zone Divider" if d == dividers[0] else ""
            )

    # Draw predicted clusters
    if draw_groups:

        unique_groups = frame_data["pred_group_id"].unique()

        colormap = plt.cm.get_cmap("tab20", len(unique_groups))
        group_colors = {gid: colormap(i) for i, gid in enumerate(unique_groups)}

        for _, row in frame_data.iterrows():

            gid = row["pred_group_id"]
            color = group_colors[gid]

            x1, y1, x2, y2 = row["x1"], row["y1"], row["x2"], row["y2"]

            rect = patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=2.5,
                edgecolor=color,
                facecolor="none"
            )

            ax.add_patch(rect)

            ax.plot((x1 + x2) / 2, y2, marker="o", color=color, markersize=6)

            ax.text(
                x1,
                y1 - 5 if y1 - 5 > 0 else y1 + 15,
                f"G:{gid}",
                color="white",
                fontsize=9,
                fontweight="bold",
                bbox=dict(facecolor=color, alpha=0.8, edgecolor="none", pad=1.5)
            )

    plt.axis("off")
    plt.tight_layout()

    if save_filename is None:
        mode = "both" if (draw_zones and draw_groups) else ("zones" if draw_zones else "groups")
        save_filename = f"kmeans_vis_{sequence_number}_frame{frame_number:04d}_{mode}.png"

    save_path = os.path.abspath(save_filename)

    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()

    print(f"K-Means visualization saved to: {save_path}")

datahelper = SocialCADDataHelper(
        sequences_dir=paths.CAD_SEQUENCES_DIR,
        annotations_dir=paths.SOCIAL_CAD_ANNOTATIONS_DIR,
        reload=True
    )
df = datahelper.annotations

# --- Pick a sample frame to test ---
sample_seq = 29
# sample_seq = 14
sample_frame = 161  # Change to any frame number in your sequence
# sample_frame = 551  # Change to any frame number in your sequence

visualize_frame_clustering_kmeans(
    df=df,
    sequence_number=sample_seq,
    frame_number=sample_frame,
    draw_zones=True,
    draw_groups=True,
    save_filename="../thesis_kmeans_zones_and_groups.png"
)
