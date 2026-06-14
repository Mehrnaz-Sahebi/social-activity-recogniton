import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import paths
from datahelper import DataHelper

# Import the zone-based DBSCAN function directly from your existing module
# (Assuming your DBSCAN file is named zone_dbscan.py; update the import if needed)
from zone_based_dbscan import zone_based_dbscan


def visualize_frame_clustering(
        df,
        sequence_number,
        frame_number,
        ratio=1.2,
        fallback_zones=2,
        draw_zones=True,
        draw_groups=True,
        save_filename=None
):
    """
    Visualizes pedestrian clustering and zone boundaries for a specific sequence and frame.
    Saves the final visualized image directly in the root directory.

    Parameters:
    -----------
    df : pd.DataFrame
        The raw annotations dataframe (with coordinates in scale 0-100).
    sequence_name : str
        The name of the sequence folder (e.g., 'seq01', 'seq02').
    frame_number : int
        The frame number to visualize (e.g., 1, 45, 120).
    ratio : float
        Ratio parameter for Z-DBSCAN epsilon calculation.
    fallback_zones : int
        Number of fallback zones if dividers are not detected.
    draw_zones : bool
        If True, draws the horizontal zone divider lines.
    draw_groups : bool
        If True, draws bounding boxes around pedestrians colored by their group ID.
    save_filename : str, optional
        Name of the output file. If None, it generates a name based on parameters.
    """
    # 1. Filter data for the specific sequence and frame
    frame_data = df[(df["sequence"] == sequence_number) & (df["frame"] == frame_number)].copy()
    if frame_data.empty:
        print(f"Warning: No data found for {sequence_number}, frame {frame_number}")
        return

    # 2. Rescale coordinates to pixel space (0-100 -> pixels)
    img_width = frame_data["img_width"].iloc[0]
    img_height = frame_data["img_height"].iloc[0]

    frame_data["x1"] = frame_data["x1"] / 100.0 * img_width
    frame_data["y1"] = frame_data["y1"] / 100.0 * img_height
    frame_data["x2"] = frame_data["x2"] / 100.0 * img_width
    frame_data["y2"] = frame_data["y2"] / 100.0 * img_height

    # 3. Predict clusters on this frame
    pred_labels = zone_based_dbscan(frame_data, ratio=ratio, fallback_zones=fallback_zones)
    frame_data["pred_group_id"] = pred_labels.values

    # 4. Extract zone dividers by replicating the divider detection logic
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

    # 5. Load the frame image from path
    # Paths format: paths.SEQUENCES_DIR / sequence_name / frameXXXX.png
    frame_file_name = f"frame{frame_number:04d}.jpg"
    image_path = os.path.join(paths.SEQUENCES_DIR, f"seq{sequence_number:02d}", frame_file_name)

    if os.path.exists(image_path):
        # Read image using OpenCV and convert BGR -> RGB for Matplotlib
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        print(f"Warning: Image file not found at {image_path}. Using a blank canvas.")
        img = np.ones((int(img_height), int(img_width), 3), dtype=np.uint8) * 255

    # 6. Plotting
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(img)

    # Plot Zone Divider Lines
    if draw_zones:
        for d in dividers:
            ax.axhline(y=d, color="#00FF00", linestyle="-", linewidth=2,
                       label="Zone Divider" if d == dividers[0] else "")

    # Plot Bounding Boxes
    if draw_groups:
        # Generate a distinct color map for the predicted group IDs
        unique_groups = frame_data["pred_group_id"].unique()
        # Use colormap to generate unique colors
        colormap = plt.cm.get_cmap("tab20", len(unique_groups))
        group_colors = {gid: colormap(i) for i, gid in enumerate(unique_groups)}

        for _, row in frame_data.iterrows():
            gid = row["pred_group_id"]
            color = group_colors[gid]

            x1, y1, x2, y2 = row["x1"], row["y1"], row["x2"], row["y2"]
            rect_width = x2 - x1
            rect_height = y2 - y1

            # Bounding box patch
            rect = patches.Rectangle(
                (x1, y1), rect_width, rect_height,
                linewidth=2.5, edgecolor=color, facecolor="none"
            )
            ax.add_patch(rect)

            # Draw a circle on the feet/anchor point used to sort zones
            ax.plot((x1 + x2) / 2, y2, marker="o", color=color, markersize=6)

            # Label the box with Group ID
            ax.text(
                x1, y1 - 5 if y1 - 5 > 0 else y1 + 15,
                f"G:{gid}",
                color="white",
                fontsize=9,
                fontweight="bold",
                bbox=dict(facecolor=color, alpha=0.8, edgecolor="none", pad=1.5)
            )

    plt.axis("off")
    plt.tight_layout()

    # Determine default save name if none provided
    if save_filename is None:
        mode = "both" if (draw_zones and draw_groups) else ("zones" if draw_zones else "groups")
        save_filename = f"vis_{sequence_number}_frame{frame_number:04d}_{mode}.png"

    # Save to the project's root folder
    # Assuming this script runs from root, saving to relative path save_filename saves it in root
    save_path = os.path.abspath(save_filename)
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Visualization successfully saved to: {save_path}")


def visualize_frame_gt(
        df,
        sequence_number,
        frame_number,
        fallback_zones=2,
        draw_zones=False,
        draw_groups=True,
        save_filename=None
):
    """
    Visualizes ground-truth pedestrian grouping and optional zone boundaries
    for a specific sequence and frame.
    Saves the final visualized image directly in the root directory.

    Parameters:
    -----------
    df : pd.DataFrame
        The raw annotations dataframe (with coordinates in scale 0-100).
    sequence_number : int
        The sequence number (e.g., 1, 2, 12).
    frame_number : int
        The frame number to visualize.
    fallback_zones : int
        Number of fallback zones if dividers are not detected.
    draw_zones : bool
        If True, draws the horizontal zone divider lines.
    draw_groups : bool
        If True, draws bounding boxes around pedestrians colored by ground-truth group ID.
    save_filename : str, optional
        Name of the output file. If None, it generates a name based on parameters.
    """
    # 1. Filter data for the specific sequence and frame
    frame_data = df[(df["sequence"] == sequence_number) & (df["frame"] == frame_number)].copy()
    if frame_data.empty:
        print(f"Warning: No data found for {sequence_number}, frame {frame_number}")
        return

    # 2. Rescale coordinates to pixel space (0-100 -> pixels)
    img_width = frame_data["img_width"].iloc[0]
    img_height = frame_data["img_height"].iloc[0]

    frame_data["x1"] = frame_data["x1"] / 100.0 * img_width
    frame_data["y1"] = frame_data["y1"] / 100.0 * img_height
    frame_data["x2"] = frame_data["x2"] / 100.0 * img_width
    frame_data["y2"] = frame_data["y2"] / 100.0 * img_height

    # 3. Extract zone dividers using the same logic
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

    # 4. Load the frame image from path
    frame_file_name = f"frame{frame_number:04d}.jpg"
    image_path = os.path.join(paths.SEQUENCES_DIR, f"seq{sequence_number:02d}", frame_file_name)

    if os.path.exists(image_path):
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        print(f"Warning: Image file not found at {image_path}. Using a blank canvas.")
        img = np.ones((int(img_height), int(img_width), 3), dtype=np.uint8) * 255

    # 5. Plotting
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(img)

    # Plot Zone Divider Lines
    if draw_zones:
        for d in dividers:
            ax.axhline(
                y=d,
                color="#00FF00",
                linestyle="-",
                linewidth=2,
                label="Zone Divider" if d == dividers[0] else ""
            )

    # Plot Ground-Truth Bounding Boxes
    if draw_groups:
        unique_groups = frame_data["group_id"].unique()
        colormap = plt.cm.get_cmap("tab20", len(unique_groups))
        group_colors = {gid: colormap(i) for i, gid in enumerate(unique_groups)}

        for _, row in frame_data.iterrows():
            gid = row["group_id"]
            color = group_colors[gid]

            x1, y1, x2, y2 = row["x1"], row["y1"], row["x2"], row["y2"]
            rect_width = x2 - x1
            rect_height = y2 - y1

            rect = patches.Rectangle(
                (x1, y1),
                rect_width,
                rect_height,
                linewidth=2.5,
                edgecolor=color,
                facecolor="none"
            )
            ax.add_patch(rect)

            ax.plot((x1 + x2) / 2, y2, marker="o", color=color, markersize=6)

            ax.text(
                x1,
                y1 - 5 if y1 - 5 > 0 else y1 + 15,
                f"GT:{gid}",
                color="white",
                fontsize=9,
                fontweight="bold",
                bbox=dict(facecolor=color, alpha=0.8, edgecolor="none", pad=1.5)
            )

    plt.axis("off")
    plt.tight_layout()

    # Determine default save name if none provided
    if save_filename is None:
        mode = "both" if (draw_zones and draw_groups) else ("zones" if draw_zones else "groups")
        save_filename = f"gt_vis_{sequence_number}_frame{frame_number:04d}_{mode}.png"

    save_path = os.path.abspath(save_filename)
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"GT visualization successfully saved to: {save_path}")


# --- Example Usage ---
if __name__ == "__main__":
    # Load data using your standard helper
    datahelper = DataHelper(
        sequences_dir=paths.SEQUENCES_DIR,
        annotations_dir=paths.SOCIAL_CAD_ANNOTATIONS_DIR,
        reload=True
    )
    df = datahelper.annotations

    # --- Pick a sample frame to test ---
    sample_seq = 29
    # sample_seq = 14
    sample_frame = 161  # Change to any frame number in your sequence
    # sample_frame = 551  # Change to any frame number in your sequence

    # Example 1: Visualize both Zones and Groups (Default)
    visualize_frame_clustering(df=df, sequence_number=sample_seq, frame_number=sample_frame, draw_zones=True,
                               draw_groups=True, save_filename="../thesis_zones_and_groups.png")

    # Example 2: Visualize only the Zone boundaries
    visualize_frame_clustering(df=df, sequence_number=sample_seq, frame_number=sample_frame, draw_zones=True,
                               draw_groups=False, save_filename="../thesis_only_zones.png")

    # Example 3: Visualize only the group bounding boxes
    visualize_frame_clustering(df=df, sequence_number=sample_seq, frame_number=sample_frame, draw_zones=False,
                               draw_groups=True, save_filename="../thesis_only_groups.png")
    visualize_frame_gt(
        df=df,
        sequence_number=sample_seq,
        frame_number=sample_frame,
        draw_zones=False,
        draw_groups=True,
        save_filename="../thesis_gt_groups.png"
    )
