import os

import paths


def save_with_labels_for_tracking(annotations):
    df = annotations.copy()

    cols_to_replace = ["action",
                "social_activity",
                "group_id"]
    df[cols_to_replace] = -1
    csv_path = os.path.join(paths.PREDICTIONS_DIR, "fake_tracking_results.csv")
    df.to_csv(csv_path, index=False)

