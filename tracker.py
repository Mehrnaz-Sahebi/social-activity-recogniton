#TODO look it really is not doing good ig? maybe it is. you need to spend time and see what is happening. maybe search on github.

import os
import pandas as pd
from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
import numpy as np


class Tracker:
    def __init__(self, model_path, tracking_results_dir, conf=0.4):
        self.model = YOLO(model_path)
        self.tracking_results_dir = tracking_results_dir
        self.conf = conf

    def _extract_frame_id(self, path):
        """
        Extract frame number from filename
        frame0001.jpg -> 1
        """
        name = os.path.basename(path)
        frame_id = int(name.split(".")[0].replace("frame", ""))
        return frame_id

    def track_sequence(self, frame_paths, seq_id):

        results = self.model.track(
            persist=True,
            source=frame_paths,
            conf=self.conf,
            tracker="bytetrack.yaml",
            iou=0.5,
            stream=True,
            imgsz=640,
            device="cpu"
        )

        rows = []

        for path, result in zip(frame_paths, results):

            frame_id = self._extract_frame_id(path)

            if result.boxes.id is None:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.cpu().numpy().astype(int)
            classes = result.boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), track_id, cls in zip(boxes, ids, classes):

                if cls != 0:  # keep only person detections
                    continue

                row = {
                    "frame": frame_id,
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x2),
                    "y2": float(y2),

                    "action": -1,
                    "social_activity": -1,
                    "track_id": int(track_id),
                    "group_id": -1,

                    "sequence": seq_id
                }

                rows.append(row)

        return rows

    def save_predictions_for_seq(self, rows, seq_id):
        df = pd.DataFrame(rows)

        # Ensure correct column order
        df = df[[
            "frame",
            "x1", "y1", "x2", "y2",
            "action",
            "social_activity",
            "track_id",
            "group_id",
            "sequence"
        ]]
        csv_path = os.path.join(self.tracking_results_dir, "tracking_results_" + f"seq{seq_id:02d}.csv")
        df.to_csv(csv_path, index=False)
        print(f"Saved predictions to {csv_path}")

    def combine_all_results(self):

        csv_files = [
            f for f in os.listdir(self.tracking_results_dir)
            if f.startswith("tracking_results_seq") and f.endswith(".csv")
        ]

        csv_files = sorted(csv_files)

        dfs = []

        for f in csv_files:
            path = os.path.join(self.tracking_results_dir, f)
            df = pd.read_csv(path)
            dfs.append(df)

        if not dfs:
            print("No tracking result files found.")
            return

        merged_df = pd.concat(dfs, ignore_index=True)

        out_path = os.path.join(self.tracking_results_dir, "tracking_results_all_sequences.csv")

        merged_df.to_csv(out_path, index=False)

        print(f"Merged {len(csv_files)} files → {out_path}")

    def load_all_tracking_results(self):

        path = os.path.join(
            self.tracking_results_dir,
            "tracking_results_all_sequences.csv"
        )

        if not os.path.exists(path):
            print("Merged tracking results file not found.")
            return None

        df = pd.read_csv(path)
        df = df[df['frame'] % 10 == 1]

        print(f"Loaded merged tracking results: {len(df)} rows")

        return df

    def iou(self, boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interW = max(0, xB - xA)
        interH = max(0, yB - yA)
        interArea = interW * interH

        if interArea <= 0:
            return 0.0

        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

        return interArea / (boxAArea + boxBArea - interArea)


    def match_frame(self, gt_boxes, pred_boxes, iou_threshold=0.5):
        """
        gt_boxes = list of (x1,y1,x2,y2,track_id)
        pred_boxes = list of (x1,y1,x2,y2,track_id)
        """
        if len(gt_boxes) == 0:
            return [], list(range(len(pred_boxes))), 0  # no GT → all predictions are FP

        if len(pred_boxes) == 0:
            return [], [], len(gt_boxes)  # no predictions → all GT are FN

        # Build IoU matrix
        cost_matrix = np.zeros((len(gt_boxes), len(pred_boxes)))

        for i, gt in enumerate(gt_boxes):
            for j, pr in enumerate(pred_boxes):
                cost_matrix[i, j] = 1 - self.iou(gt[:4], pr[:4])  # cost = 1 - IoU

        # Perform Hungarian assignment
        gt_indices, pred_indices = linear_sum_assignment(cost_matrix)

        matches = []
        unmatched_preds = set(range(len(pred_boxes)))
        fn_count = 0

        for g_i, p_i in zip(gt_indices, pred_indices):
            this_iou = 1 - cost_matrix[g_i, p_i]

            if this_iou >= iou_threshold:
                matches.append((g_i, p_i))
                unmatched_preds.discard(p_i)
            else:
                # IoU too low → GT missed
                fn_count += 1

        return matches, list(unmatched_preds), fn_count

    # def evaluate_tracking(self, gt_df, pred_df, iou_threshold=0.5):
    #     sequences = gt_df["sequence"].unique()
    #
    #     total_FP = 0
    #     total_FN = 0
    #     total_IDsw = 0
    #     total_matches = 0
    #
    #     # Track mapping: GT_ID → last predicted ID
    #     id_map = {}
    #
    #     for seq in sequences:
    #         gt_seq = gt_df[gt_df["sequence"] == seq]
    #         pred_seq = pred_df[pred_df["sequence"] == seq]
    #
    #         frames = gt_seq["frame"].unique()
    #         frames.sort()
    #
    #         for frame in frames:
    #             gt_frame = gt_seq[gt_seq["frame"] == frame]
    #             pred_frame = pred_seq[pred_seq["frame"] == frame]
    #
    #             gt_boxes = gt_frame[["x1","y1","x2","y2","track_id"]].values.tolist()
    #             pred_boxes = pred_frame[["x1","y1","x2","y2","track_id"]].values.tolist()
    #
    #             matches, unmatched_preds, fn_count = self.match_frame(gt_boxes, pred_boxes, iou_threshold)
    #
    #             total_FN += fn_count
    #             total_FP += len(unmatched_preds)
    #
    #             # Count ID switches
    #             for gt_idx, pr_idx in matches:
    #                 gt_id = gt_boxes[gt_idx][4]
    #                 pred_id = pred_boxes[pr_idx][4]
    #
    #                 if gt_id in id_map:
    #                     if id_map[gt_id] != pred_id:
    #                         total_IDsw += 1  # ID switch detected
    #
    #                 id_map[gt_id] = pred_id
    #                 total_matches += 1
    #
    #     MOTA = 1 - (total_FN + total_FP + total_IDsw) / max(1, len(gt_df))
    #
    #     return {
    #         "MOTA": MOTA,
    #         "False Negatives": total_FN,
    #         "False Positives": total_FP,
    #         "ID Switches": total_IDsw,
    #         "Total Matches": total_matches
    #     }
    #
    # def compute_idf1(self, gt_df, pred_df, iou_threshold=0.5):
    #     sequences = gt_df["sequence"].unique()
    #
    #     # Identity association stats
    #     IDTP = 0
    #     IDFP = 0
    #     IDFN = 0
    #
    #     # Mapping GT_ID → Pred_ID consistent matches
    #     association_counts = defaultdict(lambda: defaultdict(int))
    #
    #     for seq in sequences:
    #         gt_seq = gt_df[gt_df["sequence"] == seq]
    #         pred_seq = pred_df[pred_df["sequence"] == seq]
    #
    #         frames = sorted(gt_seq["frame"].unique())
    #
    #         for frame in frames:
    #             gt_f = gt_seq[gt_seq["frame"] == frame]
    #             pred_f = pred_seq[pred_seq["frame"] == frame]
    #
    #             gt_boxes = gt_f[["x1","y1","x2","y2"]].values
    #             pr_boxes = pred_f[["x1","y1","x2","y2"]].values
    #
    #             gt_ids = gt_f["track_id"].values
    #             pr_ids = pred_f["track_id"].values
    #
    #             # No persons?
    #             if len(gt_boxes) == 0:
    #                 IDFP += len(pr_boxes)
    #                 continue
    #             if len(pr_boxes) == 0:
    #                 IDFN += len(gt_boxes)
    #                 continue
    #
    #             # Cost matrix
    #             cost = np.zeros((len(gt_boxes), len(pr_boxes)))
    #             for i, g in enumerate(gt_boxes):
    #                 for j, p in enumerate(pr_boxes):
    #                     cost[i, j] = 1 - self.iou(g, p)
    #
    #             rows, cols = linear_sum_assignment(cost)
    #
    #             matched_gt = set()
    #             matched_pr = set()
    #
    #             for r, c in zip(rows, cols):
    #                 match_iou = 1 - cost[r, c]
    #                 if match_iou >= iou_threshold:
    #                     gt_id = gt_ids[r]
    #                     pr_id = pr_ids[c]
    #
    #                     association_counts[gt_id][pr_id] += 1
    #                     IDTP += 1
    #
    #                     matched_gt.add(r)
    #                     matched_pr.add(c)
    #
    #             # Unmatched ones
    #             IDFN += (len(gt_boxes) - len(matched_gt))
    #             IDFP += (len(pr_boxes) - len(matched_pr))
    #
    #     # Compute metrics
    #     IDP = IDTP / (IDTP + IDFP + 1e-6)
    #     IDR = IDTP / (IDTP + IDFN + 1e-6)
    #     IDF1 = 2 * IDP * IDR / (IDP + IDR + 1e-6)
    #
    #     return {
    #         "IDTP": IDTP,
    #         "IDFP": IDFP,
    #         "IDFN": IDFN,
    #         "IDP": IDP,
    #         "IDR": IDR,
    #         "IDF1": IDF1
    #     }
    #
    # def compute_hota(self, gt_df, pred_df, iou_threshold=0.5):
    #     sequences = gt_df["sequence"].unique()
    #
    #     det_TP = 0
    #     det_FP = 0
    #     det_FN = 0
    #
    #     # Association accuracy accumulators
    #     ass_a_list = []
    #
    #     for seq in sequences:
    #         gt_seq = gt_df[gt_df["sequence"] == seq]
    #         pred_seq = pred_df[pred_df["sequence"] == seq]
    #
    #         frames = sorted(gt_seq["frame"].unique())
    #
    #         # Track transitions for association accuracy
    #         gt_tracks = defaultdict(list)
    #         pr_tracks = defaultdict(list)
    #
    #         # First collect matched pairs per frame
    #         frame_matches = {}
    #
    #         for frame in frames:
    #             gt_f = gt_seq[gt_seq["frame"] == frame]
    #             pr_f = pred_seq[pred_df["frame"] == frame]
    #
    #             gt_boxes = gt_f[["x1","y1","x2","y2"]].values
    #             pr_boxes = pr_f[["x1","y1","x2","y2"]].values
    #
    #             gt_ids = gt_f["track_id"].values
    #             pr_ids = pr_f["track_id"].values
    #
    #             if len(gt_boxes) == 0:
    #                 det_FP += len(pr_boxes)
    #                 continue
    #             if len(pr_boxes) == 0:
    #                 det_FN += len(gt_boxes)
    #                 continue
    #
    #             # Cost = 1 - IoU
    #             cost = np.zeros((len(gt_boxes), len(pr_boxes)))
    #             for i, g in enumerate(gt_boxes):
    #                 for j, p in enumerate(pr_boxes):
    #                     cost[i, j] = 1 - self.iou(g, p)
    #
    #             rows, cols = linear_sum_assignment(cost)
    #
    #             matches = []
    #             matched_gt = set()
    #             matched_pr = set()
    #
    #             for r, c in zip(rows, cols):
    #                 match_iou = 1 - cost[r, c]
    #                 if match_iou >= iou_threshold:
    #                     det_TP += 1
    #                     matches.append((gt_ids[r], pr_ids[c]))
    #                     matched_gt.add(r)
    #                     matched_pr.add(c)
    #
    #             det_FN += (len(gt_boxes) - len(matched_gt))
    #             det_FP += (len(pr_boxes) - len(matched_pr))
    #
    #             frame_matches[frame] = matches
    #
    #         # Association accuracy
    #         for frame in frames:
    #             matches = frame_matches.get(frame, [])
    #             for gt_id, pr_id in matches:
    #                 gt_tracks[gt_id].append(pr_id)
    #
    #         # Compute association for this sequence
    #         for gt_id, pr_list in gt_tracks.items():
    #             # Count consistency: how often same pr_id appears
    #             if len(pr_list) > 1:
    #                 ass_a_list.append(len(set(pr_list)) / len(pr_list))
    #
    #     # Final HOTA formula
    #     DetA = det_TP / (det_TP + det_FP + det_FN + 1e-6)
    #     AssA = np.mean(ass_a_list) if len(ass_a_list) > 0 else 0.0
    #     HOTA = np.sqrt(DetA * AssA)
    #
    #     return {
    #         "DetA": DetA,
    #         "AssA": AssA,
    #         "HOTA": HOTA
    #     }
    def evaluate_all_metrics(self, gt_df, pred_df, iou_threshold=0.5):
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        from collections import defaultdict

        # ------------------------------
        # Accumulators
        # ------------------------------
        total_FP = 0
        total_FN = 0
        total_IDsw = 0
        total_matches = 0

        IDTP = 0
        IDFP = 0
        IDFN = 0

        id_assoc = defaultdict(lambda: defaultdict(int))

        det_TP = 0
        det_FP = 0
        det_FN = 0

        total_gt_dets = 0  # for MOTA denominator

        # ------------------------------
        # Process sequences
        # ------------------------------
        for seq in gt_df["sequence"].unique():

            last_id_map = {}  # ✅ reset per sequence

            gt_seq = gt_df[gt_df["sequence"] == seq]
            pr_seq = pred_df[pred_df["sequence"] == seq]

            frames = sorted(gt_seq["frame"].unique())

            for frame in frames:

                gt_f = gt_seq[gt_seq["frame"] == frame]
                pr_f = pr_seq[pr_seq["frame"] == frame]

                gt_boxes = gt_f[["x1", "y1", "x2", "y2"]].values
                pr_boxes = pr_f[["x1", "y1", "x2", "y2"]].values

                gt_ids = gt_f["track_id"].values
                pr_ids = pr_f["track_id"].values

                total_gt_dets += len(gt_boxes)

                # ------------------------------
                # No GT
                # ------------------------------
                if len(gt_boxes) == 0:
                    fp = len(pr_boxes)
                    total_FP += fp
                    IDFP += fp
                    det_FP += fp
                    continue

                # ------------------------------
                # No predictions
                # ------------------------------
                if len(pr_boxes) == 0:
                    fn = len(gt_boxes)
                    total_FN += fn
                    IDFN += fn
                    det_FN += fn
                    continue

                # ------------------------------
                # IoU cost matrix
                # ------------------------------
                cost = np.zeros((len(gt_boxes), len(pr_boxes)))
                for i, g in enumerate(gt_boxes):
                    for j, p in enumerate(pr_boxes):
                        cost[i, j] = 1 - self.iou(g, p)

                rows, cols = linear_sum_assignment(cost)

                matched_gt_idx = set()
                matched_pr_idx = set()

                for r, c in zip(rows, cols):
                    iou_val = 1 - cost[r, c]
                    if iou_val < iou_threshold:
                        continue

                    matched_gt_idx.add(r)
                    matched_pr_idx.add(c)

                    gt_id = gt_ids[r]
                    pr_id = pr_ids[c]

                    # -------- ID switch --------
                    if gt_id in last_id_map and last_id_map[gt_id] != pr_id:
                        total_IDsw += 1

                    last_id_map[gt_id] = pr_id

                    total_matches += 1

                    # -------- IDF1 --------
                    IDTP += 1
                    id_assoc[gt_id][pr_id] += 1

                    # -------- HOTA --------
                    det_TP += 1

                # ------------------------------
                # FP / FN
                # ------------------------------
                fp = len(pr_boxes) - len(matched_pr_idx)
                fn = len(gt_boxes) - len(matched_gt_idx)

                total_FP += fp
                total_FN += fn

                IDFP += fp
                IDFN += fn

                det_FP += fp
                det_FN += fn

        # ==========================================================
        # METRICS
        # ==========================================================

        # ------------------------------
        # MOTA
        # ------------------------------
        MOTA = 1 - (total_FN + total_FP + total_IDsw) / max(1, total_gt_dets)

        # ------------------------------
        # IDF1
        # ------------------------------
        IDP = IDTP / (IDTP + IDFP + 1e-6)
        IDR = IDTP / (IDTP + IDFN + 1e-6)
        IDF1 = 2 * IDP * IDR / (IDP + IDR + 1e-6)

        # ------------------------------
        # HOTA
        # ------------------------------
        assoc_scores = []

        for gt_id in id_assoc:
            for pr_id in id_assoc[gt_id]:
                matches = id_assoc[gt_id][pr_id]

                total_gt_links = sum(id_assoc[gt_id].values())
                total_pr_links = sum(id_assoc[g][pr_id] for g in id_assoc)

                denom = total_gt_links + total_pr_links - matches + 1e-6
                assoc_scores.append(matches / denom)

        AssA = float(np.mean(assoc_scores)) if assoc_scores else 0.0

        DetA = det_TP / (det_TP + det_FP + det_FN + 1e-6)

        HOTA = np.sqrt(DetA * AssA)

        # ==========================================================
        return {
            "MOTA": MOTA,
            "False Positives": total_FP,
            "False Negatives": total_FN,
            "ID Switches": total_IDsw,
            "Total Matches": total_matches,

            "IDTP": IDTP,
            "IDFP": IDFP,
            "IDFN": IDFN,
            "IDP": IDP,
            "IDR": IDR,
            "IDF1": IDF1,

            "DetA": DetA,
            "AssA": AssA,
            "HOTA": HOTA
        }

