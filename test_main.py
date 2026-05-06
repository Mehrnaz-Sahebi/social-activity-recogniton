# import cv2
#
# import paths
# from datahelper import DataHelper
# from visualizer import Visualizer
#
# datahelper = DataHelper(paths.SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=False)
# # get the 1st frame of sequence 44
# print(datahelper.annotations[44][1])
# # this is what's printed
# # [{'frame': 1, 'x1': 575, 'y1': 153, 'x2': 631, 'y2': 265, 'action': 2, 'social_activity': 1, 'track_id': 1, 'group_id': 1, 'sequence': 44}, {'frame': 1, 'x1': 637, 'y1': 161, 'x2': 681, 'y2': 249, 'action': 2, 'social_activity': 1, 'track_id': 2, 'group_id': 2, 'sequence': 44}]
# frame = datahelper.get_frame_data(2, 60)
# cv2.imshow("", frame[0])
# cv2.waitKey(0)
# cv2.destroyAllWindows()
# visualizer = Visualizer(datahelper.annotations, paths.SEQUENCES_DIR, paths.VISUALIZED_WITH_GROUND_TRUTH_DIR)
# visualizer.save_sequence(12)
# # visualizer.play_sequence(22)
import cv2
#
img = cv2.imread("/home/mehrnaz/my-projects/BC/HAR/data/seq22/frame0008.jpg")   # path to any frame in the dataset
print(img.shape)
# import os
# import pandas as pd
#
# import paths
#
# # CONFIG ---------------------------
# annotations_dir = paths.SOCIAL_CAD_ANNOTATIONS_DIR  # <-- CHANGE THIS
# cols = [
#     "frame",
#     "x1", "y1", "x2", "y2",
#     "action",
#     "social_activity",
#     "track_id",
#     "group_id"
# ]
# # ----------------------------------
#
# all_dfs = []
#
# print("Loading annotation files...\n")
#
# for file in os.listdir(annotations_dir):
#     if file.endswith(".txt"):
#         path = os.path.join(annotations_dir, file)
#         try:
#             df = pd.read_csv(path, sep="\t", names=cols)
#             df["source_file"] = file
#             all_dfs.append(df)
#         except Exception as e:
#             print(f"Failed to read {file}: {e}")
#
# if not all_dfs:
#     print("No annotation files found.")
#     exit()
#
# # Combine all annotations
# all_annotations = pd.concat(all_dfs, ignore_index=True)
#
# print("\n=== COLUMN VALUE CHECK SUMMARY ===\n")
#
# for col in cols:
#     print(f"--- {col} ---")
#
#     # numeric columns -> show min/max/count unique
#     if pd.api.types.is_numeric_dtype(all_annotations[col]):
#         print(f"min: {all_annotations[col].min()}")
#         print(f"max: {all_annotations[col].max()}")
#         print(f"unique count: {all_annotations[col].nunique()}")
#
#         # if few unique values, print them
#         if all_annotations[col].nunique() <= 20:
#             print("unique values:", sorted(all_annotations[col].unique()))
#         print()
#
#     # non-numeric -> list unique values (limit for safety)
#     else:
#         unique_vals = all_annotations[col].unique()
#         print(f"unique count: {len(unique_vals)}")
#
#         if len(unique_vals) <= 20:
#             print("unique values:", unique_vals)
#         else:
#             print("unique values (first 20 shown):", unique_vals[:20])
#         print()
#
# print("\n=== DONE ===")
