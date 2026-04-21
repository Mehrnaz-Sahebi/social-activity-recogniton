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
from individual_activity_recognition.I3D_feature_extractor import I3DFeatureExtractor

feature_extractor = I3DFeatureExtractor()
# for name, module in feature_extractor.backbone.named_modules():
    # print(name, "->", type(module))

print(type(feature_extractor.backbone.blocks[4]))
print(type(feature_extractor.backbone.blocks[5]))