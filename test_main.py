import cv2

import paths
from dataloader import SocialCADDataLoader
from visualizer import Visualizer

dataloader = SocialCADDataLoader(paths.SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR, reload=False)
# get the 1st frame of sequence 44
print(dataloader.annotations[44][1])
# this is what's printed
# [{'frame': 1, 'x1': 575, 'y1': 153, 'x2': 631, 'y2': 265, 'action': 2, 'social_activity': 1, 'track_id': 1, 'group_id': 1, 'sequence': 44}, {'frame': 1, 'x1': 637, 'y1': 161, 'x2': 681, 'y2': 249, 'action': 2, 'social_activity': 1, 'track_id': 2, 'group_id': 2, 'sequence': 44}]
frame = dataloader.get_frame_data(2, 60)
cv2.imshow("", frame[0])
cv2.waitKey(0)
cv2.destroyAllWindows()
visualizer = Visualizer(dataloader.annotations, paths.SEQUENCES_DIR, paths.VISUALIZED_WITH_GROUND_TRUTH_DIR)
visualizer.save_sequence(12)
# visualizer.play_sequence(22)