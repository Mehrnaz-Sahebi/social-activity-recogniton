from conf import PLATFORM
if PLATFORM == "local":
    SOCIAL_CAD_ANNOTATIONS_DIR = "/home/mehrnaz/my-projects/BC/HAR/social_CAD"
    CAD_SEQUENCES_DIR = "/home/mehrnaz/my-projects/BC/HAR/data"
    VOLLEYBALL_ANNOTATIONS_DIR = ""
    VOLLEYBALL_SEQUENCES_DIR = ""
    YOLO8_PATH = "/home/mehrnaz/my-projects/BC/HAR/HAR_CODES/models/pretrained/yolov11m.pt"
    DETECTION_RESULTS_DIR = "/home/mehrnaz/my-projects/BC/HAR/detection_results"
    RUNS_DIR = "/home/mehrnaz/my-projects/BC/HAR/runs"
elif PLATFORM == "colab":
    SOCIAL_CAD_ANNOTATIONS_DIR = "/content/drive/MyDrive/HAR/social_CAD"
    CAD_SEQUENCES_DIR = "/content/data/data"
    VOLLEYBALL_ANNOTATIONS_DIR = ""
    VOLLEYBALL_SEQUENCES_DIR = ""
    YOLO8_PATH = "/content/drive/MyDrive/HAR/social-activity-recogniton/models/pretrained/yolov11m.pt"
    DETECTION_RESULTS_DIR = "/content/drive/MyDrive/HAR/detection_results"
    RUNS_DIR = "/content/drive/MyDrive/HAR/runs"
elif PLATFORM == "kaggle":
    SOCIAL_CAD_ANNOTATIONS_DIR = ""
    CAD_SEQUENCES_DIR = ""
    VOLLEYBALL_ANNOTATIONS_DIR = "/kaggle/working/HAR/volleyball_annotations"
    VOLLEYBALL_SEQUENCES_DIR = "/kaggle/input/datasets/sherif31/group-activity-recognition-volleyball/videos"
    YOLO8_PATH = "/kaggle/working/HAR/social-activity-recogniton/models/pretrained/yolov11m.pt"
    DETECTION_RESULTS_DIR = "/kaggle/working/HAR/detection_results"
    RUNS_DIR = "/kaggle/working/HAR/runs"

