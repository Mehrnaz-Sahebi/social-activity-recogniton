import os

import cv2
import torch
import numpy as np
import torchvision.transforms as T

import conf
import paths
from individual_activity_recognition.group_activity_recognition_model import GroupActivityRecognitionModel
from social_cad_datahelper import SocialCADDataHelper
from social_cad_dataset import SocialCADDataset
from volleyball_datahepler import VolleyballDataHelper
from volleyball_dataset import VolleyballDataset

# ===== LABEL NAMES =====
# CAD labels
CAD_PERSON_LABELS = [
    "Crossing", "Waiting", "Queueing", "Walking", "Talking"
]
CAD_GROUP_LABELS = [
    "Crossing", "Waiting", "Queueing", "Walking", "Talking"
]

# Volleyball labels
VOLLEY_PERSON_LABELS = [
    "waiting", "setting", "digging", "falling",
    "spiking", "blocking", "jumping", "moving", "standing"
]
VOLLEY_GROUP_LABELS = [
    "r_set", "r_spike", "r_pass", "r_winpoint",
    "l_winpoint", "l_pass", "l_spike", "l_set"
]


def visualize_prediction(model, dataset, sequence, frame=None, device="cuda", save_path=None):
    model.eval()

    # --------------------------------------------------
    # Find the requested sample index
    # --------------------------------------------------
    clips = dataset.clips

    if frame is None:
        # Volleyball: use first clip of the sequence
        idx = clips[(clips.sequence == sequence) & (clips.frame == frame)].index[0]
    else:
        # CAD: use exact (sequence, frame)
        idx = clips[(clips.sequence == sequence) & (clips.frame == frame)].index[0]

    sample = dataset[idx]

    frames = sample["frames"].unsqueeze(0).to(device)
    boxes = [sample["annotations"]["boxes"].to(device)]

    # CAD needs group_ids, Volleyball does not
    group_ids = None
    if "group_ids" in sample["annotations"]:
        group_ids = sample["annotations"]["group_ids"].to(device)

    # --------------------------------------------------
    # Run inference
    # --------------------------------------------------
    with torch.no_grad():
        person_logits, group_logits = model(frames, boxes, group_ids=group_ids)

    person_preds = person_logits.argmax(dim=1).cpu().numpy()
    group_pred = group_logits.argmax(dim=1).item()

    # Ground truth labels (0-indexed)
    gt_person = sample["annotations"]["person_actions"].cpu().numpy() - 1
    gt_group = sample["annotations"]["group_activity"][0].item() - 1

    # --------------------------------------------------
    # Load original center frame
    # --------------------------------------------------
    seq_id = sample["sequence_id"]
    frame_id = sample["annotations"]["frame_id"]

    frame_files = dataset.reader.get_frames_paths_for_clip(seq_id, frame_id)
    center_path = frame_files[len(frame_files) // 2]

    img = cv2.imread(center_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    # --------------------------------------------------
    # Choose label set
    # --------------------------------------------------
    if len(VOLLEY_PERSON_LABELS) == person_logits.shape[1]:
        person_names = VOLLEY_PERSON_LABELS
        group_names = VOLLEY_GROUP_LABELS
    else:
        person_names = CAD_PERSON_LABELS
        group_names = CAD_GROUP_LABELS

    # --------------------------------------------------
    # Draw group prediction banner
    # --------------------------------------------------

    print(group_pred, gt_group)
    correct_group = (group_pred == gt_group)
    banner_color = (0, 180, 0) if correct_group else (220, 0, 0)
    banner_text = f"Pred Group: {group_names[group_pred]} | GT: {group_names[gt_group]}"

    cv2.rectangle(img, (0, 0), (w, 35), banner_color, -1)
    cv2.putText(img, banner_text, (8, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    # --------------------------------------------------
    # Draw each person box and predicted label
    # --------------------------------------------------
    boxes_np = sample["annotations"]["boxes"].cpu().numpy()

    # Keep only detections with score > 0.15
    if "scores" in sample["annotations"]:
        scores_np = sample["annotations"]["scores"].cpu().numpy()
        keep = scores_np > 0.15

        boxes_np = boxes_np[keep]
        person_preds = person_preds[keep]
        gt_person = gt_person[keep]

    for i, box in enumerate(boxes_np):
        x1, y1, x2, y2 = box

        # Boxes are normalized to [0,100]
        x1 = int(x1 / 100.0 * w)
        x2 = int(x2 / 100.0 * w)
        y1 = int(y1 / 100.0 * h)
        y2 = int(y2 / 100.0 * h)

        pred = person_preds[i]
        gt = gt_person[i]

        correct = (pred == gt)
        color = (0, 255, 0) if correct else (255, 0, 0)

        # Bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)

        # Label text
        label = f"{person_names[pred]}"
        gt_label = f"GT:{person_names[gt]}"

        # Background rectangle for text
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)

        cv2.rectangle(img, (x1, y1 - 30), (x1 + max(tw, 80), y1), color, -1)

        cv2.putText(img, label, (x1 + 2, y1 - 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.putText(img, gt_label, (x1 + 2, y1 - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    # --------------------------------------------------
    # Save or return
    # --------------------------------------------------
    if save_path is not None:
        cv2.imwrite(save_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    return img


RUN_ID = conf.RESUME_RUN_ID
SAVE_ROOT = os.path.join(paths.RUNS_DIR, conf.DATASET, conf.MODEL_ARCHITECTURE, RUN_ID)

if conf.DATASET == "CAD":
    TRAIN_SEQUENCES = conf.CAD_TRAIN_SEQUENCES
    VALIDATION_SEQUENCES = conf.CAD_VALIDATION_SEQUENCES
    TEST_SEQUENCES = conf.CAD_TEST_SEQUENCES
    NUM_INDIVIDUAL_CLASSES = conf.CAD_NUM_INDIVIDUAL_ACTIVITY_CLASSES
    NUM_GROUP_CLASSES = conf.CAD_NUM_GROUP_ACTIVITY_CLASSES
elif conf.DATASET == "volleyball":
    TRAIN_SEQUENCES = conf.VOLLEYBALL_TRAIN_SEQUENCES
    VALIDATION_SEQUENCES = conf.VOLLEYBALL_VALIDATION_SEQUENCES
    TEST_SEQUENCES = conf.VOLLEYBALL_TEST_SEQUENCES
    NUM_INDIVIDUAL_CLASSES = conf.VOLLEYBALL_NUM_INDIVIDUAL_ACTIVITY_CLASSES
    NUM_GROUP_CLASSES = conf.VOLLEYBALL_NUM_GROUP_ACTIVITY_CLASSES

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.45] * 3, std=[0.225] * 3)
])

dataset = None
if conf.DATASET == "CAD" and conf.BOUNDING_BOXES == "ground_truth":
    datahelper = SocialCADDataHelper(paths.CAD_SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR,
                                     csv_name="social_cad_annotations.csv", reload=True)
    dataset = SocialCADDataset(datahelper, num_frames=conf.CAD_NUM_FRAMES_PER_CLIP, transform=transform)
elif conf.DATASET == "CAD" and conf.BOUNDING_BOXES == "detected":
    datahelper = SocialCADDataHelper(paths.CAD_SEQUENCES_DIR, paths.SOCIAL_CAD_ANNOTATIONS_DIR,
                                     csv_name="social_cad_annotations_with_detection.csv", reload=False)
    dataset = SocialCADDataset(datahelper, num_frames=conf.CAD_NUM_FRAMES_PER_CLIP, transform=transform)
elif conf.DATASET == "volleyball" and conf.BOUNDING_BOXES == "ground_truth":
    datahelper = VolleyballDataHelper(paths.VOLLEYBALL_SEQUENCES_DIR, paths.VOLLEYBALL_ANNOTATIONS_DIR,
                                      csv_name="volleyball_annotations.csv", reload=True)
    dataset = VolleyballDataset(datahelper, num_frames=conf.VOLLEYBALL_NUM_FRAMES_PER_CLIP, transform=transform)
elif conf.DATASET == "volleyball" and conf.BOUNDING_BOXES == "detected":
    datahelper = VolleyballDataHelper(paths.VOLLEYBALL_SEQUENCES_DIR, paths.VOLLEYBALL_ANNOTATIONS_DIR,
                                      csv_name="volleyball_annotations_with_detection.csv", reload=False)
    dataset = VolleyballDataset(datahelper, num_frames=conf.VOLLEYBALL_NUM_FRAMES_PER_CLIP, transform=transform)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model():
    if conf.MODEL_ARCHITECTURE == "base":
        m = GroupActivityRecognitionModel(use_self_attention=False, use_gat=False,
                                          num_individual_classes=NUM_INDIVIDUAL_CLASSES,
                                          num_group_classes=NUM_GROUP_CLASSES).to(device)
    elif conf.MODEL_ARCHITECTURE == "with_self_attention":
        m = GroupActivityRecognitionModel(use_self_attention=True, use_gat=False,
                                          num_individual_classes=NUM_INDIVIDUAL_CLASSES,
                                          num_group_classes=NUM_GROUP_CLASSES).to(device)
    elif conf.MODEL_ARCHITECTURE == "with_gat":
        m = GroupActivityRecognitionModel(use_self_attention=True, use_gat=True,
                                          num_individual_classes=NUM_INDIVIDUAL_CLASSES,
                                          num_group_classes=NUM_GROUP_CLASSES).to(device)
    else:
        raise ValueError(f"Invalid model architecture: {conf.MODEL_ARCHITECTURE}")
    for p in m.i3d_feature_extractor.parameters():
        p.requires_grad = False
    return m


model = build_model()
ckpt_path = os.path.join(SAVE_ROOT, "weights/phase2/final_model.pth")

checkpoint = torch.load(ckpt_path, map_location=device)

model.load_state_dict(checkpoint["model"])

model.eval()

# img = visualize_prediction(
#     model=model,
#     dataset=dataset,
#     sequence=29,
#     frame=151,
#     device=device,
#     save_path="cad_vis.png"
# )
img = visualize_prediction(
    model=model,
    dataset=dataset,
    sequence=35,
    frame=28225,
    device=device,
    save_path="volleyball_vis.png"
)