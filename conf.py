# Choose Dataset
DATASET = "volleyball"
# DATASET = "CAD"

# Choose running platform
# PLATFORM = "local"
# PLATFORM = "colab"
PLATFORM = "kaggle"

# Choose Running Mode
# RUN_MODE = "train"
RUN_MODE = "test"

# Choose what bounding boxes to use
BOUNDING_BOXES = "ground_truth"
# BOUNDING_BOXES = "detected"

# CAD information
CAD_NUM_SEQUENCES = 44
CAD_NUM_INDIVIDUAL_ACTIVITY_CLASSES = 5
CAD_NUM_GROUP_ACTIVITY_CLASSES = 5
CAD_NUM_SOCIAL_ACTIVITY_CLASSES = 5
CAD_NUM_FRAMES_PER_CLIP = 17
CAD_TEST_SEQUENCES = [5,6,7,8,9,10,11,15,16,25,28,29]
CAD_TRAIN_SEQUENCES = [1, 2, 3, 4,
12, 13, 14, 17, 18, 19, 20,
21, 22, 23, 24, 26, 27, 30, 31, 32, 33, 34, 35, 36,
37, 38, 39, 40, 41, 42]
CAD_VALIDATION_SEQUENCES = [5, 13, 19, 24, 38, 40, 43]

# Volleyball Dataset information
VOLLEYBALL_NUM_SEQUENCES = 55
VOLLEYBALL_NUM_INDIVIDUAL_ACTIVITY_CLASSES = 9
VOLLEYBALL_NUM_GROUP_ACTIVITY_CLASSES = 8
VOLLEYBALL_NUM_FRAMES_PER_CLIP = 41
VOLLEYBALL_TEST_SEQUENCES = [4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47]
VOLLEYBALL_TRAIN_SEQUENCES = [1, 3, 6, 7, 10, 13, 15, 16, 18, 22, 23, 31, 32, 36, 38, 39, 40, 41, 42, 48, 50, 52, 53, 54]
VOLLEYBALL_VALIDATION_SEQUENCES = [0, 2, 8, 12, 17, 19, 24, 26, 27, 28, 30, 33, 46, 49, 51]


## dataloader config
SHUFFLE = True
NUM_WORKERS = 4
PIN_MEMORY = True
NUM_EPOCHS = 100


## training
MODEL_ARCHITECTURE = "base"
# MODEL_ARCHITECTURE = "with_self_attention"
# MODEL_ARCHITECTURE = "with_gat"

WEIGHT_DECAY = 1e-4
if DATASET == "volleyball":
    LEARNING_RATE = 1e-4
    PERSON_LOSS_FACTOR = 8
    BATCH_SIZE = 3

elif DATASET == "CAD":
    LEARNING_RATE = 1e-5
    PERSON_LOSS_FACTOR = 10
    BATCH_SIZE = 4

PATIENCE = 5
DROPOUT = 0.5
NUM_SELF_ATTENTION_HEADS = 4
NUM_GAT_HEADS = 8

# SAVE_MODEL_EVERY = 1000    # save every N training batches
SAVE_MODEL_EPOCH = True       # save at end of epoch
ENABLE_CHECKPOINTS = True     # turn ON/OFF model saving
N_FOLDS = 5
# --- Resume config ---
# Set RESUME_RUN_ID to an existing run ID to resume, or None to start fresh.
# START_FOLD: 1-based. Folds before this are skipped entirely.
# START_EPOCH: 1-based. Only applies to START_FOLD; later folds start from epoch 0.
# RESUME_RUN_ID = "2026-07-04_11-01-50"   # e.g. "2026-05-24_10-00-00"
RESUME_RUN_ID = "2026-07-05_10-23-26"
START_FOLD    = 1      # 1-based
START_EPOCH   = 1      # 1-based, only used when resuming mid-fold
