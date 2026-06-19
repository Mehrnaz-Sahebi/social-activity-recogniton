
# dataset information
NUM_SEQUENCES = 44
cols = [
                "frame",
                "x1", "y1", "x2", "y2",
                "action",
                "social_activity",
                "track_id",
                "group_id",
            ]
NUM_INDIVIDUAL_ACTIVITY_CLASSES = 5
NUM_GROUP_ACTIVITY_CLASSES = 5

# individual activity recognition
## original_dataloader config
BATCH_SIZE = 4
SHUFFLE = True
NUM_WORKERS = 4
PIN_MEMORY = True
NUM_EPOCHS = 100


## training
# TRAIN_MODE = "without_context"
TRAIN_MODE = "with_context"
# TRAIN_MODE = "end_to_end"
# TRAIN_MODE = "with_gat"
PERSON_LOSS_FACTOR = 10

WEIGHT_DECAY = 1e-4
LEARNING_RATE = 1e-5
PATIENCE = 5
DROPOUT = 0.5

# SAVE_MODEL_EVERY = 1000    # save every N training batches
SAVE_MODEL_EPOCH = True       # save at end of epoch
ENABLE_CHECKPOINTS = True     # turn ON/OFF model saving
N_FOLDS = 5
# --- Resume config ---
# Set RESUME_RUN_ID to an existing run ID to resume, or None to start fresh.
# START_FOLD: 1-based. Folds before this are skipped entirely.
# START_EPOCH: 1-based. Only applies to START_FOLD; later folds start from epoch 0.
RESUME_RUN_ID = None   # e.g. "2026-05-24_10-00-00"
START_FOLD    = 1      # 1-based
START_EPOCH   = 1      # 1-based, only used when resuming mid-fold
