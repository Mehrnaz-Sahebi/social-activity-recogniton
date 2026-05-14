
# dataset information
sequences_count = 44
cols = [
                "frame",
                "x1", "y1", "x2", "y2",
                "action",
                "social_activity",
                "track_id",
                "group_id",
                "group_activity",
            ]
NUM_INDIVIDUAL_ACTIVITY_CLASSES = 5
NUM_GROUP_ACTIVITY_CLASSES = 5

# individual activity recognition
## original_dataloader config
BATCH_SIZE = 2
SHUFFLE = True
NUM_WORKERS = 4
PIN_MEMORY = True
NUM_EPOCHS = 100


## training
# TRAIN_MODE = "without_context"
# TRAIN_MODE = "with_context"
TRAIN_MODE = "end_to_end"
GROUP_LOSS_FACTOR = 1.0

WEIGHT_DECAY = 1e-4
LEARNING_RATE = 1e-4
PATIENCE = 10
DROPOUT = 0.5

SAVE_MODEL_EVERY = 500    # save every N training batches
SAVE_MODEL_EPOCH = True       # save at end of epoch
ENABLE_CHECKPOINTS = True     # turn ON/OFF model saving
RESUME_FROM = None

