
# dataset information
sequences_count = 44
cols = [
                "frame",
                "x1", "y1", "x2", "y2",
                "action",
                "social_activity",
                "track_id",
                "group_id"
            ]
NUM_INDIVIDUAL_ACTIVITY_CLASSES = 6

# individual activity recognition

compute_i3d_output = True

## original_dataloader config
BATCH_SIZE = 2
SHUFFLE = True
NUM_WORKERS = 4
PIN_MEMORY = True
NUM_EPOCHS = 100


## training
WEIGHT_DECAY = 1e-4
LEARNING_RATE = 1e-4
PATIENCE = 10

SAVE_MODEL_EVERY = 500    # save every N training batches
SAVE_MODEL_EPOCH = True       # save at end of epoch
ENABLE_CHECKPOINTS = True     # turn ON/OFF model saving