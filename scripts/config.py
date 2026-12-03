
class Config:
    SEED = 42

    # =========================
    # Models
    # =========================
    TEXT_MODEL_NAME = "bert-base-uncased"
    IMAGE_MODEL_NAME = "tf_efficientnet_b0"

    # Layers to unfreeze
    TEXT_MODEL_UNFREEZE = (
        "encoder.layer.10|"
        "encoder.layer.11|"
        "pooler"
    )

    # IMAGE_MODEL_UNFREEZE = r"^blocks\.6|^conv_head|^bn2"

    # last two stages + head
    IMAGE_MODEL_UNFREEZE = r"^blocks\.[56]|^conv_head|^bn2"

    USE_MASS = 1
    

    # =========================
    # Data
    # =========================
    DATA_DIR = "/kaggle/input/datasets/fourteenflames/nutrition/data"
    DISH_CSV = "dish.csv"
    INGREDIENTS_CSV = "ingredients.csv"
    IMG_DIR = "images"

    VAL_SIZE = 0.15

    # Original image ratio: 640 / 480 = 4 / 3
    IMG_HEIGHT = 224
    IMG_WIDTH = 288

    MAX_LEN = 128
    NUM_WORKERS = 4

    # =========================
    # Training
    # =========================
    BATCH_SIZE = 16
    EPOCHS = 50

    # Separate learning rates
    TEXT_LR = 1e-5
    IMAGE_LR = 1e-4
    HEAD_LR = 1e-3

    WEIGHT_DECAY = 1e-2

    # =========================
    # Regression head
    # =========================
    DROPOUT = 0.3
    HIDDEN_DIM = 256
    NUM_OUTPUTS = 1

    # =========================
    # Loss
    # =========================
    LOSS = "mae"

    # =========================
    # Training control
    # =========================
    PATIENCE = 5
    GRAD_CLIP = 1.0

    # =========================
    # Checkpoint
    # =========================
    SAVE_PATH = "best_model.pth"
