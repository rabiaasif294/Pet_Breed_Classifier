
from pathlib import Path
import torch


class Config:

    # ==========================================
    # 1. PROJECT PATHS
    # ==========================================

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    SRC_DIR = PROJECT_ROOT / "src"
    DATA_DIR = PROJECT_ROOT / "data"
    OUTPUT_DIR = PROJECT_ROOT / "outputs"
    RESULTS_DIR = PROJECT_ROOT / "results"

    MODEL_PATH = OUTPUT_DIR / "best_model.pth"
    RESNET_MODEL_PATH = OUTPUT_DIR / "resnet18_best.pth"

    TRAINING_HISTORY_PATH = RESULTS_DIR / "training_history.csv"
    LOSS_GRAPH_PATH = RESULTS_DIR / "loss_curve.png"
    ACCURACY_GRAPH_PATH = RESULTS_DIR / "accuracy_curve.png"
    CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"
    CLASSIFICATION_REPORT_PATH = RESULTS_DIR / "classification_report.csv"
    TEST_ACCURACY_PATH = RESULTS_DIR / "test_accuracy.txt"

    # ==========================================
    # 2. DATASET CONFIGURATION
    # ==========================================

    DATASET_NAME = "Oxford-IIIT Pet"
    DATASET_CLASS = "OxfordIIITPet"
    NUM_CLASSES_OVERRIDE = None

    TRAIN_SPLIT = "trainval"
    TEST_SPLIT = "test"
    TARGET_TYPES = "category"
    DOWNLOAD_DATASET = False

    LABEL_ATTRIBUTE = "_labels"

    VALIDATION_SIZE = 0.2
    RANDOM_SEED = 42

    # ==========================================
    # 3. IMAGE CONFIGURATION
    # ==========================================

    IMAGE_SIZE = 224
    IMAGE_CHANNELS = 3
    IMAGE_FORMAT = "RGB"

    IMAGE_MEAN = [0.485, 0.456, 0.406]
    IMAGE_STD = [0.229, 0.224, 0.225]

    SUPPORTED_IMAGE_FORMATS = [
        "jpg",
        "jpeg",
        "png"
    ]

    # ==========================================
    # 4. DATA AUGMENTATION
    # ==========================================

    RANDOM_HORIZONTAL_FLIP = True
    HORIZONTAL_FLIP_PROBABILITY = 0.5

    RANDOM_ROTATION = True
    ROTATION_DEGREES = 10

    # ==========================================
    # 5. DATA LOADER CONFIGURATION
    # ==========================================

    BATCH_SIZE = 32
    NUM_WORKERS = 0

    SHUFFLE_TRAIN = True
    SHUFFLE_VALIDATION = False
    SHUFFLE_TEST = False

    PIN_MEMORY = True

    # ==========================================
    # 6. CNN MODEL CONFIGURATION
    # ==========================================

    MODEL_NAME = "PetCNN"

    CONV_CHANNELS = [32, 64, 128, 256]

    KERNEL_SIZE = 3
    PADDING = 1
    POOL_SIZE = 2

    FC_HIDDEN_SIZE = 256
    DROPOUT_RATE = 0.4

    # ==========================================
    # 7. TRAINING CONFIGURATION
    # ==========================================

    EPOCHS = 5
    LEARNING_RATE = 0.001

    OPTIMIZER = "Adam"
    LOSS_FUNCTION = "CrossEntropyLoss"

    # ==========================================
    # 8. DEVICE CONFIGURATION
    # ==========================================

    DEVICE_PREFERENCE = "auto"

    @staticmethod
    def get_device():

        if Config.DEVICE_PREFERENCE == "cpu":
            return torch.device("cpu")

        if Config.DEVICE_PREFERENCE == "cuda":

            if torch.cuda.is_available():
                return torch.device("cuda")

            raise RuntimeError(
                "CUDA was requested but is not available."
            )

        if Config.DEVICE_PREFERENCE == "mps":

            if (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            ):
                return torch.device("mps")

            raise RuntimeError(
                "MPS was requested but is not available."
            )

        if torch.cuda.is_available():
            return torch.device("cuda")

        if (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return torch.device("mps")

        return torch.device("cpu")

    # ==========================================
    # 9. EVALUATION CONFIGURATION
    # ==========================================

    TOP_K_PREDICTIONS = 3
    ZERO_DIVISION = 0

    CONFUSION_MATRIX_FIGSIZE = (16, 14)
    TRAINING_FIGSIZE = (8, 5)

    PLOT_DPI = 200

    # ==========================================
    # 10. STREAMLIT CONFIGURATION
    # ==========================================

    APP_TITLE = "Pet Breed Classifier"
    APP_ICON = "🐱"

    APP_LAYOUT = "centered"
    APP_PORT = 8502

    APP_DESCRIPTION = (
        "Upload a picture of a cat or dog "
        "and let the CNN predict its breed."
    )
