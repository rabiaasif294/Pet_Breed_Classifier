
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from sklearn.model_selection import train_test_split

from src.Config import Config


# ==========================================
# GET DATASET CLASS
# ==========================================

def get_dataset_class():

    dataset_class = getattr(
        datasets,
        Config.DATASET_CLASS
    )

    return dataset_class


# ==========================================
# GET CLASS NAMES
# ==========================================

def get_class_names():

    DatasetClass = get_dataset_class()

    dataset = DatasetClass(
        root=str(Config.DATA_DIR),
        split=Config.TRAIN_SPLIT,
        target_types=Config.TARGET_TYPES,
        download=Config.DOWNLOAD_DATASET
    )

    if hasattr(dataset, "classes"):
        return dataset.classes

    if hasattr(dataset, "class_to_idx"):
        return [
            name for name, index in sorted(
                dataset.class_to_idx.items(),
                key=lambda item: item[1]
            )
        ]

    raise ValueError(
        "Unable to retrieve class names from dataset."
    )


# ==========================================
# IMAGE TRANSFORMATIONS
# ==========================================

def get_train_transform():

    transformations = [

        transforms.Resize(
            (Config.IMAGE_SIZE, Config.IMAGE_SIZE)
        )
    ]

    if Config.RANDOM_HORIZONTAL_FLIP:

        transformations.append(
            transforms.RandomHorizontalFlip(
                p=Config.HORIZONTAL_FLIP_PROBABILITY
            )
        )

    if Config.RANDOM_ROTATION:

        transformations.append(
            transforms.RandomRotation(
                Config.ROTATION_DEGREES
            )
        )

    transformations.extend([

        transforms.ToTensor(),

        transforms.Normalize(
            Config.IMAGE_MEAN,
            Config.IMAGE_STD
        )

    ])

    return transforms.Compose(transformations)


def get_eval_transform():

    return transforms.Compose([

        transforms.Resize(
            (Config.IMAGE_SIZE, Config.IMAGE_SIZE)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            Config.IMAGE_MEAN,
            Config.IMAGE_STD
        )

    ])


# ==========================================
# GET DATASET LABELS
# ==========================================

def get_dataset_labels(dataset):

    if hasattr(dataset, Config.LABEL_ATTRIBUTE):

        return getattr(
            dataset,
            Config.LABEL_ATTRIBUTE
        )

    if hasattr(dataset, "targets"):

        return dataset.targets

    raise AttributeError(
        "Dataset labels could not be found. "
        "Update LABEL_ATTRIBUTE in Config.py."
    )


# ==========================================
# LOAD DATASETS
# ==========================================

def get_dataloaders():

    DatasetClass = get_dataset_class()

    train_transform = get_train_transform()

    eval_transform = get_eval_transform()

    # Original dataset for stratified splitting
    raw_dataset = DatasetClass(
        root=str(Config.DATA_DIR),
        split=Config.TRAIN_SPLIT,
        target_types=Config.TARGET_TYPES,
        download=Config.DOWNLOAD_DATASET
    )

    labels = get_dataset_labels(raw_dataset)

    # Detect class names
    class_names = get_class_names()

    if Config.NUM_CLASSES_OVERRIDE is not None:

        num_classes = Config.NUM_CLASSES_OVERRIDE

    else:

        num_classes = len(class_names)

    if len(class_names) != num_classes:

        raise ValueError(
            "Class count does not match dataset class names."
        )

    indices = list(range(len(raw_dataset)))

    # Stratified train-validation split
    train_indices, val_indices = train_test_split(

        indices,

        test_size=Config.VALIDATION_SIZE,

        random_state=Config.RANDOM_SEED,

        stratify=labels

    )

    # Training dataset
    train_dataset = DatasetClass(

        root=str(Config.DATA_DIR),

        split=Config.TRAIN_SPLIT,

        target_types=Config.TARGET_TYPES,

        transform=train_transform,

        download=Config.DOWNLOAD_DATASET

    )

    # Validation dataset
    val_dataset = DatasetClass(

        root=str(Config.DATA_DIR),

        split=Config.TRAIN_SPLIT,

        target_types=Config.TARGET_TYPES,

        transform=eval_transform,

        download=Config.DOWNLOAD_DATASET

    )

    # Official test dataset
    test_dataset = DatasetClass(

        root=str(Config.DATA_DIR),

        split=Config.TEST_SPLIT,

        target_types=Config.TARGET_TYPES,

        transform=eval_transform,

        download=Config.DOWNLOAD_DATASET

    )

    # Data loaders
    train_loader = DataLoader(

        Subset(train_dataset, train_indices),

        batch_size=Config.BATCH_SIZE,

        shuffle=Config.SHUFFLE_TRAIN,

        num_workers=Config.NUM_WORKERS,

        pin_memory=(
            Config.PIN_MEMORY
            and Config.get_device().type == "cuda"
        )

    )

    val_loader = DataLoader(

        Subset(val_dataset, val_indices),

        batch_size=Config.BATCH_SIZE,

        shuffle=Config.SHUFFLE_VALIDATION,

        num_workers=Config.NUM_WORKERS

    )

    test_loader = DataLoader(

        test_dataset,

        batch_size=Config.BATCH_SIZE,

        shuffle=Config.SHUFFLE_TEST,

        num_workers=Config.NUM_WORKERS

    )

    return (
        train_loader,
        val_loader,
        test_loader,
        class_names,
        num_classes
    )
