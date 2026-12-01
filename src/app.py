
import streamlit as st

import torch

from PIL import Image

from src.Config import Config

from src.model import PetCNN

from src.dataset import (
    get_class_names,
    get_eval_transform
)


# ==========================================
# STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(

    page_title=Config.APP_TITLE,

    page_icon=Config.APP_ICON,

    layout=Config.APP_LAYOUT

)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    # Select device
    device = Config.get_device()

    # Check checkpoint
    if not Config.MODEL_PATH.exists():

        raise FileNotFoundError(
            "Model checkpoint not found. "
            "Please train the model first."
        )

    # Load checkpoint
    checkpoint = torch.load(

        Config.MODEL_PATH,

        map_location=device,

        weights_only=True

    )

# Get class names from checkpoint or current dataset
if "class_names" in checkpoint:
    class_names = checkpoint["class_names"]
else:
    class_names = get_class_names()

num_classes = checkpoint.get(
    "num_classes",
    len(class_names)
)

if len(class_names) != num_classes:
    raise ValueError("Class names and model output size do not match.")

    # Check current dataset class order
    current_class_names = get_class_names()

    if current_class_names != class_names:

        raise ValueError(
            "Dataset classes do not match the trained model. "
            "Please use the original dataset or retrain."
        )

    # Initialize model
    model = PetCNN(
        num_classes=num_classes
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, class_names, device


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    transform = get_eval_transform()

    image = image.convert(
        Config.IMAGE_FORMAT
    )

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_image(model, image_tensor, device):

    image_tensor = image_tensor.to(device)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        top_probabilities, top_indices = torch.topk(

            probabilities,

            k=min(
                Config.TOP_K_PREDICTIONS,
                probabilities.shape[1]
            ),

            dim=1

        )

    return top_probabilities, top_indices


# ==========================================
# APPLICATION INTERFACE
# ==========================================

st.title(
    f"{Config.APP_ICON} {Config.APP_TITLE}"
)

st.write(Config.APP_DESCRIPTION)

st.info(
    f"This model recognizes {Config.NUM_CLASSES_OVERRIDE or 'automatically detected'} "
    "classes from the configured dataset."
)


# ==========================================
# IMAGE UPLOADER
# ==========================================

uploaded_file = st.file_uploader(

    "Choose a pet image",

    type=Config.SUPPORTED_IMAGE_FORMATS

)


if uploaded_file is not None:

    try:

        image = Image.open(
            uploaded_file
        ).convert(Config.IMAGE_FORMAT)

        st.subheader("Uploaded Image")

        st.image(
            image,
            caption="Your uploaded pet image"
        )

        if st.button("Predict Breed"):

            with st.spinner("Analyzing image..."):

                model, class_names, device = load_model()

                image_tensor = preprocess_image(image)

                top_probabilities, top_indices = predict_image(

                    model,

                    image_tensor,

                    device

                )

            st.success("Prediction completed!")

            st.caption(
                f"Processing device: {device}"
            )

            st.subheader("Prediction Results")

            # Best prediction
            best_index = top_indices[0][0].item()

            best_confidence = (
                top_probabilities[0][0].item() * 100
            )

            st.markdown(
                f"### Predicted Breed: {class_names[best_index]}"
            )

            st.metric(
                "Prediction Confidence",
                f"{best_confidence:.2f}%"
            )

            # Top predictions
            st.subheader(
                f"Top {len(top_indices[0])} Predictions"
            )

            for probability, index in zip(

                top_probabilities[0],

                top_indices[0]

            ):

                breed = class_names[index.item()]

                confidence = probability.item() * 100

                st.write(
                    f"**{breed}** — {confidence:.2f}%"
                )

                st.progress(
                    float(probability.item())
                )

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )


else:

    st.caption(
        "Upload an image to begin."
    )
