
import streamlit as st
import torch

from PIL import Image

from src.Config import Config
from src.model import PetCNN
from src.resnet_model import PetResNet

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
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_model(model_name):

    device = Config.get_device()

    if model_name == "Conventional CNN":

        model_path = Config.MODEL_PATH
        model = PetCNN

    else:

        model_path = Config.RESNET_MODEL_PATH
        model = PetResNet

    if not model_path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {model_path}"
        )

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    class_names = checkpoint["class_names"]
    num_classes = checkpoint["num_classes"]

    if len(class_names) != num_classes:
        raise ValueError(
            "Class names and model output size do not match."
        )

    current_class_names = get_class_names()

    if current_class_names != class_names:
        raise ValueError(
            "Dataset classes do not match the trained model."
        )

    if model_name == "Conventional CNN":

        loaded_model = model(
            num_classes=num_classes
        ).to(device)

    else:

        loaded_model = model(
            num_classes=num_classes,
            pretrained=False
        ).to(device)

    loaded_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    loaded_model.eval()

    return loaded_model, class_names, device


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    transform = get_eval_transform()

    image = image.convert(Config.IMAGE_FORMAT)

    image_tensor = transform(image)

    return image_tensor.unsqueeze(0)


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
    "Select a trained model and upload a cat or dog image "
    "to predict its breed. No training is required."
)


# ==========================================
# MODEL SELECTION
# ==========================================

selected_model = st.selectbox(
    "Select Model",
    [
        "Conventional CNN",
        "ResNet18"
    ]
)

st.caption(
    f"Selected model: {selected_model}"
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

                model, class_names, device = load_model(
                    selected_model
                )

                image_tensor = preprocess_image(image)

                top_probabilities, top_indices = predict_image(
                    model,
                    image_tensor,
                    device
                )

            st.success("Prediction completed!")

            st.caption(
                f"Model: {selected_model} | Device: {device}"
            )

            st.subheader("Prediction Results")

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

            st.subheader("Top Predictions")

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
