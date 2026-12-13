
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# Page Configuration
st.set_page_config(
    page_title="Brain Tumor Classification",
    page_icon="🧠",
    layout="centered"
)

# Class Names
class_names = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

# Model Path
MODEL_PATH = (
    "models/best_efficientnetb0_finetuned.keras"
)

# Load Model
@st.cache_resource
def load_brain_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_brain_model()

# Application Heading
st.title("🧠 Brain Tumor Classification")
st.write(
    "Upload a brain MRI image to classify it "
    "into one of four categories."
)

st.divider()

# Image Upload
uploaded_file = st.file_uploader(
    "Upload Brain MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded MRI Image",
        use_container_width=True
    )

    if st.button("Predict Tumor Category"):

        resized_image = image.resize((224, 224))

        image_array = np.array(
            resized_image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        predictions = model.predict(
            image_array,
            verbose=0
        )[0]

        predicted_index = int(np.argmax(predictions))
        predicted_class = class_names[predicted_index]
        confidence = float(predictions[predicted_index]) * 100

        st.success("Prediction Completed!")

        st.subheader(
            f"Predicted Class: {predicted_class.upper()}"
        )

        st.metric(
            "Model Softmax Score",
            f"{confidence:.2f}%"
        )

        st.subheader("Class-wise Prediction Scores")

        for name, score in zip(class_names, predictions):

            st.write(f"**{name.upper()}**")
            st.progress(float(score))
            st.write(f"{score * 100:.2f}%")

st.divider()

st.caption(
    "Academic prototype only. "
    "Not intended for clinical diagnosis or medical decisions."
)
