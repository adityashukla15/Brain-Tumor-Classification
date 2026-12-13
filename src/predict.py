import numpy as np
from tensorflow.keras.models import load_model
from src.preprocessing import preprocess_image

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

def predict_image(image_path, model_path="models/best_efficientnetb0_finetuned.keras"):
    model = load_model(model_path)
    image = preprocess_image(image_path)
    scores = model.predict(image, verbose=0)[0]
    index = int(np.argmax(scores))
    return CLASS_NAMES[index], scores
