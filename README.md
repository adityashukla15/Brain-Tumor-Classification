# 🧠 Brain Tumor Classification Using Deep Learning

A deep learning-based brain tumor classification project that analyzes MRI images and predicts one of four categories using a fine-tuned **EfficientNetB0** model.

The project includes model evaluation, image preprocessing, prediction functionality, and an interactive Streamlit web application.

## 🚀 Live Demo

**[Try Brain Tumor Classification]([https://brain-tumor-classification-cqr3hckhaxygxpxmzkocm2.streamlit.app/](https://brain-tumor-classification-kutsnvr7x6emseqmfmwzgw.streamlit.app/))**

Upload a brain MRI image and get a predicted category along with class-wise prediction scores.

## 📌 Project Overview

Brain tumor classification using MRI images is an important application of medical image analysis.

This project uses transfer learning with EfficientNetB0 to classify MRI images into four categories:

- Glioma
- Meningioma
- No Tumor
- Pituitary

The trained model is integrated into a Streamlit application to make predictions through a simple web interface.

## 🎯 Model Performance

**Selected Model:** Fine-tuned EfficientNetB0

**Final Test Accuracy: 91.21%**

| Metric | Result |
|---|---:|
| Model Architecture | EfficientNetB0 |
| Test Accuracy | 91.21% |
| Input Image Size | 224 × 224 |
| Input Channels | RGB (3) |
| Output Classes | 4 |

The model was evaluated using classification metrics, including precision, recall, F1-score, and confusion matrices.

*Note: These results represent performance on the project's test dataset and do not establish clinical accuracy.*

## 🛠️ Tech Stack

- **Programming Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Model Architecture:** EfficientNetB0
- **Image Processing:** Pillow, NumPy
- **Data Analysis:** Pandas, Matplotlib, Scikit-learn
- **Web Application:** Streamlit
- **Version Control:** Git, GitHub
- **Model Storage:** Git LFS
- **Deployment:** Streamlit Community Cloud

## 📂 Project Structure

```text
Brain_Tumor_Classification/
│
├── data/
│   ├── raw/
│   └── processed/
│       └── brain_tumor_split_manifest.csv
│
├── notebooks/
│   └── Brain_Tumor_Classification.ipynb
│
├── models/
│   └── best_efficientnetb0_finetuned.keras
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── reports/
│   └── figures/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 📊 Dataset

The project uses a brain MRI dataset containing approximately **7,200 images** across four categories.

Dataset classes:

1. Glioma
2. Meningioma
3. No Tumor
4. Pituitary

A dataset split manifest is maintained in `data/processed/` to document the dataset split.

**Note:** Raw MRI images are not included in this repository due to dataset size. The trained model is stored using Git Large File Storage (Git LFS).

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/adityashukla15/Brain-Tumor-Classification.git

cd Brain-Tumor-Classification
```

### 2. Install Git LFS

Install Git LFS if it is not already available:

```bash
git lfs install
```

Pull the model file:

```bash
git lfs pull
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

Use Python 3.12 for the deployment environment.

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🖥️ Application Features

- Upload brain MRI images in JPG, JPEG, or PNG format.
- Automatic image resizing to 224 × 224.
- MRI image classification into four categories.
- Display the predicted category.
- Display the model's softmax score.
- View class-wise prediction scores.
- Interactive Streamlit interface.

## 🧪 Model Workflow

1. Load and inspect the MRI dataset.
2. Prepare and split the dataset.
3. Perform image preprocessing.
4. Train and evaluate multiple deep learning architectures.
5. Compare model performance.
6. Select and fine-tune EfficientNetB0.
7. Evaluate the final model on the test dataset.
8. Save and reload the trained model.
9. Integrate the model into Streamlit.
10. Deploy the application using Streamlit Community Cloud.

## 🔮 Future Improvements

- Improve generalization across different MRI datasets.
- Add Grad-CAM visualization for model interpretability.
- Expand evaluation using external datasets.
- Improve prediction confidence calibration.
- Add more detailed model evaluation reports.
- Enhance the web application interface.

## ⚠️ Disclaimer

This project is developed for **educational and research purposes only**.

It is not a clinically validated diagnostic system and must not be used for medical diagnosis, treatment decisions, or other clinical purposes.

The displayed softmax score is not a clinically calibrated probability.

Always consult qualified medical professionals for medical evaluation.

## 👨‍💻 Author

**Aditya Shukla**

B.Tech – Computer Science and Engineering (Cloud Computing)

GitHub: [@adityashukla15](https://github.com/adityashukla15)

---

⭐ If you find this project interesting, consider giving the repository a star!urposes only.
Not intended for clinical diagnosis.
