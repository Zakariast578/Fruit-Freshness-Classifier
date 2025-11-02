# Fruit Freshness Classifier

## Overview

This project builds and deploys deep learning models that distinguish fresh fruit from rotten fruit. Two TensorFlow models are included: a custom convolutional neural network trained from scratch and a MobileNetV2 model fine-tuned through transfer learning. A Streamlit application wraps the simple CNN model to offer an interactive demo that classifies user-uploaded fruit images in real time.

## Repository Structure

- `Fruit_Freshness_Classifier.ipynb` trains and evaluates both models, including data preprocessing, augmentation, and performance analysis.
- `App/app.py` implements the Streamlit interface for the simple CNN model and handles image preprocessing and inference.
- `App/requirements.txt` lists the Python dependencies required to run the web application.
- `models/` stores the serialized TensorFlow models (`simple_cnn.h5` and `mobilenetv2_finetuned.h5`).
- `dataset/Fruit_Freshness/` contains the image dataset organized by freshness label and fruit type.
- `validation_predictions.csv` records predicted labels that support evaluation and reporting.
- `reflection_paper.md` captures lessons learned, challenges, and project reflections.

## Dataset

The dataset originates from Mendeley Data and contains 1,655 images of strawberries, peaches, and pomegranates photographed against a white background. Images are grouped into `fresh` and `rotten` directories, each with separate folders for the supported fruits. Training and validation splits used during development are 1,324 and 331 images respectively. Images are resized to 300x300 pixels before being passed to the models.

## Models

1. **Simple CNN**: A custom architecture with three convolutional blocks followed by dense layers, trained end-to-end. Saved to `models/simple_cnn.h5` and used by the Streamlit app.
2. **MobileNetV2 Fine-Tuned**: A transfer learning approach that freezes the MobileNetV2 base and fine-tunes a lightweight classification head. Saved to `models/mobilenetv2_finetuned.h5`.

See the notebook for training details, metrics, and visualizations such as accuracy and loss curves, confusion matrices, and prediction analyses.

## Streamlit Application

The Streamlit app provides a simple interface for uploading fruit images in JPG or PNG format. Images are resized, normalized, and passed to the simple CNN model for prediction. Confidence scores and textual feedback are displayed to users.

To launch the app locally:

```bash
cd App
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
streamlit run app.py
```

The commands above assume a Windows environment with `bash.exe` available. Adjust activation commands if you use a different shell.

## Screenshots

Below are a few screenshots that illustrate the app UI, predictions, and model evaluation results.

### App UI

![App start screen](./screenshots/start-point.png)

### Sample Prediction

![Sample prediction view](./screenshots/sample-Pred.png)

### Fresh vs Rotten Examples

![Fresh example](./screenshots/fresh.png)

![Rotten example](./screenshots/rotten.png)

### Training and Evaluation

Confusion Matrix:

![Confusion matrix](./screenshots/Con-Matrix.png)

Before vs After Fine-Tuning:

![Before fine-tuning](./screenshots/B-fineTuned.png)

![After fine-tuning](./screenshots/After-Fine-Tuned.png)

Model Performance Comparison:

![Model comparison chart](./screenshots/Comparison.png)

## Notes

- Run Fruit_Freshness_Classifier.ipynb before launching the Streamlit app to generate the model files in the `models/` folder.
- The TensorFlow `.h5` files are not included in this repository (too large for GitHub). Either:
    - Train the models locally using the notebook, or
    - Download pretrained `.h5` files if provided and place them in `models/`.
- Expected filenames:
    - `models/simple_cnn.h5` — required by `App/app.py` (Streamlit demo)
    - `models/mobilenetv2_finetuned.h5` — optional (for evaluation/fine-tuning)
- After adding or training models, restart the Streamlit app so it loads the new files.
- If you change filenames or paths, update `App/app.py` to load the correct model.
- Note: training can be time-consuming and may benefit from a GPU.

## Reproducing Model Training

1. Create and activate a Python 3.10+ virtual environment.
2. Install core dependencies:

   ```bash
   pip install tensorflow streamlit pillow numpy matplotlib scikit-learn
   ```

3. Place the dataset under `dataset/Fruit_Freshness/` using the folder layout shown above.
4. Open and run `Fruit_Freshness_Classifier.ipynb` in Jupyter or VS Code to preprocess data, train both models, and export the `.h5` files to the `models/` directory.

## Evaluation Assets

- `validation_predictions.csv` contains model outputs that back the reflection paper and qualitative analysis.
- `reflection_paper.md` summarizes experimental findings, deployment notes, and key takeaways from the internship project.

## Acknowledgements

- HamiSkills Internship – Machine Learning Track for providing project guidance.
- Mendeley Data contributors for sharing the fruit freshness dataset that underpins the models.
