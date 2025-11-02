# Fruit Freshness Classifier — Reflection

## Project Summary
A Convolutional Neural Network and a MobileNetV2 transfer-learning model were developed to classify fruit images (strawberries, peaches, pomegranates) as Fresh or Rotten. The project includes a Streamlit app for real-time image classification.

## Dataset
- Source: Public dataset (Mendeley Data)
- Structure:
    ```
    dataset/
    ├── fresh/
    │   ├── strawberries/
    │   ├── peaches/
    │   └── pomegranates/
    └── rotten/
            ├── strawberries/
            ├── peaches/
            └── pomegranates/
    ```
- Total images: ~1,655  
- Classes: 2 (fresh, rotten)  
- Split: 1,324 train / 331 validation  
- Image size: 300×300 (white background)

## Model Development

### 1. Simple CNN
- Architecture: 3 × (Conv2D + MaxPool) → Flatten → Dense(256) → Dropout → Dense(2)  
- Parameters: ~44.95M  
- Training: ~12 epochs  
- Best results:
    - Train accuracy: 86%
    - Val accuracy: 92%
    - Train loss: 0.30
    - Val loss: 0.19  
- Saved: `models/simple_cnn.h5`

### 2. MobileNetV2 (Fine-tuned)
- Approach: Pretrained MobileNetV2 base (frozen initially) + custom head (Dropout + Dense(2))  
- Total parameters: ~2.26M (Trainable: 2,562)  
- Training: 8 epochs  
- Example results:
    - Accuracy: 72% → Val Accuracy: 100%
    - Loss: 0.53 → Val Loss: 0.000002  
- Saved: `models/mobilenetv2_finetuned.h5`

## Evaluation Summary
| Model         | Accuracy | Precision | Recall | F1-score |
|---------------|----------:|----------:|-------:|--------:|
| Simple CNN    | 92%      | 1.00      | 0.92   | 0.96    |
| MobileNetV2   | 100%     | 1.00      | 1.00   | 1.00    |

MobileNetV2 outperformed the custom CNN due to robust pretrained features.

## Insights & Analysis
- Data augmentation (rotation, zoom, flips) improved CNN robustness.  
- Near-perfect validation by MobileNetV2 suggests excellent feature extraction; inspect for dataset leakage or class imbalance effects.  
- No misclassifications observed on the validation set used.  
- Streamlit integration enabled quick, interactive model testing.

## Streamlit App
- Location: `App/app.py`  
- Features:
    - Upload images (.jpg, .jpeg, .png)
    - Display prediction (Fresh / Rotten) and confidence
    - Load and preprocess selected model
- Run:
    ```
    streamlit run App/app.py
    ```

## Key Libraries
- TensorFlow / Keras — model building & training  
- NumPy, Matplotlib, scikit-learn — analysis & visualization  
- Streamlit — deployment  
- Pillow — image handling

## Challenges & Solutions
| Challenge                       | Solution                                    |
|--------------------------------|---------------------------------------------|
| CNN overfitting                | Added Dropout, EarlyStopping                 |
| Imbalanced dataset             | Augmentation and balanced batch sampling     |
| Streamlit path errors          | Use `os.path.join()` and relative paths      |
| Transfer learning instability  | Freeze base layers, fine-tune head later     |

## Visualizations (Notebook)
- Training vs validation accuracy & loss curves  
- Confusion matrix  
- (No high-confidence misclassifications found)

## Key Takeaways
- Transfer learning (MobileNetV2) drastically improves accuracy and reduces training time.  
- Proper augmentation and training strategies mitigate overfitting on small datasets.  
- Streamlit is effective for quick model demos and user testing.  
- Documenting setup and results streamlines collaboration and reproduction.

## Conclusion
Both models perform well; MobileNetV2 provided perfect validation performance and integrates smoothly into the Streamlit app—demonstrating practical potential for automated fruit freshness detection in agriculture and retail scenarios.

## Author
- Name: Zakaria Said  
- Track: HamiSkills Internship — Machine Learning  
- Tech Stack: TensorFlow, Keras, Python, Streamlit
