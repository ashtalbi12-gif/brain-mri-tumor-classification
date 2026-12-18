# Brain MRI Tumor Classification with Deep Learning

Computer Vision project focused on the multi-class classification of brain MRI scans into three categories: **glioma** (`brain_glioma`), **meningioma** (`brain_menin`), and **tumor** (`brain_tumor`), comparing a Convolutional Neural Network (CNN) trained from scratch against *Transfer Learning* with **EfficientNetV2S** and a *soft-voting ensemble*.

## Project Objective
Develop and evaluate a reproducible *Deep Learning* pipeline for medical image classification, with special attention to class balance, *overfitting* prevention, and error analysis.

## Dataset
- **Source:** [Brain Cancer MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/orvile/brain-cancer-mri-dataset)
- **Total images:** 6,056 (original dimensions `512x512x3`, pixel range `0-255`)
- **Class distribution:**
  - `brain_glioma`: 2,004 images (33.09%)
  - `brain_menin`: 2,004 images (33.09%)
  - `brain_tumor`: 2,048 images (33.82%)
- **Split:** 75% *train* / 15% *validation* / 10% *test*, resized to `128x128`.

*(Note: Images are not included in the repository due to file size and privacy; they are downloaded automatically via `kagglehub` in `src/data_prep.py`).*

![Brain MRI Samples](results/Figure_1.png)

## Repository Structure
```text
brain-mri-tumor-classification/
├── data/               # Local data directory (ignored in Git)
├── models/             # Trained models (.keras, ignored in Git)
├── results/            # Generated plots (MRI samples, training curves, confusion matrix)
├── src/
│   ├── data_prep.py    # Download, EDA, train/val/test split, and data augmentation
│   ├── train.py        # CNN from scratch, EfficientNetV2S (frozen and fine-tuned)
│   └── evaluate.py     # Evaluation, soft-voting ensemble, and error analysis
├── .gitignore
├── README.md
└── requirements.txt
```

## Methodology
1. **Exploration & Preprocessing (`src/data_prep.py`):** Class balance verification, visual inspection, resizing to `128x128`, and *data augmentation* applied only to the training set (`RandomRotation`, `RandomFlip`, `RandomBrightness`, `RandomContrast`).
2. **CNN from Scratch (`src/train.py`):** Convolutional architecture with two `Conv2D + BatchNormalization + MaxPooling2D` blocks, `L2` regularization, `Dropout(0.5)`, and `EarlyStopping`, trained both without and with *data augmentation*.
3. **Transfer Learning & Fine-Tuning (`src/train.py`):** **EfficientNetV2S** pre-trained on ImageNet (`include_top=False`) with `GlobalAveragePooling2D + Dropout(0.5) + Dense(3, softmax)`, first unfreezing the last 3 layers and then performing full *fine-tuning* (`lr=0.0001`).
4. **Ensemble & Evaluation (`src/evaluate.py`):** *Soft-voting* ensemble combining the regularized CNN and both *Transfer Learning* models, reporting `accuracy`, `classification_report`, confusion matrix, and an error analysis table.

## Comparative Results
| Model | Architecture / Config | Accuracy (Test) | Loss (Test) | Observations |
| :--- | :--- | :---: | :---: | :--- |
| Baseline | CNN from scratch (no *augmentation*) | **75.24%** | — | Instability and *overfitting* after epoch 8 |
| CNN + Augmentation | CNN from scratch with *data augmentation* | **89.81%** | — | Significant generalization boost (+14.57%) |
| Transfer Learning | EfficientNetV2S (last 3 layers unfrozen) | **97.57%** | 0.0890 | Fast and stable convergence in 10 epochs |
| Fine-Tuning | EfficientNetV2S (all layers, `lr=0.0001`) | **98.38%** | 0.0486 | Best individual model |

## How to Run Locally

1. Clone the repository:
   ```bash
   git clone [https://github.com/ashtalbi12-gif/brain-mri-tumor-classification.git](https://github.com/ashtalbi12-gif/brain-mri-tumor-classification.git)
   cd brain-mri-tumor-classification
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\Activate.ps1
   # On Linux/Mac:
   source venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the pipeline:
   ```bash
   python src/data_prep.py
   python src/train.py
   python src/evaluate.py
   ```