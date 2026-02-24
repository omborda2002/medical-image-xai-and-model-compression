# Medical Image XAI and Model Compression

A computer vision project exploring two critical aspects of deploying deep learning in production: **Explainable AI (XAI)** for medical image classification and **model compression** for efficient anomaly detection.

## Project Overview

| Component | XAI Analysis | Model Compression |
|---|---|---|
| **Task** | Pneumonia detection from chest X-rays | Industrial anomaly detection |
| **Model** | ResNet18 (fine-tuned) | MobileNetV2 (fine-tuned) |
| **Dataset** | Chest X-Ray Pneumonia (Kaggle) | MVTec AD (synthetic anomalies) |
| **Techniques** | Grad-CAM, LIME | Pruning (magnitude & Hessian), Dynamic quantization |
| **Focus** | Interpreting model decisions | Reducing model size and latency |

---

## Part 1: Explainable AI for Medical Image Classification

Trained a ResNet18 model to detect pneumonia from chest X-rays, then applied two explainability methods to interpret its predictions.

### Training Improvements
- **Weighted loss function** (3x weight for NORMAL class) to handle 1:3 class imbalance
- **Extended training** (30 epochs with early stopping, patience=5)
- **Learning rate scheduling** (ReduceLROnPlateau)
- **Enhanced data augmentation** (rotation, flips, color jitter, affine transforms)

### Explainability Methods

**Grad-CAM** - Gradient-weighted Class Activation Mapping
- Generates pixel-level heatmaps showing which regions activate the model
- Uses gradients from the final convolutional layer (layer4)
- Fast computation, directly leverages model internals

**LIME** - Local Interpretable Model-Agnostic Explanations
- Segments images into superpixels and identifies which regions influence predictions
- Model-agnostic: works with any classifier
- Perturbation-based approach (1000 samples per explanation)

### Pipeline
```
download_data.py    -> Download chest X-ray dataset from Kaggle
train_model.py      -> Fine-tune ResNet18 with class imbalance handling
gradcam_explanations.py -> Generate Grad-CAM visualizations
lime_explanations.py    -> Generate LIME explanations
compare_results.py      -> Side-by-side Grad-CAM vs LIME comparison
detailed_analysis.py    -> Confusion matrix, ROC curve, confidence analysis
```

---

## Part 2: Model Compression for Anomaly Detection

Compressed a MobileNetV2 anomaly detection model using pruning and quantization while preserving accuracy.

### Synthetic Anomaly Generation
Generated training data by applying defects to normal MVTec images:
- Copy-paste texture augmentation
- Noise patches (Gaussian-blurred random noise)
- Synthetic scratches (random polylines)
- Occlusion patterns (random polygons)

### Compression Techniques

**Pruning** (40% channel sparsity budget)
- **One-shot pruning**: Single pruning step + 5 epochs fine-tuning
- **Iterative pruning**: 4 rounds of 10% pruning + 2 epochs fine-tuning each
- **Importance metrics**: Magnitude-based (L2 norm) and Hessian-based

**Dynamic Quantization**
- INT8 quantization applied to Linear layers
- Applied on top of the best pruned model

### Model Variants

| Model | Size | Technique |
|---|---|---|
| Baseline | 8.7 MB | No compression |
| Magnitude One-shot | 4.4 MB | L2 magnitude pruning |
| Magnitude Iterative | 6.0 MB | Iterative magnitude pruning |
| Hessian One-shot | 8.8 MB | Hessian-based pruning |
| Hessian Iterative | 4.5 MB | Iterative Hessian pruning |
| Quantized | 4.4 MB | Pruning + INT8 quantization |

### Pipeline
```
prepare_data.py   -> Generate synthetic anomalies from MVTec images
pruning.py        -> Train baseline, apply one-shot & iterative pruning
quantization.py   -> Apply dynamic quantization to best pruned model
```

---

## Results

Results are generated in the `results/` directory when running the scripts:

**XAI Analysis outputs:**
- Grad-CAM heatmap visualizations
- LIME superpixel explanations
- Side-by-side Grad-CAM vs LIME comparisons
- Confusion matrix, ROC curve, confidence distributions

**Model Compression outputs:**
- Confusion matrices for each model variant
- Size vs latency comparison charts
- Accuracy/Precision/Recall/F1 comparison across models
- Sparsity vs accuracy bubble plot

---

## Setup

### Prerequisites
- Python 3.9+
- Kaggle API credentials (for chest X-ray dataset download)
- MVTec AD dataset (for anomaly detection)

### Installation
```bash
git clone https://github.com/omborda2002/medical-image-xai-and-model-compression.git
cd medical-image-xai-and-model-compression
pip install -r requirements.txt
```

### Running Part 1 (XAI Analysis)
```bash
cd xai_analysis
python download_data.py
python train_model.py
python gradcam_explanations.py
python lime_explanations.py
python compare_results.py
python detailed_analysis.py
```

### Running Part 2 (Model Compression)
```bash
cd model_compression
python prepare_data.py
python pruning.py
python quantization.py
```

---

## Project Structure
```
medical-image-xai-and-model-compression/
├── README.md
├── requirements.txt
├── .gitignore
├── xai_analysis/
│   ├── download_data.py          # Dataset download (Kaggle API)
│   ├── train_model.py            # ResNet18 training with improvements
│   ├── gradcam_explanations.py   # Grad-CAM visualization generation
│   ├── lime_explanations.py      # LIME explanation generation
│   ├── compare_results.py        # Grad-CAM vs LIME comparison
│   ├── detailed_analysis.py      # Model evaluation and metrics
│   └── models/
│       └── training_history.txt  # Training logs
├── model_compression/
│   ├── prepare_data.py           # Synthetic anomaly generation
│   ├── pruning.py                # Baseline training + pruning experiments
│   ├── quantization.py           # Dynamic INT8 quantization
│   └── models/                   # Saved model weights (git-ignored)
└── results/
    ├── xai_analysis/             # XAI visualizations and analysis plots
    └── model_compression/        # Compression comparison charts
```

## Technologies

- **PyTorch** / **TorchVision** - Deep learning framework and pretrained models
- **pytorch-grad-cam** - Grad-CAM implementation
- **LIME** - Local Interpretable Model-Agnostic Explanations
- **torch-pruning** - Structured neural network pruning
- **scikit-learn** - Evaluation metrics (confusion matrix, ROC, classification report)
- **OpenCV** / **Pillow** - Image processing
- **Matplotlib** / **Seaborn** - Visualization
