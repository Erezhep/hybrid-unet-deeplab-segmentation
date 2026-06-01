# Satellite Image Segmentation for Urban Area Detection

Deep learning project focused on semantic segmentation of urban areas and buildings in satellite imagery using a hybrid architecture that combines the strengths of U-Net and DeepLabV3+.

## Project Objective

The goal of this project is to develop a hybrid neural network architecture that combines the symmetric encoder-decoder structure of U-Net with the multi-scale contextual understanding provided by DeepLabV3+ Atrous Spatial Pyramid Pooling (ASPP).

The proposed approach aims to improve segmentation accuracy in complex urban environments, including buildings with varying shapes, sizes, and shadow conditions.

## Dataset

**Massachusetts Buildings Dataset**

Source:
https://www.kaggle.com/datasets/balraj98/massachusetts-buildings-dataset

### Data Processing

* Original images (1500×1500 px) were divided into 256×256 patches.
* Data augmentation techniques were applied:

  * Rotation
  * Horizontal/Vertical Flip
  * Color Jitter
  * Random Resized Crop

## Proposed Architecture

### Encoder

* ResNet-34 (pretrained)

### Bottleneck

* Atrous Spatial Pyramid Pooling (ASPP) module from DeepLabV3+

### Decoder

* U-Net style decoder for accurate spatial reconstruction

This architecture combines feature extraction capabilities with multi-scale context aggregation for improved segmentation performance.

## Technology Stack

* Python
* PyTorch
* segmentation_models_pytorch
* Albumentations
* Matplotlib
* Streamlit

## Evaluation Metrics

* Intersection over Union (IoU)
* Dice Coefficient (F1 Score)
* Binary Cross Entropy Loss
* Dice Loss

## Installation

Clone the repository:

```bash
git clone https://github.com/Erezhep/satellite-image-segmentation.git
cd satellite-image-segmentation
```

Create a virtual environment:

```bash
python -m venv venv
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Model Weights

The trained model weights are not included in the repository because of file size limitations.

Download:

Google Drive:
https://drive.google.com/file/d/1ufyNuwPhNP_eR8udJt_U8f1JkDhH05M8/view

Place the downloaded file in the project root directory.

## Run Application

```bash
streamlit run app.py
```

## Future Improvements

* Larger and more diverse datasets
* Transformer-based segmentation architectures
* Model deployment as a web service
* Performance optimization for real-time inference

---

### Academic Information

Bachelor Thesis:

**"Semantic Segmentation of Urban Areas in Satellite Imagery Using Deep Learning Models"**

Astana International University

Author: Bekarys Erezhep
