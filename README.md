# Dual-LVT: A Dual Attention Language-Vision Transformer for Tumor Segmentation

## Overview
Dual-LVT is a multimodal segmentation model that fully integrates large language models (LLMs) to enhance medical image analysis. It employs a dual attention mechanism, where language features from LLM-generated clinical notes serve as queries to guide segmentation, enabling a more effective fusion of vision and text. Additionally, the Adaptive Hounsfield Unit (AdaHU) Clipping Module dynamically adjusts CT preprocessing, improving robustness across imaging devices. 

![Framework](assets/framework.png)

## Features
- Dual Attention Mechanism: Dual-LVT enables both language and visual features to function as queries and keys, ensuring a more comprehensive cross-modal feature fusion.
- Adaptive HU Clipping (AdaHU) Module: Dynamically adjusts CT image preprocessing by grouping images into different HU clipping ranges, addressing variations across imaging devices.
- Comprehensive Evaluation: Extensive experiments on multiple 2D segmentation and 3D volume delineation benchmarks, showing superior accuracy and robustness compared to state-of-the-art models.

## Dataset
We evaluate Dual-LVT on three publicly available datasets:

#### 1. RADCURE
The RADCURE dataset is a collection of CT scans for head-and-neck tumor segmentation. The dataset includes:
- High-resolution CT scans from diverse imaging devices.
- Expert-annotated tumor segmentation masks.
- Clinical notes from radiation oncologists, which are utilized by LLMs to improve segmentation accuracy.

For more information and to download the dataset, please visit the **[official RADCURE website](https://www.cancerimagingarchive.net/collection/radcure/)**.

#### 2. QaTa-COV19
The QaTa-COV19 dataset is a chest X-ray image collection designed for COVID-19 infection region segmentation. The dataset includes:
- Chest X-ray scans.
- Expert-annotated infection masks. 
- Professional text annotations (extended in [Li et al. 2023](https://github.com/HUANGLIZI/LViT)) for multimodal learning.
  
For more information and to download the dataset, please visit the **[QaTa-COV19 dataset page](https://www.kaggle.com/datasets/aysendegerli/qatacov19-dataset)**.

#### 3. MosMedData+
The MosMed+ dataset is a lung CT collection widely used for COVID-19 related imaging research. The dataset includes:
- Lung CT images.
- Expert-annotated lesion masks. 
- Professional text annotations (extended in [Li et al. 2023](https://github.com/HUANGLIZI/LViT)) for multimodal learning.

For more information and to download the dataset, please visit the **[MosMedData+ dataset page](https://www.kaggle.com/datasets/maedemaftouni/covid19-ct-scan-lesion-segmentation-dataset)**.

