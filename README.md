# NEUROINSIGHT ASD

## An Explainable Deep Learning-Based Structural Brain MRI Analysis and Research Reporting System for Autism Spectrum Disorder

**Project Type:** MCA Final Year Project  
**Domain:** Deep Learning, Explainable AI and Medical Image Analysis  
**Development Status:** Under Development

## Overview

NEUROINSIGHT ASD is an explainable deep learning-based research system designed to investigate brain imaging patterns associated with Autism Spectrum Disorder (ASD) using structural Magnetic Resonance Imaging (MRI).

The system aims to integrate three-dimensional deep learning models, explainable artificial intelligence, reliability assessment, interactive MRI visualization and automated research reporting into a unified academic research platform.

## Objectives

- Investigate ASD-associated structural brain imaging patterns using deep learning.
- Perform structural MRI preprocessing and image quality assessment.
- Develop and evaluate 3D-CNN and 3D-ResNet models.
- Compare the performance of multiple deep learning models.
- Generate interpretable MRI heatmaps using 3D Grad-CAM.
- Provide axial, coronal and sagittal MRI visualization.
- Present prediction uncertainty, image-quality warnings and model limitations.
- Develop an interactive Streamlit graphical user interface.
- Generate structured, downloadable PDF research reports.

## Proposed Features

### Structural MRI Analysis

Processing and analysis of structural brain MRI scans using appropriate preprocessing and image quality assessment techniques.

### Deep Learning Models

- 3D Convolutional Neural Network (3D-CNN)
- 3D Residual Network (3D-ResNet)
- Comparative model performance evaluation

### Explainable Artificial Intelligence

3D Grad-CAM heatmaps highlighting MRI regions that influence model predictions.

### Interactive MRI Visualization

Visualization of structural brain MRI scans in three anatomical planes:

- Axial
- Coronal
- Sagittal

### Reliability Assessment

- Prediction uncertainty
- Image-quality warnings
- Model limitations
- Support for cautious interpretation of research predictions

### Automated Research Reporting

Generation of structured PDF research reports containing:

- Scan reference information
- Model predictions and scores
- Relevant evaluation metrics
- Textual findings
- Selected MRI views
- Grad-CAM explanations
- Reliability information and limitations

## Dataset

The project uses structural MRI data from the Autism Brain Imaging Data Exchange (ABIDE) repository.

- **Initial dataset:** ABIDE I – Caltech
- **Imaging modality:** Structural T1-weighted MRI
- **File format:** NIfTI (.nii.gz)
- **Research categories:** Autism Spectrum Disorder (ASD) and Typically Developing (TD)

Official dataset source:

https://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html

Participant-level MRI data and phenotypic information are maintained locally and excluded from version control.

## Proposed System Workflow

1. Structural MRI input
2. Image quality assessment and preprocessing
3. Deep learning-based MRI classification
4. Model comparison and performance evaluation
5. Explainable AI visualization using 3D Grad-CAM
6. Reliability and uncertainty assessment
7. Interactive result presentation
8. Automated PDF research report generation

## Proposed Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Core programming language |
| PyTorch | Deep learning model development |
| MONAI | Medical imaging workflows |
| NiBabel | Structural MRI processing |
| NumPy | Numerical computation |
| Pandas | Data management |
| SciPy | Scientific computing |
| Scikit-learn | Model evaluation |
| Matplotlib | MRI and result visualization |
| TorchIO | Medical image transformations |
| Streamlit | Graphical user interface |
| ReportLab | PDF research report generation |
| Git and GitHub | Version control |
| Visual Studio Code | Development environment |

## Model Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Sensitivity
- Specificity
- ROC-AUC

## Project Structure

```text
NEUROINSIGHT_ASD/
├── application/
├── dataset/
│   ├── raw_mri/
│   ├── phenotypic/
│   └── preprocessed/
├── documentation/
├── models/
├── notebooks/
├── reports/
├── results/
├── src/
├── tests/
├── .gitignore
└── README.md
```

Dataset files, private documentation, trained model weights and sensitive research outputs are excluded from version control.

## Base Paper

Garcia, M., & Kelly, C. (2024).

*3D CNN for neuropsychiatry: Predicting Autism with interpretable Deep Learning applied to minimally preprocessed structural MRI data.*

PLOS ONE, 19(10), e0276832.

https://doi.org/10.1371/journal.pone.0276832

## Research Ethics and Data Privacy

The project is intended for academic research. Dataset usage must comply with applicable ABIDE data-use requirements. Participant-level data and sensitive research outputs must not be uploaded to the repository.

## Medical Disclaimer

NEUROINSIGHT ASD is strictly an academic research prototype. It is not a clinically validated diagnostic tool or a replacement for professional developmental and behavioural assessment.

## Development Status

The project is currently under development. Dataset preparation, MRI preprocessing, deep learning model development, explainability, reliability assessment and application integration will be implemented progressively.