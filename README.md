# NEUROINSIGHT ASD

## An Explainable Deep Learning-Based Structural Brain MRI Analysis and Research Reporting System for Autism Spectrum Disorder

**Project Type:** MCA Final Year Project  
**Domain:** Deep Learning, Explainable AI and Medical Image Analysis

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

## System Features

### Structural MRI Analysis

Processing and analysis of structural brain MRI scans using appropriate preprocessing and image quality assessment techniques.

### Deep Learning Models

- 3D Convolutional Neural Network (3D-CNN)
- 3D Residual Network (3D-ResNet)
- Comparative model performance evaluation

### Explainable Artificial Intelligence

3D Grad-CAM heatmaps highlighting MRI regions that influence model predictions to support model interpretability.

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

- **Primary dataset:** ABIDE I
- **Initial pilot dataset:** ABIDE I – Caltech
- **Additional dataset:** ABIDE II, subject to research requirements and data availability
- **Imaging modality:** Structural T1-weighted MRI
- **File format:** NIfTI (.nii.gz)
- **Research categories:** Autism Spectrum Disorder (ASD) and Typically Developing (TD)

Official dataset sources:

- [ABIDE I](https://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html)
- [ABIDE II](https://fcon_1000.projects.nitrc.org/indi/abide/abide_II.html)

Participant-level MRI data and phenotypic information are maintained in restricted research storage and excluded from version control.

## System Workflow

1. Structural MRI input
2. Image quality assessment
3. MRI preprocessing and standardization
4. Dataset preparation
5. Deep learning-based MRI classification
6. Model comparison and performance evaluation
7. Explainable AI visualization using 3D Grad-CAM
8. Reliability and uncertainty assessment
9. Interactive result presentation
10. Automated PDF research report generation

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Google Colab | Development and experimentation |
| Google Drive | Persistent research data and project storage |
| PyTorch | Deep learning model development |
| MONAI | Medical imaging workflows |
| NiBabel | Structural MRI processing |
| NumPy | Numerical computation |
| Pandas | Data management |
| SciPy | Scientific computing |
| Scikit-learn | Model evaluation |
| Matplotlib | MRI and result visualization |
| ipywidgets | Interactive notebook visualization |
| TorchIO | Medical image transformations |
| Streamlit | Graphical user interface |
| ReportLab | PDF research report generation |
| Git and GitHub | Source code management and version control |

The technology stack includes planned tools. Project dependencies are maintained separately in `requirements.txt`.

## Model Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Sensitivity
- Specificity
- ROC-AUC

Model evaluation follows appropriate participant-level data splitting practices to reduce data leakage. Multi-site evaluation and model generalization are considered within the research methodology.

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
├── requirements.txt
└── README.md
```

### Directory Description

| Directory | Purpose |
|---|---|
| application/ | Streamlit application and user interface |
| dataset/ | Raw MRI, phenotypic and preprocessed data |
| documentation/ | Project and research documentation |
| models/ | Trained model weights and checkpoints |
| notebooks/ | Research and development notebooks |
| reports/ | Generated PDF research reports |
| results/ | Evaluation results and research outputs |
| src/ | Reusable Python source modules |
| tests/ | Automated testing and validation |

Dataset files, private documentation, trained model weights, credentials and sensitive research outputs are excluded from version control.

## Base Paper

Garcia, M., & Kelly, C. (2024).

*3D CNN for neuropsychiatry: Predicting Autism with interpretable Deep Learning applied to minimally preprocessed structural MRI data.*

PLOS ONE, 19(10), e0276832.

https://doi.org/10.1371/journal.pone.0276832

## Research Ethics and Data Privacy

NEUROINSIGHT ASD is intended for academic, non-commercial research.

Dataset usage must comply with applicable ABIDE data-use requirements, licensing conditions, attribution requirements and institutional data protection policies.

Participant-level MRI data, phenotypic information, credentials and sensitive research outputs must not be uploaded to the source code repository.

Model predictions and explainability results must be interpreted within the limitations of the dataset, preprocessing methodology and model evaluation procedures.

## Medical Disclaimer

NEUROINSIGHT ASD is strictly an academic research prototype. It is not a clinically validated diagnostic tool and is not intended for clinical diagnosis, treatment decisions or as a replacement for professional developmental and behavioural assessment.
