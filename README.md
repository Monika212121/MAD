# M.A.D. — Machine Anomaly Detective

### Industrial Failure Intelligence Platform

**Turning machine operating data into actionable failure-risk intelligence.**

M.A.D. (Machine Anomaly Detective) is an experimental predictive-maintenance platform that analyzes machine operating parameters, estimates the probability of machine failure, and investigates potential failure conditions using machine-learning models and engineering-informed rules.

The goal is not simply to predict whether a machine might fail, but to make the prediction more useful by presenting supporting evidence and suggested inspection actions.

<p align="center">
  <img src="assets/mad-banner.png" alt="M.A.D. — Machine Anomaly Detective" width="800">
</p>

<p align="center">
  <a href="assets/mad-demo.mp4">▶ Watch Project Demo</a>
</p>

---

## Table of Contents

- [Project Overview](#project-overview)
- [Demo](#demo)
- [Problem Statement](#problem-statement)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Machine Learning Methodology](#machine-learning-methodology)
- [Failure Investigation](#failure-investigation)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [Model Evaluation](#model-evaluation)
- [Technology Stack](#technology-stack)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)

---

## Project Overview

Industrial equipment operates under changing conditions involving temperature, rotational speed, torque, and tool wear. Unusual combinations of these parameters may indicate an increased risk of machine failure.

M.A.D. uses machine-learning techniques and engineering-informed operating-condition checks to analyze these parameters.

Given a machine's operating readings, the platform:

1. Processes the submitted sensor measurements.
2. Engineers additional features representing machine operating conditions.
3. Estimates machine failure probability using a trained classification model.
4. Checks documented failure-related operating conditions.
5. Generates a risk assessment with supporting evidence and recommended inspection actions.
6. Presents the investigation through an interactive Flask web interface.

**Project objective:** Build an end-to-end machine failure intelligence workflow that connects data ingestion, feature engineering, model training, evaluation, inference, and an interactive investigation interface.

## Demo

See M.A.D. in action:

**[▶ Watch the M.A.D. Demo Video](assets/mad-demo.mp4)**

**demo_link: https://www.youtube.com/watch?v=eTBKuOT2HN4**

The demonstration covers the web interface, sensor input workflow, and machine failure investigation output.

## Problem Statement

Traditional preventive maintenance often relies on fixed maintenance schedules, while reactive maintenance responds only after equipment failure.

Predictive maintenance aims to use operating data to identify potential failure conditions earlier.

However, a probability score alone is not always sufficient for an engineering investigation. A useful system should also help answer:

- How much failure risk does the model estimate?
- Which documented operating conditions are unusual?
- What potential failure modes should be investigated?
- What inspection actions could be considered?

M.A.D. explores this combination of machine-learning predictions and engineering-informed investigation.

## Key Features

### 1. End-to-end ML pipeline

A modular training workflow covering:

- Data ingestion and dataset auditing.
- Training, validation, and test data preparation.
- Feature engineering and preprocessing.
- Model training and comparison.
- Validation-based decision-threshold selection.
- Model artifact generation and evaluation reports.

### 2. Custom Logistic Regression implementation

Implemented Logistic Regression using NumPy to understand and implement the underlying optimization process.

The implementation includes:

- Sigmoid activation.
- Binary cross-entropy loss.
- Class-weighted loss.
- Batch gradient descent.
- Gradient calculations.
- L2 regularization.
- Failure probability estimation.

The custom implementation is benchmarked against Scikit-learn's Logistic Regression implementation.

### 3. Model benchmarking

Multiple approaches are evaluated:

- NumPy Logistic Regression.
- Scikit-learn Logistic Regression.
- Random Forest Classifier.
- Engineering-rule-based baseline.

Models are evaluated using validation and test data, with particular attention to failure-class performance.

### 4. Engineering-informed failure investigation

The system checks operating conditions associated with documented failure modes and presents matching evidence.

### 5. Interactive web interface

A Flask-based interface allows users to enter machine operating parameters and view an investigation report without manually running Python scripts.

### 6. Risk assessment

The investigation report presents:

- Estimated failure probability.
- Risk classification.
- Decision summary.
- Potential failure-related evidence.
- Top contributing risk indicators, where available.
- Suggested next steps.

---

## System Architecture

M.A.D. follows a modular pipeline architecture.

```mermaid
flowchart TD
    A["AI4I 2020 Dataset"] --> B["Data Ingestion"]
    B --> C["Data Auditing and Splitting"]
    C --> D["Feature Engineering"]
    D --> E["Preprocessing and Scaling"]
    E --> F["Model Training"]
    F --> G["Model Evaluation"]
    G --> H["Model Selection"]
    H --> I["Model Artifact: model.pkl"]

    J["Flask Web Interface"] --> K["Sensor Input Validation"]
    K --> L["Prediction Pipeline"]
    I --> L
    L --> M["Feature Engineering and Preprocessing"]
    M --> N["Failure Probability"]
    N --> O["Engineering Rule Checks"]
    O --> P["Investigation Report"]
    P --> Q["Risk Assessment and Recommended Actions"]
```

### Training workflow

The training pipeline is orchestrated through:

`src/pipelines/training_pipeline.py`

It coordinates three main components:

1. `DataIngestion` — loads and prepares the dataset.
2. `DataTransformation` — performs feature engineering and preprocessing.
3. `ModelTrainer` — trains, evaluates, compares, and saves the selected model.

### Inference workflow

The prediction pipeline is implemented in:

`src/pipelines/prediction_pipeline.py`

It loads the saved model bundle, transforms incoming machine readings, generates a failure probability, and passes the result to the investigation component.

The Flask application provides the user-facing interface.

---

## Machine Learning Methodology

### Feature engineering

The system uses the original operating measurements and derives additional features to represent machine operating conditions.

| Feature | Description |
|---|---|
| `temp_diff_k` | Process temperature minus air temperature |
| `power_w` | Estimated rotational mechanical power |
| `wear_torque` | Tool wear multiplied by torque |

The engineered features are:

**Temperature difference**

\[
\Delta T = T_{\text{process}} - T_{\text{air}}
\]

**Estimated mechanical power**

\[
P = \tau \times \omega
\]

where:

\[
\omega = \frac{2\pi \times RPM}{60}
\]

**Wear-torque interaction**

\[
W_T = \text{Tool Wear} \times \text{Torque}
\]

These features provide additional representations of operating conditions for the classification models.

### Preprocessing

The preprocessing workflow includes:

- Numerical feature standardization.
- Categorical encoding for machine product type.
- Polynomial and pairwise interaction features for Logistic Regression.
- Separate preprocessing fitted using training data only.

The fitted preprocessing objects are reused during inference to maintain consistency between training and prediction.

### Models

| Model | Purpose |
|---|---|
| NumPy Logistic Regression | Custom implementation of binary classification |
| Scikit-learn Logistic Regression | Benchmark for the custom implementation |
| Random Forest | Nonlinear tree-based classification |
| Rule-based baseline | Comparison against documented operating-condition checks |

### Decision threshold

The classification threshold is selected using validation data rather than assuming that 0.50 is always optimal.

This is particularly relevant because machine failure is an imbalanced classification problem.

The selected threshold is stored with the trained model artifact and reused during inference.

---

## Failure Investigation

M.A.D. combines the model's estimated failure probability with engineering-informed operating-condition checks.

The current rule-based investigation covers four documented failure-related conditions:

| Failure mode | Investigation condition |
|---|---|
| HDF | Heat dissipation condition |
| PWF | Power-related condition |
| OSF | Overstrain condition |
| TWF | Tool wear condition |

### Investigation logic

The investigation component checks:

- Temperature difference and rotational speed.
- Estimated mechanical power.
- Tool wear and torque interaction.
- Tool wear threshold.

When a condition matches, the system presents the corresponding evidence and suggested inspection action.

**Important distinction:** These rules identify conditions associated with documented failure modes. They do not establish the physical cause of a failure.

Tool wear is treated as a warning condition in the current binary rule-based alert logic rather than automatically counting it as a machine failure.

### Investigation output

The system generates a structured report containing:

- Risk level: LOW, MEDIUM, or HIGH.
- Estimated failure probability.
- Decision summary.
- Matched failure-related conditions.
- Contributing risk indicators.
- Suggested next steps.

---

## Dataset

M.A.D. uses the **AI4I 2020 Predictive Maintenance Dataset**.

**Source:** [UCI Machine Learning Repository — AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

The dataset contains 10,000 synthetic machine-operating records.

### Input variables

| Feature | Description |
|---|---|
| UDI | Unique record identifier |
| Product ID | Product identifier |
| Type | Product quality type: L, M, or H |
| Air temperature [K] | Ambient air temperature |
| Process temperature [K] | Machine process temperature |
| Rotational speed [rpm] | Machine rotational speed |
| Torque [Nm] | Operating torque |
| Tool wear [min] | Tool usage duration |

### Prediction target

The primary binary classification target is:

`Machine failure`

The dataset also includes five failure-mode indicators:

- TWF — Tool Wear Failure
- HDF — Heat Dissipation Failure
- PWF — Power Failure
- OSF — Overstrain Failure
- RNF — Random Failures

These failure-mode indicators are kept separate from the binary model's input features to avoid target leakage.

**Data integrity note:** UDI and Product ID are identifiers, not model input features. The dataset's failure-mode labels are not used as predictors for the binary machine-failure task.

---

## Project Structure

```text
mad/
│
├── assets/
│   └── mad-demo.mp4
│
├── datasets/
│   └── predictive_maintenance.csv
│
├── notebooks/
│   └── MAD_01.ipynb
│
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   ├── logistic_regression_numpy.py
│   │   ├── model_trainer.py
│   │   └── risk_analysis.py
│   │
│   ├── pipelines/
│   │   ├── training_pipeline.py
│   │   └── prediction_pipeline.py
│   │
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
│
├── artifacts/
│   ├── model.pkl
│   ├── metrics.json
│   └── errors.csv
│
├── templates/
│   ├── index.html
│   └── form.html
│
├── application.py
├── requirements.txt
└── README.md
```

*The tree represents the intended main project layout; generated artifacts appear after training.*

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/mad.git

cd mad
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

Place the CSV file at:

```text
datasets/predictive_maintenance.csv
```

Ensure the filename and path match the configuration in `data_ingestion.py`.

---

## Running the Application

### Step 1: Train the models

From the project root:

```bash
python -m src.pipelines.training_pipeline
```

The training pipeline prepares the dataset, performs feature transformation, trains and evaluates the models, selects a model using validation performance, and saves the model artifact.

Generated files include:

```text
artifacts/
├── model.pkl
├── metrics.json
└── errors.csv
```

### Step 2: Start the Flask application

```bash
python application.py
```

### Step 3: Open the application

Visit:

```text
http://127.0.0.1:5000
```

Enter the machine operating parameters and submit them to generate an investigation report.

---

## Model Evaluation

The project evaluates classification performance using metrics suited to imbalanced data.

| Metric | Purpose |
|---|---|
| Precision | How many predicted failures were actual failures? |
| Recall | How many actual failures were identified? |
| F1-score | Balance between precision and recall |
| Average Precision | Summarizes precision-recall performance across thresholds |
| Confusion Matrix | Shows true positives, false positives, true negatives, and false negatives |

### Error analysis

The training workflow also generates an error-analysis CSV containing misclassified test records and their associated operating parameters and failure-mode labels.

This helps investigate:

- False negatives — failures missed by the model.
- False positives — healthy records incorrectly flagged.
- Failure-mode patterns among misclassified records.

The test set is reserved for final evaluation; the classification threshold is selected using validation data.

**Results:** See `artifacts/metrics.json` after running the training pipeline for the actual evaluation results.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Custom ML Implementation | NumPy |
| Model Persistence | Joblib |
| Web Framework | Flask |
| Frontend | HTML, CSS |
| Dataset | UCI AI4I 2020 Predictive Maintenance |

---

## Limitations

M.A.D. is an experimental predictive-maintenance project and has the following limitations:

1. **Synthetic dataset:** The AI4I dataset is synthetic and does not represent validated production-factory performance.
2. **No real-time sensor integration:** Machine readings are currently supplied through a web interface.
3. **No causal diagnosis:** Model contributions and engineering rules indicate patterns or conditions for investigation, not proven physical causes.
4. **No remaining-useful-life prediction:** The current system performs binary failure-risk classification, not time-to-failure forecasting.
5. **No industrial validation:** The system has not been validated on live industrial equipment or deployed in a production maintenance environment.

The output should be treated as an experimental decision-support assessment, not as a substitute for qualified engineering inspection or safety procedures.

---

## Future Improvements

Potential future development directions include:

- Multi-label failure-mode classification.
- More comprehensive model explainability.
- Calibration of predicted failure probabilities.
- Real-time sensor-data ingestion.
- Time-series analysis and anomaly detection.
- Remaining Useful Life (RUL) estimation.
- Integration with industrial monitoring systems.
- Deployment and monitoring with real-world validation.

---

## Author

**Developed as an end-to-end machine-learning and software engineering project.**

M.A.D. explores the intersection of predictive maintenance, machine learning, engineering-informed reasoning, and interactive software systems.

**Repository:** `https://github.com/Monika212121/MAD/tree/main`

**Demo:** [Watch M.A.D.](assets/mad-demo.mp4)

---

*Machine Anomaly Detective — Don't just detect the risk. Investigate it.*

## Demo

[![M.A.D. Project Demo](https://img.youtube.com/vi/YOUR_VIDEO_ID/maxresdefault.jpg)](https://www.youtube.com/watch?v=eTBKuOT2HN4)

**[▶ Watch M.A.D. — Machine Anomaly Detective](https://www.youtube.com/watch?v=eTBKuOT2HN4)**