# **TrustMail Email Phishing**

TrustMail is an explainable hybrid machine-learning framework for detecting email phishing. It combines email content and structural features to classify suspicious emails and provide interpretable explanations for its predictions.

### **Project Overview**

- **Core Architecture:** Combines TF-IDF features, structural email features, Linear SVM, and Random Forest for phishing detection.
- **Explainability:** Uses SHAP and a rule-based knowledge base to translate model predictions into understandable phishing indicators and remediation suggestions.
- **Model Evaluation:** Evaluated across AVN and Enron datasets to study cross-dataset generalisation and predictive performance.
- **Key Findings:** Identified vocabulary differences and domain shifts as major challenges in detecting phishing emails across different datasets.

## **Repository Contents**

- `Notebooks/` – Model training, data preparation, and evaluation notebooks.
- `datasets/` – Source datasets.
- `preprocessed_dataset/` – Cleaned datasets and engineered features.
- `nlp_features/` – Feature extraction and vectorisation artifacts.
- `results/` – Evaluation results, plots, and statistical analysis.

## **Running the Notebooks**

The notebooks are designed for Google Colab. Open the required notebook and run the setup and installation cells before execution.

## **Files Excluded from Version Control**

The `.gitignore` excludes large datasets, trained model files, deep-learning checkpoints, Python cache files, virtual environments, Jupyter checkpoints, environment variables, and local IDE settings to keep the repository lightweight.
