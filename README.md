# Breast Cancer Classification using Machine Learning

## a. Problem Statement

The objective of this project is to build and evaluate multiple machine learning models to classify whether a tumor is **Malignant (Cancerous)** or **Benign (Non-Cancerous)** using the Breast Cancer Wisconsin dataset. The goal is to compare model performance using different evaluation metrics and identify the best performing model.

---

## b. Dataset Description

The dataset used in this project is the **Breast Cancer Wisconsin (Diagnostic) Dataset** obtained from **UCI / Kaggle**.

- Total Samples: 569
- Features: 30 numerical features computed from digitized images of breast mass
- Target Variable:
  - 0 → Benign (B)
  - 1 → Malignant (M)
- No missing values present
- Dataset is slightly imbalanced but manageable

---

## c. Models Used

Six machine learning models were trained and evaluated using the following metrics:
**Accuracy, AUC, Precision, Recall, F1 Score, MCC**

### Model Comparison Table

| ML Model Name            | Accuracy   | AUC    | Precision | Recall | F1         | MCC        |
| ------------------------ | ---------- | ------ | --------- | ------ | ---------- | ---------- |
| Logistic Regression      | 0.9650     | 0.9962 | 0.9800    | 0.9245 | 0.9515     | 0.9251     |
| Decision Tree            | 0.9580     | 0.9473 | 0.9796    | 0.9057 | 0.9412     | 0.9103     |
| KNN                      | 0.9580     | 0.9860 | 0.9796    | 0.9057 | 0.9412     | 0.9103     |
| Naive Bayes              | 0.9441     | 0.9952 | 1.0000    | 0.8491 | 0.9184     | 0.8830     |
| Random Forest (Ensemble) | 0.9650     | 0.9945 | 1.0000    | 0.9057 | 0.9505     | 0.9263     |
| XGBoost (Ensemble)       | **0.9790** | 0.9937 | 1.0000    | 0.9434 | **0.9709** | **0.9555** |

---

## Observations about Model Performance

| ML Model Name            | Observation about model performance                                                                                         |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| Logistic Regression      | Performs very well with high AUC and balanced Precision-Recall. Good baseline model with stable performance.                |
| Decision Tree            | Slightly lower AUC compared to others. Can overfit but still provides good interpretability and decent accuracy.            |
| KNN                      | Performs similar to Decision Tree with strong AUC. Sensitive to feature scaling and computationally heavier for large data. |
| Naive Bayes              | Achieved perfect Precision but lower Recall, meaning fewer false positives but missed some malignant cases.                 |
| Random Forest (Ensemble) | Strong and stable performance with high Accuracy and MCC. Handles overfitting better than Decision Tree.                    |
| XGBoost (Ensemble)       | **Best performing model overall** with highest Accuracy, F1, and MCC. Provides strong generalization and robustness.        |

---

## Conclusion

Among all the models tested, **XGBoost** performed the best in terms of Accuracy, F1 Score, and MCC, making it the most suitable model for Breast Cancer classification in this project. Ensemble methods generally outperformed individual models.

---
