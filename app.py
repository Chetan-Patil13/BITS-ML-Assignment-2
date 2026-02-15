# 1️⃣ Imports
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix, classification_report
)

# 2️⃣ Page setup
st.set_page_config(page_title="ML Multi-Model Evaluation", layout="centered")
st.title("Machine Learning Model Evaluation App")
st.write("Upload test data, select a model, and view evaluation metrics!")

# 3️⃣ Load all models
model_dict = {
    "Logistic Regression": {"model": joblib.load("model/logistic_regression.pkl"), "scaler": joblib.load("model/scaler.pkl"), "scale": True},
    "Decision Tree": {"model": joblib.load("model/decision_tree.pkl"), "scale": False},
    "KNN": {"model": joblib.load("model/knn.pkl"), "scaler": joblib.load("model/scaler.pkl"), "scale": True},
    "Naive Bayes": {"model": joblib.load("model/naive_bayes.pkl"), "scale": False},
    "Random Forest": {"model": joblib.load("model/random_forest.pkl"), "scale": False},
    "XGBoost": {"model": joblib.load("model/xgboost.pkl"), "scaler": joblib.load("model/scaler.pkl"), "scale": True}
}

# 4️⃣ File uploader
uploaded_file = st.file_uploader("Upload your test CSV file", type=["csv"])

if uploaded_file is not None:
    test_df = pd.read_csv(uploaded_file)
    st.write("✅ Test data uploaded successfully!")
    st.dataframe(test_df.head())

    # 5️⃣ Model selection with placeholder
    model_options = ["Select a model"] + list(model_dict.keys())
    model_name = st.selectbox("Select Model", model_options)

    # Only run prediction if a real model is selected
    if model_name != "Select a model":
        model_info = model_dict[model_name]
        model = model_info["model"]

        # 6️⃣ Check for target column
        if "target" not in test_df.columns:
            st.error("Uploaded CSV must contain a 'target' column for evaluation!")
        else:
            X_test = test_df.drop("target", axis=1)
            y_test = test_df["target"]

            # Scale features if required
            if model_info.get("scale", False):
                scaler = model_info["scaler"]
                X_test_input = scaler.transform(X_test)
            else:
                X_test_input = X_test.values

            # 7️⃣ Make predictions
            y_pred = model.predict(X_test_input)
            if hasattr(model, "predict_proba"):
                y_pred_proba = model.predict_proba(X_test_input)[:, 1]
            else:
                y_pred_proba = y_pred

            # 8️⃣ Compute metrics
            accuracy = accuracy_score(y_test, y_pred)
            try:
                auc = roc_auc_score(y_test, y_pred_proba)
            except:
                auc = "N/A"
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            mcc = matthews_corrcoef(y_test, y_pred)

            metrics = {
                "Accuracy": accuracy,
                "AUC": auc,
                "Precision": precision,
                "Recall": recall,
                "F1 Score": f1,
                "MCC": mcc
            }

            # 9️⃣ Display metrics
            st.subheader("Evaluation Metrics")
            for key, value in metrics.items():
                st.metric(label=key, value=f"{value:.4f}" if isinstance(value, float) else value)

            # 10️⃣ Confusion matrix
            st.subheader("Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_xlabel("Predicted Label")
            ax.set_ylabel("True Label")
            st.pyplot(fig)

            # Optional: Classification report
            st.subheader("Classification Report")
            report = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df)
