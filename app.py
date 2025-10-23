import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from utils import clean_data

st.set_page_config(page_title="Predictive Maintenance", layout="wide")
st.title("🛠️ Predictive Maintenance for Manufacturing")

st.sidebar.header("⚙️ Mode Selection")
mode = st.sidebar.radio("Choose a mode:", ["Train Model", "Predict New Data"])

# ---------- MODE 1: TRAIN MODEL ----------
if mode == "Train Model":
    st.header("📘 Train Predictive Maintenance Model")

    uploaded_file = st.file_uploader("Upload machine sensor data (with failure column)", type=["csv"])
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        st.write("### Dataset Preview", data.head())

        target_col = st.selectbox("Select target column (failure indicator):", data.columns)

        if st.button("Train Model"):
            X = data.drop(columns=[target_col])
            y = data[target_col]

            X, y = clean_data(X, y)

            # Encode categorical variables
            X = pd.get_dummies(X, drop_first=True)

            # Standardize features
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            # Split dataset
            X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

            # Model choice
            model_choice = st.selectbox("Select Model", ["Random Forest", "XGBoost"])
            if model_choice == "Random Forest":
                model = RandomForestClassifier(random_state=42)
            else:
                model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            acc = accuracy_score(y_test, y_pred)
            st.success(f"✅ Model Trained! Accuracy: {acc:.2f}")

            st.write("### Confusion Matrix")
            st.write(confusion_matrix(y_test, y_pred))

            st.write("### Classification Report")
            st.text(classification_report(y_test, y_pred))

            # Save model and metadata
            joblib.dump(model, "saved_model.pkl")
            joblib.dump(list(X.columns), "model_columns.pkl")
            joblib.dump(scaler, "scaler.pkl")

            st.info("💾 Model saved as `saved_model.pkl`")

# ---------- MODE 2: PREDICT NEW DATA ----------
else:
    st.header("🔮 Predict Machine Failures (New Data)")

    uploaded_new = st.file_uploader("Upload new sensor data (without failure column)", type=["csv"])
    if uploaded_new is not None:
        new_data = pd.read_csv(uploaded_new)
        st.write("### New Data Preview", new_data.head())

        try:
            model = joblib.load("saved_model.pkl")
            model_columns = joblib.load("model_columns.pkl")
            scaler = joblib.load("scaler.pkl")
        except:
            st.error("⚠️ No trained model found! Please train one first.")
            st.stop()

        # Preprocess new data
        new_data_enc = pd.get_dummies(new_data, drop_first=True)
        for col in model_columns:
            if col not in new_data_enc.columns:
                new_data_enc[col] = 0
        new_data_enc = new_data_enc[model_columns]

        X_scaled = scaler.transform(new_data_enc)

        preds = model.predict(X_scaled)
        probs = model.predict_proba(X_scaled)[:, 1]

        new_data["Failure_Prediction"] = np.where(preds == 1, "Likely to Fail", "Safe")
        new_data["Failure_Probability"] = probs

        st.success("✅ Prediction Completed!")
        st.write(new_data.head())

        csv = new_data.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Predictions as CSV",
            data=csv,
            file_name="failure_predictions.csv",
            mime="text/csv",
        )