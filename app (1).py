import streamlit as st
import pandas as pd
import pickle
import json

@st.cache_resource
def load_artifacts():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("feature_columns.json", "r") as f:
        feature_columns = json.load(f)
    return model, feature_columns

def preprocess_data(df: pd.DataFrame, feature_columns):
    # Drop the same columns as in your notebook
    drop_cols = ['EmployeeCount', 'EmployeeNumber', 'Unnamed: 35', 'StandardHours']
    drop_cols = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=drop_cols)

    # Encode target if present (for safety, but not needed for prediction)
    if 'Attrition' in df.columns:
        df['Attrition'] = df['Attrition'].map({'No': 0, 'Yes': 1})

    # Categorical columns used in your notebook
    categorical_cols = [
        'BusinessTravel',
        'Department',
        'EducationField',
        'JobRole',
        'MaritalStatus'
    ]
    categorical_cols = [c for c in categorical_cols if c in df.columns]

    # One-hot encode like in your notebook
    df_encoded = pd.get_dummies(
        df,
        columns=categorical_cols,
        drop_first=True,
        prefix=categorical_cols,
        dtype=int
    )

    # Some columns like 'Over18' may be non-numeric and not used in X – drop if needed
    if 'Over18' in df_encoded.columns and 'Over18' not in feature_columns:
        df_encoded = df_encoded.drop(columns=['Over18'])

    # Make sure all training feature columns exist
    for col in feature_columns:
        if col not in df_encoded.columns:
            df_encoded[col] = 0  # add missing dummy columns as 0

    # Keep only the columns used in training, in the same order
    df_encoded = df_encoded[feature_columns]

    return df_encoded

# ----------------- STREAMLIT UI -----------------
st.title("Employee Attrition Prediction App")

mode = st.sidebar.radio(
    "Select mode",
    ["Predict Attrition", "Download project files"]
)

model, feature_columns = load_artifacts()

if mode == "Predict Attrition":
    st.subheader("Upload employee data CSV")

    uploaded_file = st.file_uploader(
        "Upload a CSV with the same structure as attrition.csv",
        type=["csv"]
    )

    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        st.write("Preview of uploaded data:")
        st.dataframe(data.head())

        # Preprocess
        X_new = preprocess_data(data.copy(), feature_columns)

        # Predict
        preds = model.predict(X_new)
        pred_labels = ['Yes' if p == 1 else 'No' for p in preds]

        result_df = data.copy()
        result_df['Attrition_Prediction'] = pred_labels

        st.subheader("Predictions")
        st.dataframe(result_df)

        # Optional: allow downloading predictions
        csv_out = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download predictions as CSV",
            data=csv_out,
            file_name="attrition_predictions.csv",
            mime="text/csv"
        )

elif mode == "Download project files":
    st.subheader("Download model and project files")

    # model.pkl
    with open("model.pkl", "rb") as f:
        model_bytes = f.read()
    st.download_button(
        label="Download model.pkl",
        data=model_bytes,
        file_name="model.pkl",
        mime="application/octet-stream"
    )

    # app.py (this file)
    with open("app.py", "rb") as f:
        app_bytes = f.read()
    st.download_button(
        label="Download app.py",
        data=app_bytes,
        file_name="app.py",
        mime="text/plain"
    )

    # feature_columns.json
    with open("feature_columns.json", "rb") as f:
        feat_bytes = f.read()
    st.download_button(
        label="Download feature_columns.json",
        data=feat_bytes,
        file_name="feature_columns.json",
        mime="application/json"
    )

    # requirements.txt
    with open("requirements.txt", "rb") as f:
        req_bytes = f.read()
    st.download_button(
        label="Download requirements.txt",
        data=req_bytes,
        file_name="requirements.txt",
        mime="text/plain"
    ) 
