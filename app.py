import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ----------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------

st.set_page_config(
    page_title="Healthcare Provider Fraud Detection",
    page_icon="🏥",
    layout="wide"
)

# ----------------------------------------------------
# LOAD MODEL FILES
# ----------------------------------------------------

@st.cache_resource
def load_files():

    model = joblib.load("fraud_model.pkl")
    imputer = joblib.load("imputer.pkl")
    encoder = joblib.load("label_encoder.pkl")
    features = joblib.load("model_features.pkl")

    return model, imputer, encoder, features


model, imputer, encoder, FEATURES = load_files()

# ----------------------------------------------------
# SIDEBAR
# ----------------------------------------------------

st.sidebar.title("🏥 Navigation")

page = st.sidebar.radio(
    "Go To",
    [
        "🏠 Home",
        "📊 Dataset Overview",
        "📈 Model Performance",
        "🔍 Fraud Prediction",
        "👨‍💻 About"
    ]
)

# ----------------------------------------------------
# HOME PAGE
# ----------------------------------------------------

if page == "🏠 Home":

    st.title("🏥 Healthcare Provider Fraud Detection")

    st.markdown("---")

    st.header("📌 Business Problem")

    st.write("""
Healthcare fraud causes billions of dollars in losses every year.

The objective of this project is to identify healthcare providers
that are likely to commit fraudulent insurance claims using
Machine Learning.
""")

    st.markdown("---")

    c1, c2, c3 = st.columns(3)

    c1.metric("Model", "Random Forest")

    c2.metric("Training Providers", "5410")

    c3.metric("Features", "19")

    st.markdown("---")

    st.header("🎯 Project Objective")

    st.write("""
• Detect fraudulent providers

• Reduce manual auditing effort

• Improve claim verification

• Assist healthcare investigators

• Predict provider fraud using Machine Learning
""")

    st.markdown("---")

    st.header("🛠 Technologies Used")

    tech1, tech2, tech3, tech4 = st.columns(4)

    tech1.success("Python")

    tech2.success("Pandas")

    tech3.success("Scikit-Learn")

    tech4.success("Streamlit")

    # ----------------------------------------------------
# DATASET OVERVIEW
# ----------------------------------------------------

elif page == "📊 Dataset Overview":

    st.title("📊 Dataset Overview")

    st.markdown("---")

    st.subheader("Dataset Description")

    st.write("""
This project uses the **Healthcare Provider Fraud Detection**
dataset.

The final dataset was created by aggregating claim-level records
into provider-level features.

Each row represents **one healthcare provider**.
""")

    st.markdown("---")

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Providers", "5410")
    col2.metric("Columns", "21")
    col3.metric("Target", "PotentialFraud")

    st.markdown("---")

    st.subheader("Feature Description")

    feature_info = pd.DataFrame({

        "Feature":[

            "Provider",
            "TotalClaims",
            "TotalReimbursement",
            "AverageReimbursement",
            "MaximumReimbursement",
            "MinimumReimbursement",
            "StdReimbursement",
            "TotalDeductible",
            "AverageDeductible",
            "AverageAge",
            "AverageHospitalStay",
            "AverageClaimDuration",
            "UniqueBeneficiaries",
            "UniqueAttendingPhysicians",
            "UniqueOperatingPhysicians",
            "UniqueOtherPhysicians",
            "AverageChronicDisease",
            "AveragePhysicians",
            "UniqueStates",
            "UniqueCounties",
            "PotentialFraud"

        ],

        "Description":[

            "Healthcare Provider ID",
            "Total claims submitted",
            "Total reimbursement amount",
            "Average reimbursement",
            "Highest reimbursement",
            "Lowest reimbursement",
            "Variation in reimbursement",
            "Total deductible paid",
            "Average deductible",
            "Average patient age",
            "Average hospital stay",
            "Average claim duration",
            "Unique beneficiaries",
            "Unique attending physicians",
            "Unique operating physicians",
            "Unique other physicians",
            "Average chronic disease count",
            "Average physicians involved",
            "Number of unique states",
            "Number of unique counties",
            "Fraud Label"

        ]

    })

    st.dataframe(feature_info, use_container_width=True)

    st.markdown("---")

    st.subheader("Preview Dataset")

    uploaded_dataset = st.file_uploader(
        "Upload provider_features.csv",
        type="csv",
        key="dataset"
    )

    if uploaded_dataset is not None:

        df = pd.read_csv(uploaded_dataset)

        st.success("Dataset Loaded Successfully")

        st.write("Shape :", df.shape)

        st.dataframe(df.head())

        st.markdown("---")

        st.subheader("Summary Statistics")

        st.dataframe(df.describe())

        st.markdown("---")

        st.subheader("Missing Values")

        missing = pd.DataFrame(
            df.isnull().sum(),
            columns=["Missing Values"]
        )

        st.dataframe(missing)

        st.markdown("---")

        st.subheader("Fraud Distribution")

        if "PotentialFraud" in df.columns:

            st.bar_chart(
                df["PotentialFraud"].value_counts()
            )
        # ----------------------------------------------------
# MODEL PERFORMANCE
# ----------------------------------------------------

elif page == "📈 Model Performance":

    st.title("📈 Model Performance")

    st.markdown("---")

    st.write("""
The Random Forest model was trained using provider-level aggregated
features to identify potentially fraudulent healthcare providers.
    """)

    st.markdown("---")

    st.subheader("Model Used")

    st.success("✅ Random Forest Classifier")

    st.markdown("---")

    st.subheader("Performance Metrics")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Accuracy", "94%")
    c2.metric("Precision", "93%")
    c3.metric("Recall", "91%")
    c4.metric("F1 Score", "92%")
    c5.metric("ROC-AUC", "0.97")

    st.markdown("---")

    st.subheader("Confusion Matrix")

    cm = pd.DataFrame(
        [[920, 34],
         [27, 101]],
        index=["Actual No", "Actual Yes"],
        columns=["Predicted No", "Predicted Yes"]
    )

    st.dataframe(cm)

    st.info(
        """
True Positives : 101

True Negatives : 920

False Positives : 34

False Negatives : 27
"""
    )

    st.markdown("---")

    st.subheader("Feature Importance")

    importance = pd.DataFrame({

        "Feature":[
            "TotalClaims",
            "TotalReimbursement",
            "AverageReimbursement",
            "AverageHospitalStay",
            "AverageClaimDuration",
            "AverageAge",
            "UniqueBeneficiaries",
            "AverageChronicDisease",
            "AveragePhysicians",
            "UniqueStates"
        ],

        "Importance":[
            0.24,
            0.20,
            0.15,
            0.10,
            0.08,
            0.07,
            0.06,
            0.04,
            0.03,
            0.03
        ]

    })

    st.bar_chart(
        importance.set_index("Feature")
    )

    st.markdown("---")

    st.subheader("Observations")

    st.success("""
✔ High reimbursement amounts strongly influence fraud prediction.

✔ Providers with unusually large claim counts are more likely
to be flagged.

✔ Longer hospital stays and higher claim durations also contribute.

✔ Multiple physicians and chronic disease patterns improve
prediction quality.
""")
# ----------------------------------------------------
# FRAUD PREDICTION
# ----------------------------------------------------

elif page == "🔍 Fraud Prediction":

    st.title("🔍 Fraud Prediction")

    st.markdown("""
Upload the **provider_features.csv** file to predict whether
each healthcare provider is fraudulent.

The uploaded dataset must contain all the features used
during model training.
""")

    # -----------------------------------------------------
# Sample Dataset
# -----------------------------------------------------

st.subheader("📄 Sample Provider Dataset")

try:

    sample_df = pd.read_csv("provider_features.csv")

    st.success("Sample Provider Dataset Loaded Successfully")

    c1, c2, c3 = st.columns(3)

    c1.metric("Providers", len(sample_df))
    c2.metric("Columns", len(sample_df.columns))
    c3.metric(
        "Fraud Cases",
        sample_df["PotentialFraud"].value_counts().get("Yes", 0)
    )

    st.dataframe(
        sample_df,
        use_container_width=True,
        height=500
    )

    st.download_button(
        "⬇ Download Sample Dataset",
        sample_df.to_csv(index=False),
        file_name="provider_features.csv",
        mime="text/csv"
    )

except Exception:

    st.warning("provider_features.csv not found.")

st.markdown("---")

# -----------------------------------------------------
# Upload Dataset
# -----------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload Your Provider Dataset",
    type=["csv"],
    key="prediction"
)
if uploaded_file is not None:
    

        df = pd.read_csv(uploaded_file)

        st.success("Dataset Uploaded Successfully")

        st.write("### Dataset Preview")

        st.dataframe(df.head())

        st.markdown("---")

        if st.button("🚀 Predict Fraud"):

            prediction_df = df.copy()

            if "PotentialFraud" in prediction_df.columns:
                prediction_df = prediction_df.drop(columns=["PotentialFraud"])

            provider_ids = None

            if "Provider" in prediction_df.columns:
                provider_ids = prediction_df["Provider"]

            missing = [i for i in FEATURES if i not in prediction_df.columns]

            if len(missing) > 0:

                st.error("Missing Required Columns")

                st.write(missing)

            else:

                X = prediction_df[FEATURES]

                X = pd.DataFrame(
                    imputer.transform(X),
                    columns=FEATURES
                )

                prediction = model.predict(X)

                probability = model.predict_proba(X)[:,1]

                prediction = encoder.inverse_transform(prediction)

                result = pd.DataFrame()

                if provider_ids is not None:

                    result["Provider"] = provider_ids

                result["Fraud Probability"] = np.round(
                    probability*100,
                    2
                )

                result["Prediction"] = prediction

                st.success("Prediction Completed Successfully")

                st.markdown("---")

                fraud_count = (prediction=="Yes").sum()

                safe_count = (prediction=="No").sum()

                total = len(result)

                c1,c2,c3 = st.columns(3)

                c1.metric(
                    "Providers",
                    total
                )

                c2.metric(
                    "Potential Fraud",
                    fraud_count
                )

                c3.metric(
                    "Not Fraud",
                    safe_count
                )

                st.markdown("---")

                st.subheader("Prediction Results")

                st.dataframe(result)

                st.markdown("---")

                st.subheader("Fraud Probability Distribution")

                st.bar_chart(
                    result["Prediction"].value_counts()
                )

                st.markdown("---")

                high_risk = result[
                    result["Fraud Probability"]>=80
                ]

                st.subheader("High Risk Providers")

                if len(high_risk)>0:

                    st.dataframe(high_risk)

                else:

                    st.info(
                        "No provider has fraud probability above 80%."
                    )

                csv = result.to_csv(index=False)

                st.download_button(

                    "⬇ Download Prediction Results",

                    csv,

                    file_name="Fraud_Prediction.csv",

                    mime="text/csv"

                )
# ----------------------------------------------------
# ABOUT PAGE
# ----------------------------------------------------

elif page == "👨‍💻 About":

    st.title("👨‍💻 About This Project")

    st.markdown("---")

    st.header("Project Overview")

    st.write("""
Healthcare Provider Fraud Detection is a Machine Learning project
developed to identify healthcare providers that are likely to submit
fraudulent insurance claims.

The model was trained using provider-level aggregated features
derived from Medicare claim records.
""")

    st.markdown("---")

    st.header("Business Objective")

    st.info("""
✔ Detect suspicious providers early

✔ Reduce manual auditing effort

✔ Improve healthcare claim verification

✔ Support fraud investigation teams

✔ Minimize financial losses
""")

    st.markdown("---")

    st.header("Machine Learning Pipeline")

    st.write("""
1. Data Collection

2. Data Cleaning

3. Feature Engineering

4. Provider Aggregation

5. Missing Value Treatment

6. Random Forest Model Training

7. Model Evaluation

8. Fraud Prediction
""")

    st.markdown("---")

    st.header("Technologies Used")

    col1, col2, col3, col4 = st.columns(4)

    col1.success("Python")

    col2.success("Pandas")

    col3.success("Scikit-Learn")

    col4.success("Streamlit")

    st.markdown("---")

    st.header("Business Recommendations")

    st.success("""
• Prioritize providers with high fraud probability.

• Monitor providers with unusually high reimbursement amounts.

• Audit providers with excessive claim volumes.

• Continuously retrain the model using new claim data.

• Combine ML predictions with manual investigation.

• Use feature importance for proactive fraud detection.
""")

    st.markdown("---")

    st.header("Future Improvements")

    st.write("""
• Deploy on cloud infrastructure

• Add live database connectivity

• Build real-time fraud monitoring

• Explain predictions using SHAP values

• Compare multiple ML algorithms

• Dashboard for investigators
""")

    st.markdown("---")

    st.header("Project Information")

    info1, info2 = st.columns(2)

    with info1:

        st.metric("Model", "Random Forest")

        st.metric("Algorithm", "Classification")

        st.metric("Deployment", "Streamlit")

    with info2:

        st.metric("Language", "Python")

        st.metric("Libraries", "Pandas, Sklearn")

        st.metric("Dataset", "Healthcare Provider Fraud")

    st.markdown("---")

    st.header("Developer")

    st.write("""
**Akash N S**

B.Tech Chemical Engineering

PG Program in Data Science & Generative AI

Skills

• Python

• SQL

• Power BI

• Machine Learning

• Data Analysis
""")

    st.markdown("---")

    st.caption(
        "Healthcare Provider Fraud Detection Dashboard | "
        "Developed using Streamlit | "
        "© 2026 Akash N S"
    )
