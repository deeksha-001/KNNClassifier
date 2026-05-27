import streamlit as st
import pandas as pd
import joblib

model = joblib.load("models/knn_model.pkl")
scaler = joblib.load("models/scaler.pkl")
target_encoder = joblib.load("models/target_encoder.pkl")
training_columns = joblib.load("models/training_columns.pkl")

st.set_page_config(
    page_title="Employee Job Role Prediction",
    page_icon="💼",
    layout="wide"
)

st.title("💼 Employee Job Role Prediction System")

st.markdown("Predict employee job roles using Machine Learning")

st.divider()

col1, col2 = st.columns(2)

with col1:

    st.subheader("👤 Employee Details")

    Age = st.slider("Age", 18, 60, 30)

    Gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    MaritalStatus = st.selectbox(
        "Marital Status",
        ["Single", "Married", "Divorced"]
    )

    Education = st.selectbox(
        "Education Level",
        [1, 2, 3, 4, 5]
    )

    EducationField = st.selectbox(
        "Education Field",
        [
            "Life Sciences",
            "Medical",
            "Marketing",
            "Technical Degree",
            "Human Resources",
            "Other"
        ]
    )

    Department = st.selectbox(
        "Department",
        [
            "Sales",
            "Research & Development",
            "Human Resources"
        ]
    )

    BusinessTravel = st.selectbox(
        "Business Travel",
        [
            "Travel_Rarely",
            "Travel_Frequently",
            "Non-Travel"
        ]
    )

    DistanceFromHome = st.slider(
        "Distance From Home",
        1,
        50,
        5
    )

    OverTime = st.selectbox(
        "Over Time",
        ["Yes", "No"]
    )

with col2:

    st.subheader("📊 Work Information")

    JobLevel = st.selectbox(
        "Job Level",
        [1, 2, 3, 4, 5]
    )

    DailyRate = st.number_input(
        "Daily Rate",
        100,
        2000,
        500
    )

    MonthlyIncome = st.number_input(
        "Monthly Income",
        1000,
        50000,
        5000
    )

    TotalWorkingYears = st.slider(
        "Total Working Years",
        0,
        40,
        5
    )

    YearsAtCompany = st.slider(
        "Years At Company",
        0,
        40,
        5
    )

    YearsInCurrentRole = st.slider(
        "Years In Current Role",
        0,
        20,
        2
    )

    JobSatisfaction = st.selectbox(
        "Job Satisfaction",
        [1, 2, 3, 4]
    )

    EnvironmentSatisfaction = st.selectbox(
        "Environment Satisfaction",
        [1, 2, 3, 4]
    )

    WorkLifeBalance = st.selectbox(
        "Work Life Balance",
        [1, 2, 3, 4]
    )

st.divider()

input_data = {
    "Age": Age,
    "Attrition": 0,

    "BusinessTravel": {
        "Non-Travel": 0,
        "Travel_Frequently": 1,
        "Travel_Rarely": 2
    }[BusinessTravel],

    "DailyRate": DailyRate,

    "Department": {
        "Human Resources": 0,
        "Research & Development": 1,
        "Sales": 2
    }[Department],

    "DistanceFromHome": DistanceFromHome,

    "Education": Education,

    "EducationField": {
        "Human Resources": 0,
        "Life Sciences": 1,
        "Marketing": 2,
        "Medical": 3,
        "Other": 4,
        "Technical Degree": 5
    }[EducationField],

    "EnvironmentSatisfaction": EnvironmentSatisfaction,

    "Gender": 1 if Gender == "Male" else 0,

    "HourlyRate": 50,

    "JobInvolvement": 3,

    "JobSatisfaction": JobSatisfaction,

    "JobLevel": JobLevel,

    "MaritalStatus": {
        "Divorced": 0,
        "Married": 1,
        "Single": 2
    }[MaritalStatus],

    "MonthlyIncome": MonthlyIncome,

    "MonthlyRate": 10000,

    "NumCompaniesWorked": 1,

    "OverTime": 1 if OverTime == "Yes" else 0,

    "PercentSalaryHike": 15,

    "PerformanceRating": 3,

    "RelationshipSatisfaction": 3,

    "StockOptionLevel": 1,

    "TotalWorkingYears": TotalWorkingYears,

    "TrainingTimesLastYear": 2,

    "WorkLifeBalance": WorkLifeBalance,

    "YearsAtCompany": YearsAtCompany,

    "YearsInCurrentRole": YearsInCurrentRole,

    "YearsSinceLastPromotion": 1,

    "YearsWithCurrManager": 2
}

input_df = pd.DataFrame([input_data])

input_df = input_df[training_columns]

input_scaled = scaler.transform(input_df)

if st.button("🔍 Predict Job Role"):

    prediction = model.predict(input_scaled)

    predicted_role = target_encoder.inverse_transform(prediction)

    st.success(f"Predicted Job Role: {predicted_role[0]}")