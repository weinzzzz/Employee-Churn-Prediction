import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Load trained model
folder = Path(__file__).resolve().parent
bundle = joblib.load(
    folder / "Best_Employee_Churn_Model.pkl"
)

model = bundle["model"]
encoders = bundle["encoders"]
features = bundle["features"]

# Page configuration
st.set_page_config(
    page_title="Employee Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Employee Churn Prediction System")
st.markdown(
    "Predict employee attrition using a trained "
    "Multilayer Perceptron (MLP) model."
)

col1, col2, col3 = st.columns(3)

col1.metric("Best Model", bundle["model_name"])
col2.metric("Test Accuracy",
            f"{bundle['accuracy'] * 100:.2f}%")
col3.metric("Algorithm", "MLP")

st.divider()
st.subheader("Employee Information")

name = st.text_input("Employee Name (Optional)")

left, right = st.columns(2)

with left:
    satisfaction = st.slider(
        "Satisfaction Level", 0.0, 1.0, 0.5, 0.01
    )

    evaluation = st.slider(
        "Last Evaluation", 0.0, 1.0, 0.7, 0.01
    )

    projects = st.slider(
        "Number of Projects", 2, 7, 4
    )

    hours = st.slider(
        "Average Monthly Working Hours", 96, 310, 200
    )

    years = st.slider(
        "Years in Company", 2, 10, 3
    )

with right:
    accident = st.selectbox(
        "Work Accident", ["No", "Yes"]
    )

    promotion = st.selectbox(
        "Promotion in Last 5 Years", ["No", "Yes"]
    )

    department = st.selectbox(
        "Department",
        encoders["Departments"].classes_.tolist()
    )

    salary = st.selectbox(
        "Salary Level", ["low", "medium", "high"]
    )

st.divider()

if st.button("Predict Employee Churn", type="primary"):

    employee = pd.DataFrame([{
        "satisfaction_level": satisfaction,
        "last_evaluation": evaluation,
        "number_project": projects,
        "average_montly_hours": hours,
        "time_spend_company": years,
        "Work_accident": int(accident == "Yes"),
        "promotion_last_5years": int(promotion == "Yes"),
        "Departments": encoders["Departments"].transform(
            [department]
        )[0],
        "salary": encoders["salary"].transform(
            [salary]
        )[0]
    }])[features]

    prediction = model.predict(employee)[0]
    probability = model.predict_proba(employee)[0]

    st.subheader("Prediction Results")

    employee_name = name.strip() or "Employee"

    if prediction == 1:
        st.warning(
            f"{employee_name} is predicted to leave."
        )
    else:
        st.success(
            f"{employee_name} is predicted to stay."
        )

    c1, c2 = st.columns(2)

    c1.metric(
        "Stay Probability",
        f"{probability[0] * 100:.2f}%"
    )

    c2.metric(
        "Leave Probability",
        f"{probability[1] * 100:.2f}%"
    )

    st.progress(float(probability[1]))

    st.caption(
        "Predictions are estimates, not guarantees, "
        "and should not be used alone for employment decisions."
    )

st.divider()
st.caption(
    "STISK2133 Predictive Analytics | Assignment 03"
)