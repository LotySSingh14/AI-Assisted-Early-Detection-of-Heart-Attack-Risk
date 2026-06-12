# app.py
import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ==============================
# Page Config
# ==============================
st.set_page_config(
    page_title="💓 Heart Attack Risk Prediction",
    layout="wide",
    initial_sidebar_state="expanded",
)
# ==============================
# Load CatBoost Model
# ==============================
@st.cache_resource
def load_model():
    model = joblib.load("catboost_model.pkl")  # Your optimized CatBoost model
    return model

cat_model = load_model()

# ==============================
# App Title
# ==============================
st.title("💓 Heart Attack Risk Prediction")
st.markdown(
    """
    Adjust patient information in the sidebar to see dynamic predictions.
    """
)

# ==============================
# Sidebar Inputs
# ==============================
st.sidebar.header("Patient Information")

def user_input_features():
    age = st.sidebar.number_input("Age", 1, 120, 45)
    sex = st.sidebar.selectbox("Sex", ["Male", "Female"])
    cp = st.sidebar.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
    trestbps = st.sidebar.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
    chol = st.sidebar.number_input("Serum Cholesterol (mg/dl)", 100, 600, 200)
    fbs = st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl", ["Yes", "No"])
    restecg = st.sidebar.selectbox("Resting ECG (0-2)", [0, 1, 2])
    thalch = st.sidebar.number_input("Max Heart Rate Achieved", 60, 250, 150)
    exang = st.sidebar.selectbox("Exercise Induced Angina", ["Yes", "No"])
    oldpeak = st.sidebar.number_input("ST Depression", 0.0, 10.0, 1.0, step=0.1)
    slope = st.sidebar.selectbox("Slope of ST Segment (0-2)", [0, 1, 2])
    ca = st.sidebar.selectbox("Number of Major Vessels (0-3)", [0, 1, 2, 3])
    thal = st.sidebar.selectbox("Thalassemia (1=normal,2=fixed,3=reversible)", [1, 2, 3])

    # Convert categorical to numeric
    sex_num = 1 if sex == "Male" else 0
    fbs_num = 1 if fbs == "Yes" else 0
    exang_num = 1 if exang == "Yes" else 0

    data = {
        'age': age,
        'sex': sex_num,
        'cp': cp,
        'trestbps': trestbps,
        'chol': chol,
        'fbs': fbs_num,
        'restecg': restecg,
        'thalch': thalch,
        'exang': exang_num,
        'oldpeak': oldpeak,
        'slope': slope,
        'ca': ca,
        'thal': thal
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# ==============================
# Tabs Layout
# ==============================
tab1, tab2, tab3 = st.tabs(["Prediction", "Feature Impact", "Advice"])

# ==============================
# Tab 1: Prediction with Gauge
# ==============================
with tab1:
    # Prediction
    prob = cat_model.predict_proba(input_df)[0][1]
    prob_percent = prob * 100

    # Categorize risk
    if prob <= 0.33:
        risk = 'Low Risk'
        color = 'green'
    elif prob <= 0.66:
        risk = 'Medium Risk'
        color = 'orange'
    else:
        risk = 'High Risk'
        color = 'red'

    # Heart risk gauge using matplotlib
    fig, ax = plt.subplots(figsize=(6, 1))
    ax.barh([0], [prob_percent], color=color, height=0.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Heart Attack Risk (%)")
    ax.set_yticks([])
    ax.set_title(f"Predicted Risk: {risk} ({prob_percent:.2f}%)")
    st.pyplot(fig)

# ==============================
# Tab 2: SHAP Feature Impact
# ==============================
with tab2:
    # Assuming `feature_importances` is loaded from CatBoost
    feature_importances = dict(zip(
        cat_model.feature_names_,
        cat_model.feature_importances_
    ))

    top5_features = pd.DataFrame({
        'Feature': feature_importances.keys(),
        'Importance': feature_importances.values()
    }).sort_values(by='Importance', ascending=False).head(5)

    fig = px.bar(
        top5_features,
        x='Importance',
        y='Feature',
        orientation='h',
        color='Importance',
        color_continuous_scale='Reds',
        text='Importance',
        title="Top 5 Feature Impacts"
    )
    fig.update_layout(
        yaxis=dict(autorange="reversed"),
        margin=dict(l=0, r=0, t=40, b=0),
        height=300
    )
    st.plotly_chart(fig, width="stretch")

# ==============================
# Tab 3: Advice Panel
# ==============================
with tab3:
    st.subheader("Health Advice")
    if prob <= 0.33:
        st.success("✅ Your heart risk is low.\n Keep maintaining a healthy lifestyle!")
        st.info("- Continue regular exercise\n- Maintain balanced diet\n- Regular checkups")
    elif prob <= 0.66:
        st.warning("⚠️ Your heart risk is moderate.\n Take preventive measures!")
        st.info("- Reduce stress\n- Monitor cholesterol and blood pressure\n- Avoid smoking/alcohol")
    else:
        st.error("🚨 High heart risk detected!\n Consult a cardiologist immediately!")
        st.info("- Seek medical advice\n- Regular monitoring\n- Lifestyle and medication adjustments")