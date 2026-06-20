import streamlit as st
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re

# Background image  

page_bg_img = """
<style>
[data-testid="stAppViewContainer"] {
    background-image: url("https://plus.unsplash.com/premium_photo-1681586533774-1d9d42425712?w=600&auto=format&fit=crop&q=60&ixlib=rb-4.1.0&ixid=M3wxMjA3fDB8MHxzZWFyY2h8NXx8ZGF0YXxlbnwwfHwwfHx8MA%3D%3D");
    background-size: cover;
    background-repeat: no-repeat;
    background-attachment: fixed;
}
[data-testid="stHeader"] {
    background: rgba(0,0,0,0);
}
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.8);
}
</style>
"""
st.markdown(page_bg_img, unsafe_allow_html=True)


# Loaded models and preprocessors

log_reg_pipeline = joblib.load("logistic_regression.pkl")
dl_model = load_model("churn_dl_model.h5")
preprocessor = joblib.load("preprocessor.pkl")

sentiment_model = load_model("sentiment_model.keras")
tokenizer = joblib.load("tokenizer.pkl")
label_encoder = joblib.load("label_encoder.pkl")

#title
st.markdown(
    "<h4 style='text-align: center; font-weight: bold;'>📊 TELECOM CUSTOMER CHURN & SENTIMENT PREDICTION</h4>",
    unsafe_allow_html=True
)


# Tabs
tab1, tab2, tab3 = st.tabs(["🔍 Logistic Regression", "🧠 Deep Learning", "💬 Sentiment Prediction"])

# button functions

def user_input(prefix="ml"):
    data = {
        "gender": st.selectbox("Gender", ["Male","Female"], key=f"gender_{prefix}"),
        "SeniorCitizen": st.selectbox("SeniorCitizen", [0,1], key=f"senior_{prefix}"),
        "Partner": st.selectbox("Partner", ["Yes","No"], key=f"partner_{prefix}"),
        "Dependents": st.selectbox("Dependents", ["Yes","No"], key=f"dependents_{prefix}"),
        "tenure": st.slider("Tenure (months)", 0, 72, 12, key=f"tenure_{prefix}"),
        "PhoneService": st.selectbox("PhoneService", ["Yes","No"], key=f"phone_{prefix}"),
        "MultipleLines": st.selectbox("MultipleLines", ["No","Yes","No phone service"], key=f"multiple_{prefix}"),
        "InternetService": st.selectbox("InternetService", ["DSL","Fiber optic","No"], key=f"internet_{prefix}"),
        "OnlineSecurity": st.selectbox("OnlineSecurity", ["Yes","No","No internet service"], key=f"onlinesec_{prefix}"),
        "OnlineBackup": st.selectbox("OnlineBackup", ["Yes","No","No internet service"], key=f"onlinebackup_{prefix}"),
        "DeviceProtection": st.selectbox("DeviceProtection", ["Yes","No","No internet service"], key=f"device_{prefix}"),
        "TechSupport": st.selectbox("TechSupport", ["Yes","No","No internet service"], key=f"tech_{prefix}"),
        "StreamingTV": st.selectbox("StreamingTV", ["Yes","No","No internet service"], key=f"tv_{prefix}"),
        "StreamingMovies": st.selectbox("StreamingMovies", ["Yes","No","No internet service"], key=f"movies_{prefix}"),
        "Contract": st.selectbox("Contract", ["Month-to-month","One year","Two year"], key=f"contract_{prefix}"),
        "PaperlessBilling": st.selectbox("PaperlessBilling", ["Yes","No"], key=f"paperless_{prefix}"),
        "PaymentMethod": st.selectbox("PaymentMethod", ["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"], key=f"payment_{prefix}"),
        "MonthlyCharges": st.number_input("MonthlyCharges", 0.0, 200.0, 70.0, key=f"monthly_{prefix}"),
        "TotalCharges": st.number_input("TotalCharges", 0.0, 10000.0, 500.0, key=f"total_{prefix}"),
        "tenure_group": st.selectbox("Tenure Group", ["0-12","13-24","25-48","49+"], key=f"tenuregroup_{prefix}"),
        "numerOfServicesOpted": st.slider("Number of Services Opted", 0, 10, 3, key=f"numservices_{prefix}"),
        "avg_monthly_spend": st.number_input("Average Monthly Spend", 0.0, 200.0, 70.0, key=f"avgspend_{prefix}"),
        "spending_tier_total_bined": st.selectbox("Spending Tier Total Binned", ["Low","Medium","High"], key=f"spendtier_{prefix}")
    }
    return pd.DataFrame([data])

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text

def predict_sentiment(text, max_len=100):
    text_clean = clean_text(text)
    seq = tokenizer.texts_to_sequences([text_clean])
    pad = pad_sequences(seq, maxlen=max_len, padding='post')
    pred = sentiment_model.predict(pad)
    return label_encoder.inverse_transform([pred.argmax()])[0]

# Tab 1: Logistic Regression

with tab1:
    st.header("Logistic Regression Prediction")
    input_df = user_input(prefix="ml")
    if st.button("Predict with Logistic Regression"):
        prob = log_reg_pipeline.predict_proba(input_df)[0][1]
        st.write(f"Churn Probability (Logistic Regression): {prob:.2f}")

# Tab 2: Deep Learning
with tab2:
    st.header("Deep Learning Prediction")
    input_df = user_input(prefix="dl")
    if st.button("Predict with Deep Learning"):
        X_encoded = preprocessor.transform(input_df).astype("float32")
        prob = dl_model.predict(X_encoded)[0][0]
        st.write(f"Churn Probability (Deep Learning): {prob:.2f}")

# Tab 3: Sentiment Prediction
with tab3:
    st.header("Sentiment Prediction (LSTM)")
    feedback_text = st.text_area("Enter customer feedback text:")
    if st.button("Predict Sentiment"):
        if feedback_text.strip():
            sentiment = predict_sentiment(feedback_text)
            st.success(f"Predicted Sentiment: **{sentiment}**")
        else:
            st.warning("Please enter feedback text to analyze sentiment.")
