import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Fraud Detection", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load('fraud_detection_model.pkl'), joblib.load('scaler.pkl'), joblib.load('feature_names.pkl')

model, scaler, feature_names = load_model()

st.title("🔍 Online Payment Fraud Detection")
st.write("İşlem detaylarını girin ve analiz edin")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        amount = st.number_input("💰 İşlem Miktarı", min_value=0.0, value=1000.0)
        trans_type = st.selectbox("🏦 İşlem Tipi", ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"])
        oldbalanceOrg = st.number_input("💵 Gönderen Mevcut Bakiye", min_value=0.0, value=5000.0)
        newbalanceOrig = st.number_input("💵 Gönderen Yeni Bakiye", min_value=0.0, value=4000.0)
    
    with col2:
        oldbalanceDest = st.number_input("💰 Alıcı Mevcut Bakiye", min_value=0.0, value=2000.0)
        newbalanceDest = st.number_input("💰 Alıcı Yeni Bakiye", min_value=0.0, value=3000.0)
    
    submitted = st.form_submit_button("🔍 ANALİZ ET", use_container_width=True)

if submitted:
    # One-hot encoding
    input_data = {
        'amount': amount,
        'oldbalanceOrg': oldbalanceOrg,
        'newbalanceOrig': newbalanceOrig,
        'oldbalanceDest': oldbalanceDest,
        'newbalanceDest': newbalanceDest,
        'type_CASH_OUT': 1 if trans_type == 'CASH_OUT' else 0,
        'type_DEBIT': 1 if trans_type == 'DEBIT' else 0,
        'type_PAYMENT': 1 if trans_type == 'PAYMENT' else 0,
        'type_TRANSFER': 1 if trans_type == 'TRANSFER' else 0
    }
    
    input_df = pd.DataFrame([input_data])[feature_names]
    prediction = model.predict(scaler.transform(input_df))[0]
    probability = model.predict_proba(scaler.transform(input_df))[0]
    
    # Sonuç
    if prediction == 0:
        st.success(f"✅ GÜVENLİ İŞLEM (Risk: %{probability[1]*100:.1f})")
    else:
        st.error(f"⚠️ ŞÜPHELİ İŞLEM! (Risk: %{probability[1]*100:.1f})")
    
    # Basit metrikler
    col1, col2, col3 = st.columns(3)
    col1.metric("Model Accuracy", "99.6%")
    col2.metric("Precision", "95.7%")
    col3.metric("Recall", "99.3%")