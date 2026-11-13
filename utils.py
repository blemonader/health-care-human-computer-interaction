import os

import joblib
import streamlit as st


@st.cache_resource
def load_models():
    try:
        model_clf = joblib.load("models/rf_cls_model.pkl")
        model_reg = joblib.load("models/reg_model.pkl")
        scaler = joblib.load("models/scaler.pkl")
        return model_clf, model_reg, scaler, None
    except Exception as e:
        return None, None, None, str(e)


@st.cache_resource
def load_audit_data():
    try:
        y_cls_test = joblib.load("models/y_cls_test.pkl")
        y_cls_pred_lr = joblib.load("models/y_cls_pred_lr.pkl")
        sens_test = joblib.load("models/sens_test.pkl")
        y_test_pred_improved = None
        if os.path.exists("models/y_test_pred_improved.pkl"):
            y_test_pred_improved = joblib.load("models/y_test_pred_improved.pkl")
        return y_cls_test, y_cls_pred_lr, sens_test, y_test_pred_improved, None
    except Exception as e:
        return None, None, None, None, str(e)


def age_to_group(age):
    if age < 35:
        return "Young"
    elif age <= 50:
        return "Middle"
    else:
        return "Old"
