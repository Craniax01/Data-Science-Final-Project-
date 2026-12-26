import os

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")

# ---------------------------------------------------------
# Custom styling (CSS)
# ---------------------------------------------------------
st.markdown("""
<style>
    /* Hide Streamlit's default menu and footer */
    #MainMenu, footer, header {visibility: hidden;}

    /* Gradient header banner */
    .hero {
        background: linear-gradient(135deg, #0f766e 0%, #134e4a 50%, #1e293b 100%);
        padding: 2rem 2rem 1.6rem 2rem;
        border-radius: 18px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }
    .hero h1 {
        color: #ffffff;
        font-size: 2.2rem;
        margin: 0 0 0.4rem 0;
    }
    .hero p {
        color: #ccfbf1;
        font-size: 1rem;
        margin: 0;
    }

    /* Form card */
    [data-testid="stForm"] {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 16px;
        padding: 1.5rem;
    }

    /* Section titles inside the form */
    .section-title {
        color: #5eead4;
        font-weight: 600;
        font-size: 0.95rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.3rem;
    }

    /* Predict button */
    .stFormSubmitButton button {
        background: linear-gradient(90deg, #14b8a6, #0d9488);
        color: #ffffff;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.6rem;
    }
    .stFormSubmitButton button:hover {
        background: linear-gradient(90deg, #2dd4bf, #14b8a6);
        color: #ffffff;
    }

    /* Result cards */
    .result-card {
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        margin: 1rem 0;
    }
    .result-leave {
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid #ef4444;
    }
    .result-stay {
        background: rgba(34, 197, 94, 0.12);
        border: 1px solid #22c55e;
    }
    .result-card h2 {
        margin: 0;
        font-size: 1.6rem;
    }
    .result-card .big-number {
        font-size: 3rem;
        font-weight: 700;
        margin: 0.3rem 0;
    }
    .result-card p {
        margin: 0;
        color: #cbd5e1;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Header banner
# ---------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>📉 Customer Churn Predictor</h1>
    <p>Enter a customer's details to predict whether they are likely to leave the company.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Load the model, scaler and column list (cached so they load once)
# ---------------------------------------------------------
folder = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_files():
    model = joblib.load(os.path.join(folder, "models", "model.pkl"))
    scaler = joblib.load(os.path.join(folder, "models", "scaler.pkl"))
    columns = joblib.load(os.path.join(folder, "models", "columns.pkl"))
    return model, scaler, columns

try:
    model, scaler, columns = load_files()
except FileNotFoundError:
    st.error("model.pkl, scaler.pkl or columns.pkl not found. Put them in the models folder next to app.py.")
    st.stop()

NUM_COLS = ["tenure", "MonthlyCharges"]

# ---------------------------------------------------------
# Sidebar: project info and model scores
# ---------------------------------------------------------
with st.sidebar:
    st.header("About this project")
    st.write("Random Forest model trained on the **Telco Customer Churn** dataset (7,043 customers).")

    st.subheader("Model performance")
    col_a, col_b = st.columns(2)
    col_a.metric("Recall", "77%")
    col_b.metric("Accuracy", "76%")
    col_a.metric("F1-score", "0.63")
    col_b.metric("ROC-AUC", "0.84")

    st.caption("Recall = share of leaving customers the model catches.")

    st.subheader("Biggest churn signals")
    st.write("- New customers (low tenure)\n"
             "- Month-to-month contracts\n"
             "- High monthly charges\n"
             "- Fiber optic internet\n"
             "- Electronic check payment")

    st.caption("Built by Milan Thapa · Data Science Final Project")

# ---------------------------------------------------------
# Input form
# ---------------------------------------------------------
with st.form("customer_form"):
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<p class="section-title">Account</p>', unsafe_allow_html=True)
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
        monthly_charges = st.number_input("Monthly charges", min_value=18.0, max_value=120.0, value=70.0, step=0.5)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment_method = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                         "Bank transfer (automatic)",
                                                         "Credit card (automatic)"])
        paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"])

        st.markdown('<p class="section-title">Customer</p>', unsafe_allow_html=True)
        senior_citizen = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Has a partner", ["No", "Yes"])
        dependents = st.selectbox("Has dependents", ["No", "Yes"])

    with col2:
        st.markdown('<p class="section-title">Services</p>', unsafe_allow_html=True)
        internet_service = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        online_security = st.selectbox("Online security", ["No", "Yes"])
        online_backup = st.selectbox("Online backup", ["No", "Yes"])
        device_protection = st.selectbox("Device protection", ["No", "Yes"])
        tech_support = st.selectbox("Tech support", ["No", "Yes"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes"])
        streaming_movies = st.selectbox("Streaming movies", ["No", "Yes"])
        multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])

    submitted = st.form_submit_button("Predict churn", use_container_width=True)

# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------
if submitted:
    # 1. Customers with no internet can't have internet add-ons
    if internet_service == "No":
        online_security = online_backup = device_protection = "No internet service"
        tech_support = streaming_tv = streaming_movies = "No internet service"

    # 2. Put the inputs into a one-row table (same column names as training)
    customer = pd.DataFrame([{
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges
    }])

    # 3. Text -> 0/1 columns, then match the exact training columns
    customer_encoded = pd.get_dummies(customer)
    customer_encoded = customer_encoded.reindex(columns=columns, fill_value=0)

    # 4. Scale the number columns with the saved scaler
    customer_encoded[NUM_COLS] = scaler.transform(customer_encoded[NUM_COLS])

    # 5. Predict
    prediction = model.predict(customer_encoded)[0]
    prob_churn = model.predict_proba(customer_encoded)[0][1]

    # 6. Show the result card
    if prediction == 1:
        st.markdown(f"""
        <div class="result-card result-leave">
            <h2>⚠️ Likely to LEAVE</h2>
            <div class="big-number" style="color:#f87171;">{prob_churn:.0%}</div>
            <p>chance of churn — consider offering a discount or a longer contract.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-card result-stay">
            <h2>✅ Likely to STAY</h2>
            <div class="big-number" style="color:#4ade80;">{1 - prob_churn:.0%}</div>
            <p>chance of staying — this customer looks loyal.</p>
        </div>
        """, unsafe_allow_html=True)

    st.progress(float(prob_churn), text=f"Churn probability: {prob_churn:.0%}")

    with st.expander("See the input sent to the model"):
        st.dataframe(customer, hide_index=True)

# ---------------------------------------------------------
# Feature importance (what the model cares about most)
# ---------------------------------------------------------
with st.expander("Which features matter most?"):
    importance = (pd.DataFrame({"Feature": columns,
                                "Importance": model.feature_importances_})
                  .sort_values("Importance", ascending=False)
                  .head(10)
                  .set_index("Feature"))
    st.bar_chart(importance)