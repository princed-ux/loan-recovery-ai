import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

# -------------------------------------------------------------------
# 1. Page Configuration
# -------------------------------------------------------------------
st.set_page_config(page_title="Recovery Risk Terminal", layout="wide")

# -------------------------------------------------------------------
# 2. Load the Recovery Model
# -------------------------------------------------------------------
@st.cache_resource
def load_recovery_model():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Ensure this matches your ACTUAL .pkl filename in the folder
    model_path = os.path.join(current_dir, "recovery_model.pkl") 
    return joblib.load(model_path)

try:
    model = load_recovery_model()
    # Get the order of classes from your model (e.g., ['Fully Recovered', 'Partially...', 'Written Off'])
    model_classes = list(model.classes_)
except Exception as e:
    st.error(f"⚠️ Connection Error: Could not load recovery model. ({e})")
    st.stop()

# -------------------------------------------------------------------
# 3. Sidebar: Data Entry
# -------------------------------------------------------------------
with st.sidebar:
    st.title("📥 Case Entry")
    st.markdown("Enter borrower data for risk assessment.")
    
    st.subheader("Profile")
    age = st.number_input("Age", 18, 90, 44)
    gender = st.selectbox("Gender", ["Male", "Female"])
    employment = st.selectbox("Employment", ["Salaried", "Self-Employed", "Business Owner"])
    dependents = st.number_input("Dependents", 0, 10, 1)
    income = st.number_input("Monthly Income ($)", min_value=0, value=130000)
    
    st.subheader("Loan Status")
    loan_type = st.selectbox("Type", ["Home", "Auto", "Personal", "Business"])
    loan_amount = st.number_input("Principal ($)", value=900000)
    outstanding = st.number_input("Current Balance ($)", value=400000)
    emi = st.number_input("Monthly EMI ($)", value=10000)
    tenure = st.slider("Loan Tenure (Months)", 12, 72, 48)
    interest = st.slider("Interest Rate (%)", 5.0, 25.0, 10.0)
    collateral = st.number_input("Collateral Value ($)", value=350000)
    
    st.subheader("Delinquency")
    missed_payments = st.slider("Missed Payments", 0, 12, 0)
    days_past_due = st.number_input("Days Past Due (DPD)", 0, 365, 5)
    history = st.selectbox("Payment History", ["On-Time", "Delayed", "Missed"])

# -------------------------------------------------------------------
# 4. Main Display: Analysis Terminal
# -------------------------------------------------------------------
st.title("🛡️ Debt Recovery Risk Terminal")
st.markdown("AI-driven delinquency analysis and recovery forecasting.")
st.markdown("---")

# Data Translation Layer
encoded_data = {
    "one_hot__Gender_Female": 1 if gender == "Female" else 0,
    "one_hot__Gender_Male": 1 if gender == "Male" else 0,
    "one_hot__Employment_Type_Business Owner": 1 if employment == "Business Owner" else 0,
    "one_hot__Employment_Type_Salaried": 1 if employment == "Salaried" else 0,
    "one_hot__Employment_Type_Self-Employed": 1 if employment == "Self-Employed" else 0,
    "one_hot__Loan_Type_Auto": 1 if loan_type == "Auto" else 0,
    "one_hot__Loan_Type_Business": 1 if loan_type == "Business" else 0,
    "one_hot__Loan_Type_Home": 1 if loan_type == "Home" else 0,
    "one_hot__Loan_Type_Personal": 1 if loan_type == "Personal" else 0,
    "one_hot__Payment_History_Delayed": 1 if history == "Delayed" else 0,
    "one_hot__Payment_History_Missed": 1 if history == "Missed" else 0,
    "one_hot__Payment_History_On-Time": 1 if history == "On-Time" else 0,
    "remainder__Age": age,
    "remainder__Monthly_Income": income, 
    "remainder__Num_Dependents": dependents,
    "remainder__Loan_Amount": loan_amount,
    "remainder__Loan_Tenure": tenure,
    "remainder__Interest_Rate": interest,
    "remainder__Collateral_Value": collateral,
    "remainder__Outstanding_Loan_Amount": outstanding,
    "remainder__Monthly_EMI": emi,
    "remainder__Num_Missed_Payments": missed_payments,
    "remainder__Days_Past_Due": days_past_due
}

input_df = pd.DataFrame([encoded_data])

# Align columns with model
try:
    input_df = input_df[model.feature_names_in_]
except:
    pass

# Run Analysis
if st.button("RUN RISK ASSESSMENT", type="primary", use_container_width=True):
    try:
        # Get raw probabilities
        proba = model.predict_proba(input_df)[0]
        
        # Map probabilities to class names to find "Fully Recovered"
        prob_dict = dict(zip(model_classes, proba))
        recovery_score = prob_dict.get("Fully Recovered", 0) * 100
        
        st.subheader("📈 Recovery Analysis")
        
        col_m1, col_m2 = st.columns([1, 1])
        
        with col_m1:
            # Display Status
            if recovery_score > 70:
                st.metric("Recovery Probability", f"{recovery_score:.1f}%", delta="Low Risk")
                st.success("### ✅ Status: HIGH RECOVERY LIKELIHOOD")
            elif recovery_score > 35:
                st.metric("Recovery Probability", f"{recovery_score:.1f}%", delta="Moderate Risk", delta_color="inverse")
                st.warning("### ⚠️ Status: PARTIAL RECOVERY EXPECTED")
            else:
                st.metric("Recovery Probability", f"{recovery_score:.1f}%", delta="High Risk", delta_color="normal")
                st.error("### ❌ Status: DEFAULT / WRITE-OFF LIKELY")
            
            st.write(f"**Days Past Due:** {days_past_due} Days")
            st.write(f"**Outstanding Exposure:** ${outstanding:,}")

        with col_m2:
            # PIE CHART: Risk Breakdown
            fig, ax = plt.subplots(figsize=(6, 4))
            # Colors: Green for Fully Recovered, Yellow for Partially, Red for Written Off
            colors = ['#2ecc71', '#f1c40f', '#e74c3c'] 
            ax.pie(proba, labels=model_classes, autopct='%1.1f%%', startangle=140, colors=colors[:len(model_classes)])
            ax.set_title("Decision Probability Distribution")
            st.pyplot(fig)

        st.markdown("---")
        
        # Action Plan & Bar Chart
        st.subheader("📋 Collection Strategy & Exposure")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Recommended Recovery Action:**")
            if recovery_score < 35:
                st.markdown("🔴 **LEGAL ESCALATION:** Immediate transfer to recovery agents or legal notice.")
            elif days_past_due > 60:
                st.markdown("🟡 **INTENSIVE COLLECTION:** Field visit and intensive phone follow-ups.")
            else:
                st.markdown("🟢 **SOFT COLLECTION:** Automated SMS and friendly payment reminders.")
        
        with c2:
            # BAR CHART: Exposure vs Collateral
            risk_chart = pd.DataFrame({
                "Category": ["Outstanding Balance", "Collateral Value"],
                "Amount ($)": [outstanding, collateral]
            }).set_index("Category")
            st.bar_chart(risk_chart)

    except Exception as e:
        st.error(f"Model Prediction Failed: {e}")
else:
    st.info("Enter data in the sidebar and click the button to see the risk analysis.")