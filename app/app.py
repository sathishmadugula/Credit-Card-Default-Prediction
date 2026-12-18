
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="CrediSense | Credit Risk Intelligence",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# 2. DESIGN AND STYLING
# ==========================================================

st.markdown("""
<style>

/* Main background */

.stApp {
    background-color: #F4F7FC;
    color: #172554;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Headings */

h1 {
    color: #102A56 !important;
    font-weight: 800 !important;
    letter-spacing: -0.8px;
}

h2, h3 {
    color: #102A56 !important;
    font-weight: 750 !important;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background-color: #102A56;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

/* Sidebar guide cards */

section[data-testid="stSidebar"] [data-testid="stAlert"] {
    border-radius: 12px;
    padding: 12px;
}

section[data-testid="stSidebar"] [data-testid="stAlert"] p {
    font-size: 16px;
    font-weight: 800;
}

/* Input fields */

div[data-baseweb="input"] input {
    background-color: #FFFFFF;
    color: #102A56;
    border-radius: 8px;
}

div[data-baseweb="select"] {
    border-radius: 8px;
}

/* Buttons */

.stFormSubmitButton > button {
    background: linear-gradient(90deg, #2563EB, #1D4ED8);
    color: #FFFFFF;
    border: none;
    border-radius: 11px;
    min-height: 52px;
    font-size: 16px;
    font-weight: 800;
    transition: 0.2s ease;
}

.stFormSubmitButton > button:hover {
    background: linear-gradient(90deg, #1D4ED8, #1E40AF);
    color: #FFFFFF;
    border: none;
    transform: translateY(-2px);
}

/* Containers */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
}

/* Metrics */

div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 18px;
}

div[data-testid="stMetricLabel"] {
    color: #64748B;
    font-size: 14px;
    font-weight: 700;
}

div[data-testid="stMetricValue"] {
    color: #102A56;
    font-size: 27px;
    font-weight: 800;
    overflow-wrap: anywhere;
}

/* Progress bar size */

div[data-testid="stProgress"] > div {
    background-color: #E2E8F0;
    border-radius: 20px;
    height: 18px;
}

div[data-testid="stProgress"] > div > div {
    border-radius: 20px;
    transition: width 0.5s ease;
}

/* Progress text */

div[data-testid="stProgress"] p {
    font-size: 15px;
    font-weight: 700;
    color: #334155;
}

/* Alerts */

div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Mobile adjustments */

@media (max-width: 768px) {

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 1rem;
    }

    h1 {
        font-size: 1.8rem !important;
    }

    div[data-testid="stMetricValue"] {
        font-size: 21px;
    }

}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. LOAD MODEL
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "credit_card_default_model.pkl"
)

try:

    model_bundle = joblib.load(MODEL_PATH)

    model = model_bundle["model"]
    threshold = float(model_bundle["threshold"])
    model_name = model_bundle["model_name"]

except Exception as e:

    st.error(f"Model loading failed: {e}")
    st.stop()


# ==========================================================
# 4. SIDEBAR
# ==========================================================

with st.sidebar:

    st.title("💳 CrediSense")

    st.caption("CREDIT RISK INTELLIGENCE")

    st.divider()

    st.subheader("About This Project")

    st.write(
        "An AI-powered credit card default prediction "
        "application built using Machine Learning."
    )

    st.divider()

    st.subheader("Model Information")

    st.write("**Algorithm**")
    st.write(model_name)

    st.write("**Decision Threshold**")
    st.write(f"{threshold:.2f}")

    st.write("**Input Features**")
    st.write("23 customer features")

    st.divider()

    st.subheader("Prediction Guide")

    # LOW RISK
    # Removed background color: #DCFCE7
    # Removed border color: #16A34A

    st.markdown(
        """
        <div style="
            padding:12px;
            border-radius:8px;
            margin-bottom:10px;
            color:#000000 !important;
        ">
            <div style="font-weight:800; font-size:15px;">
                LOW RISK
            </div>
            <div style="font-size:12px;">
                Below 30% default probability.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # MEDIUM RISK
    # Removed background color: #DBEAFE
    # Removed border color: #2563EB

    st.markdown(
        """
        <div style="
            padding:12px;
            border-radius:8px;
            margin-bottom:10px;
            color:#000000 !important;
        ">
            <div style="font-weight:800; font-size:15px;">
                MEDIUM RISK
            </div>
            <div style="font-size:12px;">
                30% to below 50% default probability.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # HIGH RISK
    # Removed background color: #FEE2E2
    # Removed border color: #DC2626

    st.markdown(
        """
        <div style="
            padding:12px;
            border-radius:8px;
            margin-bottom:10px;
            color:#000000 !important;
        ">
            <div style="font-weight:800; font-size:15px;">
                HIGH RISK
            </div>
            <div style="font-size:12px;">
                50% or above default probability.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.caption(
        "Academic Machine Learning Project"
    )



# ==========================================================
# 5. PROFESSIONAL HEADER
# ==========================================================


st.title("Credit Risk Intelligence")

st.markdown(
    """
    Assess customer repayment behaviour and estimate
    the probability of future credit card default.
    """
)

st.write("")

with st.container(border=True):

    model_col1, model_col2 = st.columns([2, 1])

    with model_col1:

        st.caption("POWERED BY MACHINE LEARNING")

        st.subheader("🤖 " + model_name)

        st.caption(
            "Selected model for credit default prediction"
        )

    with model_col2:

        st.metric(
            label="DECISION THRESHOLD",
            value=f"{threshold:.2f}"
        )

st.divider()


# ==========================================================
# 6. CUSTOMER INPUT FORM
# ==========================================================

st.header("Customer Assessment")

st.caption(
    "Provide customer information to generate a credit risk assessment."
)


with st.form("credit_default_form"):

    # PERSONAL AND CREDIT INFORMATION

    with st.container(border=True):

        st.subheader("01  |  Personal & Credit Information")

        st.caption(
            "Basic customer details and credit limit."
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            limit_bal = st.number_input(
                "Credit Limit (NTD)",
                min_value=0,
                max_value=1000000,
                value=50000,
                step=1000
            )

        with col2:

            age = st.number_input(
                "Customer Age",
                min_value=18,
                max_value=100,
                value=30
            )

        with col3:

            sex = st.selectbox(
                "Gender",
                options=[1, 2],
                format_func=lambda x:
                    "Male" if x == 1 else "Female"
            )

        col4, col5 = st.columns(2)

        with col4:

            education = st.selectbox(
                "Education Level",
                options=[0, 1, 2, 3, 4]
            )

        with col5:

            marriage = st.selectbox(
                "Marital Status",
                options=[0, 1, 2, 3]
            )


    # REPAYMENT HISTORY

    with st.container(border=True):

        st.subheader("02  |  Repayment History")

        st.caption(
            "Historical repayment status across six months."
        )

        repayment_options = [
            -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8
        ]

        col1, col2, col3 = st.columns(3)

        with col1:

            pay_0 = st.selectbox(
                "September (PAY_0)",
                options=repayment_options
            )

            pay_2 = st.selectbox(
                "August (PAY_2)",
                options=repayment_options
            )

        with col2:

            pay_3 = st.selectbox(
                "July (PAY_3)",
                options=repayment_options
            )

            pay_4 = st.selectbox(
                "June (PAY_4)",
                options=repayment_options
            )

        with col3:

            pay_5 = st.selectbox(
                "May (PAY_5)",
                options=repayment_options
            )

            pay_6 = st.selectbox(
                "April (PAY_6)",
                options=repayment_options
            )


    # BILL AMOUNTS

    with st.container(border=True):

        st.subheader("03  |  Monthly Bill Amounts")

        st.caption(
            "Customer monthly bill amounts in NTD."
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            bill_amt1 = st.number_input(
                "September Bill",
                value=0
            )

            bill_amt2 = st.number_input(
                "August Bill",
                value=0
            )

        with col2:

            bill_amt3 = st.number_input(
                "July Bill",
                value=0
            )

            bill_amt4 = st.number_input(
                "June Bill",
                value=0
            )

        with col3:

            bill_amt5 = st.number_input(
                "May Bill",
                value=0
            )

            bill_amt6 = st.number_input(
                "April Bill",
                value=0
            )


    # PAYMENT AMOUNTS

    with st.container(border=True):

        st.subheader("04  |  Monthly Payment Amounts")

        st.caption(
            "Customer monthly payment amounts in NTD."
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            pay_amt1 = st.number_input(
                "September Payment",
                min_value=0,
                value=0
            )

            pay_amt2 = st.number_input(
                "August Payment",
                min_value=0,
                value=0
            )

        with col2:

            pay_amt3 = st.number_input(
                "July Payment",
                min_value=0,
                value=0
            )

            pay_amt4 = st.number_input(
                "June Payment",
                min_value=0,
                value=0
            )

        with col3:

            pay_amt5 = st.number_input(
                "May Payment",
                min_value=0,
                value=0
            )

            pay_amt6 = st.number_input(
                "April Payment",
                min_value=0,
                value=0
            )


    st.write("")

    submit_button = st.form_submit_button(
        "🔍  ANALYZE CREDIT DEFAULT RISK",
        use_container_width=True
    )


# ==========================================================
# 7. PREDICTION
# ==========================================================

if submit_button:

    if limit_bal <= 0:

        st.warning(
            "Please enter a Credit Limit greater than zero."
        )

    else:

        input_data = pd.DataFrame([{

            "LIMIT_BAL": limit_bal,
            "SEX": sex,
            "EDUCATION": education,
            "MARRIAGE": marriage,
            "AGE": age,

            "PAY_0": pay_0,
            "PAY_2": pay_2,
            "PAY_3": pay_3,
            "PAY_4": pay_4,
            "PAY_5": pay_5,
            "PAY_6": pay_6,

            "BILL_AMT1": bill_amt1,
            "BILL_AMT2": bill_amt2,
            "BILL_AMT3": bill_amt3,
            "BILL_AMT4": bill_amt4,
            "BILL_AMT5": bill_amt5,
            "BILL_AMT6": bill_amt6,

            "PAY_AMT1": pay_amt1,
            "PAY_AMT2": pay_amt2,
            "PAY_AMT3": pay_amt3,
            "PAY_AMT4": pay_amt4,
            "PAY_AMT5": pay_amt5,
            "PAY_AMT6": pay_amt6

        }])

        try:

            probability = float(
                model.predict_proba(input_data)[0][1]
            )

            prediction = int(
                probability >= threshold
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")
            st.stop()


        # ==================================================
        # 8. DYNAMIC PROBABILITY BAR COLOR
        # ==================================================

        if prediction == 1:

            progress_color = "#FCA5A5"
            progress_background = "#FEE2E2"

        else:

            progress_color = "#86EFAC"
            progress_background = "#DCFCE7"


        st.markdown(
            f"""
            <style>

            div[data-testid="stProgress"] > div {{
                background-color: {progress_background} !important;
                height: 20px !important;
                border-radius: 20px !important;
            }}

            div[data-testid="stProgress"] > div > div {{
                background-color: {progress_color} !important;
                border-radius: 20px !important;
            }}

            </style>
            """,
            unsafe_allow_html=True
        )


        
        # ==================================================
        # 9. PREDICTION RESULT
        # ==================================================

        st.divider()

        st.header("Prediction Analysis")

        st.caption(
            "AI-powered assessment based on the customer information."
        )

        # Risk classification
        if probability < 0.30:
            risk_category = "LOW RISK"
            risk_color = "#86EFAC"
            risk_background = "#DCFCE7"

        elif probability < 0.50:
            risk_category = "MEDIUM RISK"
            risk_color = "#93C5FD"
            risk_background = "#DBEAFE"

        else:
            risk_category = "HIGH RISK"
            risk_color = "#FCA5A5"
            risk_background = "#FEE2E2"


        result_col1, result_col2 = st.columns([1, 1])

        with result_col1:

            with st.container(border=True):

                st.subheader("Default Probability")

                st.markdown(
                    f"""
                    <div style="
                        font-size:32px;
                        font-weight:700;
                        margin-bottom:10px;
                    ">
                        {probability * 100:.2f}%
                    </div>

                    <div style="
                        width:100%;
                        height:12px;
                        background-color:{risk_background};
                        border-radius:10px;
                        overflow:hidden;
                    ">
                        <div style="
                            width:{probability * 100:.2f}%;
                            height:12px;
                            background-color:{risk_color};
                            border-radius:10px;
                        "></div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.caption(
                    f"Decision Threshold: {threshold * 100:.0f}%"
                )


        with result_col2:

            with st.container(border=True):

                st.subheader("Risk Classification")

                if risk_category == "LOW RISK":

                    st.success("LOW RISK")

                    st.markdown("## ✓ Low Default Risk")

                    st.write(
                        "The estimated default probability is relatively low."
                    )

                elif risk_category == "MEDIUM RISK":

                    st.info("MEDIUM RISK")

                    st.markdown("## ⚠️ Moderate Default Risk")

                    st.write(
                        "The estimated default probability indicates "
                        "a moderate level of default risk."
                    )

                else:

                    st.error("HIGH RISK")

                    st.markdown("## ⚠️ High Default Risk")

                    st.write(
                        "The estimated default probability is relatively high."
                    )


        # ==================================================
        # 10. CUSTOMER SUMMARY
        # ==================================================

        st.divider()

        st.header("Customer Summary")

        st.caption(
            "Overview of the customer information used in prediction."
        )

        summary_col1, summary_col2, summary_col3 = st.columns(3)

        with summary_col1:
            with st.container(border=True):
                st.metric(
                    label="💳 CREDIT LIMIT",
                    value=f"NTD {limit_bal:,}"
                )
                st.caption("Customer credit limit")

        with summary_col2:
            with st.container(border=True):
                st.metric(
                    label="👤 CUSTOMER AGE",
                    value=f"{age} years"
                )
                st.caption("Customer age")

        with summary_col3:
            with st.container(border=True):
                st.metric(
                    label="📊 REPAYMENT STATUS",
                    value=str(pay_0)
                )
                st.caption("September repayment status")

                

        # ==================================================
        # 11. MODEL DETAILS
        # ==================================================

        st.divider()

        st.subheader("Model Information")

        info_col1, info_col2, info_col3 = st.columns(3)

        with info_col1:

            st.write("**Algorithm**")
            st.write(model_name)

        with info_col2:

            st.write("**Decision Threshold**")
            st.write(f"{threshold:.2f}")

        with info_col3:

            st.write("**Input Features**")
            st.write("23 customer features")


        st.info(
            "This is an academic machine learning project. "
            "Predictions are estimates and are not guarantees "
            "of actual customer repayment behaviour. "
            "This model should not be used as the sole basis "
            "for real credit approval decisions."
        )


# ==========================================================
# 12. FOOTER
# ==========================================================

st.divider()

st.caption("CrediSense | Credit Risk Intelligence")

st.caption("Built with Python, Scikit-learn and Streamlit")