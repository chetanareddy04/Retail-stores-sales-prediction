from tensorflow.keras.models import load_model
import streamlit as st
import pandas as pd
import joblib
from datetime import date

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Retail Store Sales Prediction",
    page_icon="🛍️",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F4F7F6;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.header-box {
    background: linear-gradient(120deg, #102A43, #176B68);
    padding: 30px;
    border-radius: 16px;
    margin-bottom: 25px;
    text-align: center;
    box-shadow: 0 5px 15px rgba(16,42,67,0.12);
}

.header-box h1 {
    color: white;
    font-size: 32px;
    font-weight: 700;
    margin-bottom: 10px;
}

.header-box p {
    color: #D5EAE7;
    font-size: 16px;
    margin-bottom: 0;
}

h2, h3 {
    color: #163A45 !important;
    font-weight: 650 !important;
}

[data-testid="stForm"] {
    background-color: white;
    padding: 25px;
    border-radius: 14px;
    border: 1px solid #DCE8E5;
    box-shadow: 0 3px 12px rgba(16,42,67,0.05);
}

.stSelectbox label,
.stNumberInput label,
.stDateInput label {
    color: #254B52 !important;
    font-weight: 600 !important;
}

.stSelectbox div[data-baseweb="select"],
.stNumberInput input {
    border-radius: 8px;
}

.stFormSubmitButton button {
    background: linear-gradient(90deg, #167D78, #229C85);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 12px 25px;
    font-size: 16px;
    font-weight: 650;
    width: 100%;
}

.stFormSubmitButton button:hover {
    background: linear-gradient(90deg, #105F5B, #167D78);
    color: white;
    border: none;
}

.result-box {
    background: linear-gradient(120deg, #E3F4EE, #D8EFEB);
    border: 1px solid #A8D9CA;
    border-left: 6px solid #16856F;
    padding: 25px;
    border-radius: 12px;
    margin-top: 20px;
    text-align: center;
}

.result-label {
    color: #315D56;
    font-size: 17px;
    font-weight: 600;
}

.result-value {
    color: #126B56;
    font-size: 34px;
    font-weight: 750;
    margin-top: 8px;
}

.footer {
    text-align: center;
    color: #71858A;
    font-size: 13px;
    padding: 25px 0 5px 0;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MODEL AND PREPROCESSOR
# --------------------------------------------------

@st.cache_resource
def load_artifacts():
    model = load_model("Retail_sales_model.keras")
    preprocessor = joblib.load("Retail_sales_model_preprocessor")
    return model, preprocessor


model, preprocessor = load_artifacts()


# --------------------------------------------------
# INPUT MAPPINGS
# --------------------------------------------------

# Store Type display labels
# These are proposed labels, not official Rossmann definitions.

store_type_mapping = {
    "Personal Care & Beauty Store": "a",
    "Family & Baby Care Store": "b",
    "Health & Wellness Store": "c",
    "Home & Lifestyle Store": "d"
}

# Assortment mapping

assortment_mapping = {
    "Basic Product Range": "a",
    "Extra Product Range": "b",
    "Extended Product Range": "c"
}

# Holiday mapping

holiday_mapping = {
    "No Holiday": "0",
    "Public Holiday": "a",
    "Easter Holiday": "b",
    "Christmas Holiday": "c"
}

# Day mapping

day_mapping = {
    "Monday": 1,
    "Tuesday": 2,
    "Wednesday": 3,
    "Thursday": 4,
    "Friday": 5,
    "Saturday": 6,
    "Sunday": 7
}


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.markdown("""
<div class="header-box">
    <h1>Retail Store Daily Sales Prediction</h1>
    <p>
        Artificial Neural Network based sales forecasting
        for smarter retail planning and decision-making.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

st.subheader(" Enter Store Details")

st.write(
    "Provide the store information, customer details, "
    "promotional activities and holiday information "
    "to estimate expected daily sales."
)


with st.form("sales_form"):

    col1, col2 = st.columns(2)

    # --------------------------------------------------
    # STORE AND CUSTOMER INFORMATION
    # --------------------------------------------------

    with col1:

        st.markdown("####  Store & Customer Information")

        store_type_label = st.selectbox(
            "Store Type",
            options=list(store_type_mapping.keys())
        )

        assortment_label = st.selectbox(
            "Product Assortment",
            options=list(assortment_mapping.keys())
        )

        customers = st.number_input(
            "Expected Number of Customers",
            min_value=0,
            value=500,
            step=1
        )

        open_status = st.selectbox(
            "Store Operating Status",
            ["Open", "Closed"]
        )

        competition_distance = st.number_input(
            "Distance to Nearest Competitor (metres)",
            min_value=0.0,
            value=500.0,
            step=100.0
        )

        competition_month = st.number_input(
            "Competitor Opening Month (0 if unknown)",
            min_value=0,
            max_value=12,
            value=0,
            step=1
        )

        competition_year = st.number_input(
            "Competitor Opening Year (0 if unknown)",
            min_value=0,
            max_value=2026,
            value=0,
            step=1
        )

    # --------------------------------------------------
    # PROMOTIONS AND HOLIDAYS
    # --------------------------------------------------

    with col2:

        st.markdown("####  Promotions & Holidays")

        promo_status = st.selectbox(
            "Is a Promotion Active?",
            ["Yes", "No"]
        )

        state_holiday_label = st.selectbox(
            "Holiday Type",
            options=list(holiday_mapping.keys())
        )

        school_holiday_status = st.selectbox(
            "Is It a School Holiday?",
            ["Yes", "No"]
        )

        promo2_status = st.selectbox(
            "Is the Store Participating in Continuing Promotions?",
            ["Yes", "No"]
        )

        promo2_week = st.number_input(
            "Continuing Promotion Start Week",
            min_value=0,
            max_value=52,
            value=0,
            step=1
        )

        promo2_year = st.number_input(
            "Continuing Promotion Start Year",
            min_value=0,
            max_value=2026,
            value=0,
            step=1
        )

        st.caption(
            "Enter 0 for promotion start week and year "
            "if the store is not participating."
        )

    # --------------------------------------------------
    # PREDICTION DATE
    # --------------------------------------------------

    st.markdown("####  Prediction Date")

    prediction_date = st.date_input(
        "Select the Date",
        value=date(2015, 1, 1),
        min_value=date(2013, 1, 1),
        max_value=date(2035, 12, 31)
    )

    st.caption(
        "The day of the week, year, month and day "
        "will be calculated automatically."
    )

    st.write("")

    submitted = st.form_submit_button(
        "Predict Daily Sales"
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submitted:

    # Convert user-friendly selections into original values

    store_type = store_type_mapping[store_type_label]

    assortment = assortment_mapping[assortment_label]

    state_holiday = holiday_mapping[state_holiday_label]

    open_store = 1 if open_status == "Open" else 0

    promo = 1 if promo_status == "Yes" else 0

    school_holiday = (
        1 if school_holiday_status == "Yes" else 0
    )

    promo2 = 1 if promo2_status == "Yes" else 0

    # Set Promo2 details to zero when not participating

    if promo2 == 0:
        promo2_week = 0
        promo2_year = 0

    # Extract date information

    year = prediction_date.year
    month = prediction_date.month
    day = prediction_date.day

    # Monday = 1, Sunday = 7

    day_of_week = prediction_date.weekday() + 1

    # --------------------------------------------------
    # CREATE MODEL INPUT
    # --------------------------------------------------

    input_data = pd.DataFrame([{
        "DayOfWeek": day_of_week,
        "Customers": customers,
        "Open": open_store,
        "Promo": promo,
        "StateHoliday": state_holiday,
        "SchoolHoliday": school_holiday,
        "StoreType": store_type,
        "Assortment": assortment,
        "CompetitionDistance": competition_distance,
        "CompetitionOpenSinceMonth": competition_month,
        "CompetitionOpenSinceYear": competition_year,
        "Promo2": promo2,
        "Promo2SinceWeek": promo2_week,
        "Promo2SinceYear": promo2_year,
        "Year": year,
        "Month": month,
        "Day": day
    }])

    try:

        # Preprocess input using the existing fitted preprocessor

        processed_data = preprocessor.transform(input_data)

        # Predict sales using the existing ANN

        prediction = model.predict(
            processed_data,
            verbose=0
        )[0][0]

        # Display prediction

        st.markdown(f"""
        <div class="result-box">
            <div class="result-label">
                Predicted Daily Sales
            </div>
            <div class="result-value">
                {prediction:,.2f}
            </div>
        </div>
        """, unsafe_allow_html=True)

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    Retail Store Daily Sales Prediction |
    Powered by Artificial Neural Networks
</div>
""", unsafe_allow_html=True)
