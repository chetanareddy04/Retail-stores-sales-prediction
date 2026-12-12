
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
    page_icon=None,
    layout="wide"
)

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
# MAPPINGS
# --------------------------------------------------

store_type_mapping = {
    "Personal Care & Beauty Store": "a",
    "Family & Baby Care Store": "b",
    "Health & Wellness Store": "c",
    "Home & Lifestyle Store": "d"
}

assortment_mapping = {
    "Basic Product Range": "a",
    "Extra Product Range": "b",
    "Extended Product Range": "c"
}

holiday_mapping = {
    "No Holiday": "0",
    "Public Holiday": "a",
    "Easter Holiday": "b",
    "Christmas Holiday": "c"
}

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
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F7F6;
}

/* Main content area */
.block-container {
    padding-top: 2.5rem !important;
    padding-bottom: 2rem;
    max-width: 1250px;
}

/* --------------------------------------------------
   HEADER / TITLE BOX
-------------------------------------------------- */

.header-box {
    background-image:
        linear-gradient(
            90deg,
            rgba(5, 20, 25, 0.58) 0%,
            rgba(5, 20, 25, 0.32) 55%,
            rgba(5, 20, 25, 0.12) 100%
        ),
        url("https://images.unsplash.com/photo-1534723452862-4c874018d66d?auto=format&fit=crop&w=1800&q=85");

    background-size: cover;
    background-position: center 48%;
    background-repeat: no-repeat;

    min-height: 230px;
    height: auto;

    padding: 45px 38px 38px 38px;
    box-sizing: border-box;
    overflow: visible;

    border-radius: 16px;
    text-align: left;

    margin-top: 12px;
    margin-bottom: 28px;

    box-shadow: 0 8px 25px rgba(0,0,0,0.15);
}

/* Main title */
.header-box h1 {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;

    font-size: 36px !important;
    font-weight: 800 !important;
    line-height: 1.4 !important;

    margin: 0 0 14px 0 !important;
    padding: 0 !important;

    text-shadow: 0 3px 12px rgba(0,0,0,0.95);
}

/* Subtitle */
.header-box p {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;

    font-size: 16px !important;
    font-weight: 600 !important;
    line-height: 1.7 !important;

    max-width: 700px;

    margin: 0 !important;
    padding: 0 !important;

    text-shadow: 0 2px 7px rgba(0,0,0,0.9);
}

/* --------------------------------------------------
   HEADINGS
-------------------------------------------------- */

h2, h3, h4 {
    color: #173B4D !important;
}

/* --------------------------------------------------
   FORM CONTAINER
-------------------------------------------------- */

[data-testid="stForm"] {
    background-color: #FFFFFF;
    padding: 28px;
    border-radius: 16px;
    border: 1px solid #E0E9E7;
    box-shadow: 0 4px 18px rgba(0,0,0,0.05);
}

/* Input labels */
[data-testid="stWidgetLabel"] p {
    color: #294653 !important;
    font-weight: 600 !important;
    font-size: 14px !important;
}

/* Input spacing */
[data-testid="stSelectbox"],
[data-testid="stNumberInput"],
[data-testid="stDateInput"] {
    margin-bottom: 10px;
}

/* Input boxes */
.stSelectbox div[data-baseweb="select"] > div,
.stNumberInput input,
.stDateInput input {
    border-radius: 8px !important;
}

/* --------------------------------------------------
   SUBMIT BUTTON
-------------------------------------------------- */

.stFormSubmitButton button {
    background: linear-gradient(90deg, #176B68, #249B89);
    color: #FFFFFF !important;
    border: none;
    border-radius: 9px;
    padding: 10px 25px;
    font-weight: 700;
    transition: 0.3s ease;
}

.stFormSubmitButton button:hover {
    background: #125451;
    color: #FFFFFF !important;
    border: none;
}

/* --------------------------------------------------
   PREDICTION RESULT BOX
-------------------------------------------------- */

.result-box {
    background: linear-gradient(135deg, #E2F4EF, #F1FAF7);
    border: 1px solid #B8DED3;
    border-left: 6px solid #168477;
    padding: 25px;
    border-radius: 13px;
    margin-top: 25px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.05);
}

.result-label {
    color: #37665E;
    font-size: 16px;
    font-weight: 600;
    margin-bottom: 8px;
}

.result-value {
    color: #116B5F;
    font-size: 32px;
    font-weight: 800;
}

/* --------------------------------------------------
   FOOTER
-------------------------------------------------- */

.footer {
    text-align: center;
    color: #6B8580;
    font-size: 13px;
    margin-top: 35px;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="header-box">
    <h1>Retail Store Daily Sales Prediction</h1>
    <p>
        An Artificial Neural Network based forecasting
        application designed to estimate daily retail sales
        and support smarter business planning and
        operational decision-making.
    </p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# STORE DETAILS
# --------------------------------------------------

st.subheader("Enter Store Details")

st.write(
    "Provide the store information, customer details, promotional "
    "activities and holiday information to estimate expected daily sales."
)

with st.form("sales_form"):

    st.markdown("#### Store & Customer Information")

    col1, col2 = st.columns(2)

    with col1:
        store_type = st.selectbox(
            "Store Type",
            list(store_type_mapping.keys())
        )

        assortment = st.selectbox(
            "Product Assortment",
            list(assortment_mapping.keys())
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

    with col2:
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
            value=0
        )

        competition_year = st.number_input(
            "Competitor Opening Year (0 if unknown)",
            min_value=0,
            max_value=2026,
            value=0
        )

    st.markdown("#### Promotions & Holidays")

    col3, col4 = st.columns(2)

    with col3:
        promo_status = st.selectbox(
            "Is a Promotion Active?",
            ["Yes", "No"]
        )

        holiday_type = st.selectbox(
            "Holiday Type",
            list(holiday_mapping.keys())
        )

        school_holiday_status = st.selectbox(
            "Is It a School Holiday?",
            ["Yes", "No"]
        )

    with col4:
        promo2_status = st.selectbox(
            "Is the Store Participating in Continuing Promotions?",
            ["Yes", "No"]
        )

        promo2_week = st.number_input(
            "Continuing Promotion Start Week",
            min_value=0,
            max_value=52,
            value=0
        )

        promo2_year = st.number_input(
            "Continuing Promotion Start Year",
            min_value=0,
            max_value=2026,
            value=0
        )

    st.caption(
        "Enter 0 for promotion start week and year if the store is not participating."
    )

    st.markdown("#### Prediction Date")

    prediction_date = st.date_input(
        "Select the Date",
        value=date(2015, 1, 1),
        min_value=date(2013, 1, 1),
        max_value=date(2035, 12, 31)
    )

    st.caption(
        "The day of the week, year, month and day will be calculated automatically."
    )

    submit = st.form_submit_button(
        "Predict Daily Sales",
        use_container_width=True
    )

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submit:

    try:

        # Store information
        store_type_value = store_type_mapping[store_type]
        assortment_value = assortment_mapping[assortment]

        # Binary values
        open_store = 1 if open_status == "Open" else 0
        promo = 1 if promo_status == "Yes" else 0
        school_holiday = 1 if school_holiday_status == "Yes" else 0
        promo2 = 1 if promo2_status == "Yes" else 0

        # Holiday mapping
        state_holiday = holiday_mapping[holiday_type]

        # Continuing promotion details
        if promo2 == 0:
            promo2_week = 0
            promo2_year = 0

        # Date features
        year = prediction_date.year
        month = prediction_date.month
        day = prediction_date.day
        day_of_week = prediction_date.weekday() + 1

        # Input DataFrame
        input_data = pd.DataFrame([{
            "DayOfWeek": day_of_week,
            "Customers": customers,
            "Open": open_store,
            "Promo": promo,
            "StateHoliday": state_holiday,
            "SchoolHoliday": school_holiday,
            "StoreType": store_type_value,
            "Assortment": assortment_value,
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

        # Preprocessing
        processed_data = preprocessor.transform(input_data)

        # Model prediction
        prediction = model.predict(
            processed_data,
            verbose=0
        )[0][0]

        # Display result
        st.markdown(f"""
        <div class="result-box">
            <div class="result-label">
                Predicted Daily Sales
            </div>
            <div class="result-value">
                € {prediction:,.2f}
            </div>
        </div>
        """, unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")

