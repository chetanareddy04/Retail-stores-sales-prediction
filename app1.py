
from tensorflow.keras.models import load_model
import streamlit as st
import pandas as pd
import joblib
from datetime import date

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Retail Store Daily Sales Prediction",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main application background */

.stApp {
    background: #F3F6F7;
}

.block-container {
    max-width: 1250px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

/* Remove unnecessary top space */

header[data-testid="stHeader"] {
    background: transparent;
}

/* Hero section with retail background */

.hero-section {
    position: relative;
    background-image:
        linear-gradient(
            90deg,
            rgba(10, 29, 48, 0.94) 0%,
            rgba(16, 42, 67, 0.83) 55%,
            rgba(16, 42, 67, 0.48) 100%
        ),
        url("https://images.unsplash.com/photo-1542838132-92c53300491e?auto=format&fit=crop&w=1800&q=85");

    background-size: cover;
    background-position: center;
    min-height: 270px;
    border-radius: 18px;
    padding: 42px 45px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    margin-bottom: 32px;
    box-shadow: 0 8px 24px rgba(16, 42, 67, 0.13);
}

.hero-label {
    color: #A7DCCF;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 14px;
}


st.markdown("""
<div class="hero-label">
    RETAIL ANALYTICS AND FORECASTING
</div>

<div class="hero-title">
    Retail Store Daily<br>
    Sales Prediction
</div>

<div class="hero-description">
    An Artificial Neural Network based forecasting
    application designed to estimate daily retail sales
    and support smarter business planning and
    operational decision-making.
</div>
""", unsafe_allow_html=True)

/* Section headings */

.section-heading {
    color: #163A45;
    font-size: 23px;
    font-weight: 750;
    margin-bottom: 5px;
}

.section-description {
    color: #6B7C85;
    font-size: 14px;
    margin-bottom: 20px;
}

/* Form styling */

[data-testid="stForm"] {
    background: #FFFFFF;
    padding: 28px;
    border-radius: 15px;
    border: 1px solid #E0E8EA;
    box-shadow: 0 4px 16px rgba(16, 42, 67, 0.045);
}

.form-heading {
    color: #176B68;
    font-size: 17px;
    font-weight: 750;
    padding-bottom: 10px;
    margin-bottom: 15px;
    border-bottom: 2px solid #E7F1EF;
}

.stSelectbox label,
.stNumberInput label,
.stDateInput label {
    color: #294653 !important;
    font-size: 13px !important;
    font-weight: 650 !important;
}

.stSelectbox div[data-baseweb="select"],
.stNumberInput input {
    border-radius: 8px;
}

.stFormSubmitButton button {
    background: linear-gradient(100deg, #176B68, #229C85);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 13px 25px;
    min-height: 48px;
    font-size: 16px;
    font-weight: 700;
    width: 100%;
    transition: 0.2s ease;
}

.stFormSubmitButton button:hover {
    background: linear-gradient(100deg, #105552, #167D78);
    color: white;
    border: none;
}

/* Input captions */

[data-testid="stCaptionContainer"] {
    color: #71838A;
}

/* Prediction result */

.result-container {
    background: linear-gradient(
        120deg,
        #102A43,
        #176B68
    );
    padding: 32px;
    border-radius: 16px;
    margin-top: 28px;
    text-align: center;
    box-shadow: 0 8px 24px rgba(16, 42, 67, 0.13);
}

.result-eyebrow {
    color: #B4E4D8;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.result-heading {
    color: #FFFFFF;
    font-size: 19px;
    font-weight: 600;
    margin-top: 12px;
}

.result-value {
    color: #FFFFFF;
    font-size: 43px;
    font-weight: 800;
    margin: 10px 0;
}

.result-description {
    color: #D6E9E5;
    font-size: 13px;
}

/* Prediction details */

.detail-card {
    background: #FFFFFF;
    border: 1px solid #DFE9E8;
    border-radius: 11px;
    padding: 17px;
    text-align: center;
    margin-top: 12px;
}

.detail-label {
    color: #73858A;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 6px;
}

.detail-value {
    color: #163A45;
    font-size: 16px;
    font-weight: 750;
}

/* Information panel */

.info-panel {
    background: #E8F2F0;
    border-left: 4px solid #238C79;
    padding: 16px 20px;
    border-radius: 8px;
    margin-top: 22px;
}

.info-title {
    color: #176B68;
    font-size: 14px;
    font-weight: 750;
    margin-bottom: 5px;
}

.info-text {
    color: #526C70;
    font-size: 13px;
    line-height: 1.6;
}

/* Footer */

.footer {
    border-top: 1px solid #DCE5E7;
    text-align: center;
    color: #77878C;
    font-size: 12px;
    padding: 22px 0 5px 0;
    margin-top: 40px;
}

/* Responsive adjustments */

@media (max-width: 768px) {
    .hero-section {
        padding: 28px 22px;
        min-height: 230px;
    }

    .hero-title {
        font-size: 27px;
    }

    .hero-description {
        font-size: 14px;
    }

    [data-testid="stForm"] {
        padding: 18px;
    }

    .result-value {
        font-size: 34px;
    }
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MODEL AND PREPROCESSOR
# --------------------------------------------------

@st.cache_resource
def load_artifacts():

    model = load_model("Retail_sales_model.keras")

    preprocessor = joblib.load(
        "Retail_sales_model_preprocessor"
    )

    return model, preprocessor


model, preprocessor = load_artifacts()


# --------------------------------------------------
# INPUT MAPPINGS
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


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero-section">

    <div class="hero-label">
        RETAIL ANALYTICS AND FORECASTING
    </div>

    <div class="hero-title">
        Retail Store Daily<br>
        Sales Prediction
    </div>

    <div class="hero-description">
        An Artificial Neural Network based forecasting
        application designed to estimate daily retail sales
        and support smarter business planning and
        operational decision-making.
    </div>

</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# APPLICATION INTRODUCTION
# --------------------------------------------------

st.markdown("""
<div class="section-heading">
    Sales Forecasting Dashboard
</div>

<div class="section-description">
    Enter the store details and business conditions
    to generate an estimated daily sales prediction.
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# INPUT FORM
# --------------------------------------------------

with st.form("sales_form"):

    col1, col2 = st.columns(2, gap="large")

    # --------------------------------------------------
    # STORE AND CUSTOMER INFORMATION
    # --------------------------------------------------

    with col1:

        st.markdown("""
        <div class="form-heading">
            Store & Customer Information
        </div>
        """, unsafe_allow_html=True)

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

        st.markdown("""
        <div class="form-heading">
            Promotions & Holiday Information
        </div>
        """, unsafe_allow_html=True)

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

    st.markdown("""
    <div class="form-heading">
        Forecast Date
    </div>
    """, unsafe_allow_html=True)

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
        "Generate Sales Prediction",
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submitted:

    # Convert user-friendly selections
    # into original model input values

    store_type = store_type_mapping[store_type_label]

    assortment = assortment_mapping[assortment_label]

    state_holiday = holiday_mapping[state_holiday_label]

    open_store = 1 if open_status == "Open" else 0

    promo = 1 if promo_status == "Yes" else 0

    school_holiday = (
        1 if school_holiday_status == "Yes" else 0
    )

    promo2 = 1 if promo2_status == "Yes" else 0

    # Set continuing promotion details to zero
    # when the store is not participating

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

        # Preprocess using the existing fitted preprocessor

        processed_data = preprocessor.transform(input_data)

        # Predict using the existing ANN

        prediction = model.predict(
            processed_data,
            verbose=0
        )[0][0]

        # --------------------------------------------------
        # DISPLAY PREDICTION RESULT
        # --------------------------------------------------

        st.markdown(f"""
        <div class="result-container">

            <div class="result-eyebrow">
                ANN FORECASTING RESULT
            </div>

            <div class="result-heading">
                Predicted Daily Sales
            </div>

            <div class="result-value">
                {prediction:,.2f}
            </div>

            <div class="result-description">
                Estimated sales based on the selected
                store characteristics and business conditions.
            </div>

        </div>
        """, unsafe_allow_html=True)

        # --------------------------------------------------
        # PREDICTION DETAILS
        # --------------------------------------------------

        st.markdown("")

        st.markdown("""
        <div class="section-heading">
            Forecast Details
        </div>
        """, unsafe_allow_html=True)

        detail1, detail2, detail3 = st.columns(3)

        with detail1:

            st.markdown(f"""
            <div class="detail-card">

                <div class="detail-label">
                    Forecast Date
                </div>

                <div class="detail-value">
                    {prediction_date.strftime("%d %b %Y")}
                </div>

            </div>
            """, unsafe_allow_html=True)

        with detail2:

            st.markdown(f"""
            <div class="detail-card">

                <div class="detail-label">
                    Store Type
                </div>

                <div class="detail-value">
                    {store_type_label}
                </div>

            </div>
            """, unsafe_allow_html=True)

        with detail3:

            st.markdown(f"""
            <div class="detail-card">

                <div class="detail-label">
                    Expected Customers
                </div>

                <div class="detail-value">
                    {customers:,}
                </div>

            </div>
            """, unsafe_allow_html=True)

        # --------------------------------------------------
        # MODEL INFORMATION
        # --------------------------------------------------

        st.markdown("""
        <div class="info-panel">

            <div class="info-title">
                About This Forecast
            </div>

            <div class="info-text">
                This estimate is generated using a trained
                Artificial Neural Network model. The model
                processes store characteristics, customer
                information, promotional activities and
                date-related features to predict daily sales.
            </div>

        </div>
        """, unsafe_allow_html=True)

    except Exception as e:

        st.error(f"Prediction failed: {e}")

