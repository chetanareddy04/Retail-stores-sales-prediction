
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
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F7F6;
}

/* Page spacing */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

/* Hero section */
.header-box {
    background:
        linear-gradient(
            90deg,
            rgba(8, 25, 40, 0.88),
            rgba(8, 35, 42, 0.55)
        ),
        url("https://images.unsplash.com/photo-1542838132-92c53300491e?auto=format&fit=crop&w=1800&q=85");

    background-size: cover;
    background-position: center 48%;
    background-repeat: no-repeat;

    min-height: 190px;
    height: auto;
    padding: 32px 38px;
    box-sizing: border-box;
    overflow: visible;

    border-radius: 16px;
    text-align: left;
    margin-bottom: 28px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.12);
}

/* Main title - WHITE */
.header-box h1 {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-size: 38px !important;
    font-weight: 800 !important;
    line-height: 1.3 !important;
    margin-bottom: 12px;
    text-shadow: 0 2px 7px rgba(0,0,0,0.85);
}

/* Subtitle - WHITE */
.header-box p {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    line-height: 1.7 !important;
    max-width: 700px;
    margin-bottom: 0;
    text-shadow: 0 2px 6px rgba(0,0,0,0.85);
}

/* Headings */
h2, h3, h4 {
    color: #173B4D !important;
    font-weight: 700 !important;
}

/* Form styling */
[data-testid="stForm"] {
    background-color: white;
    padding: 28px;
    border-radius: 16px;
    border: 1px solid #E0E9E7;
    box-shadow: 0 5px 18px rgba(0,0,0,0.05);
}

/* Input labels */
[data-testid="stWidgetLabel"] p {
    color: #294653;
    font-weight: 600;
    font-size: 14px;
}

/* Input fields */
.stSelectbox, .stNumberInput, .stDateInput {
    margin-bottom: 10px;
}

/* Submit button */
.stFormSubmitButton button {
    background: linear-gradient(90deg, #176B68, #249B89);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 12px 25px;
    font-size: 16px;
    font-weight: 700;
    width: 100%;
    transition: 0.3s;
}

.stFormSubmitButton button:hover {
    background: #125451;
    color: white;
}

/* Prediction result */
.result-box {
    background: linear-gradient(120deg, #E2F4EF, #F1FAF7);
    border: 1px solid #B8DED3;
    border-left: 6px solid #168477;
    padding: 25px;
    border-radius: 13px;
    margin-top: 25px;
    text-align: center;
}

.result-label {
    color: #37665E;
    font-size: 16px;
    font-weight: 600;
    margin-bottom: 8px;
}

.result-value {
    color: #116B5F;
    font-size: 36px;
    font-weight: 800;
}

/* Footer */
.footer {
    text-align: center;
    color: #71858A;
    font-size: 13px;
    margin-top: 45px;
    padding: 15px;
    border-top: 1px solid #DCE6E3;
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
# MAPPING DICTIONARIES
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


# --------------------------------------------------
# INPUT FORM
# --------------------------------------------------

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

        open_store = st.selectbox(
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

    st.markdown("---")
    st.markdown("#### Promotions & Holidays")

    col3, col4 = st.columns(2)

    with col3:

        promo = st.selectbox(
            "Is a Promotion Active?",
            ["Yes", "No"]
        )

        state_holiday = st.selectbox(
            "Holiday Type",
            list(holiday_mapping.keys())
        )

        school_holiday = st.selectbox(
            "Is It a School Holiday?",
            ["Yes", "No"]
        )

    with col4:

        promo2 = st.selectbox(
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

    st.markdown("---")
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

    submit = st.form_submit_button("Predict Daily Sales")


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submit:

    try:

        # Mapping values

        store_type = store_type_mapping[store_type]
        assortment = assortment_mapping[assortment]
        state_holiday = holiday_mapping[state_holiday]

        # Binary values

        open_store = 1 if open_store == "Open" else 0
        promo = 1 if promo == "Yes" else 0
        school_holiday = 1 if school_holiday == "Yes" else 0
        promo2 = 1 if promo2 == "Yes" else 0

        # Continuing promotion handling

        if promo2 == 0:
            promo2_week = 0
            promo2_year = 0

        # Date values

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

        # Preprocessing

        processed_data = preprocessor.transform(input_data)

        # ANN Prediction

        prediction = model.predict(
            processed_data,
            verbose=0
        )[0][0]

        # Display Result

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
# LOAD MODEL AND PREPROCESSOR
# --------------------------------------------------

@st.cache_resource
def load_artifacts():
    model = load_model("Retail_sales_model.keras")
    preprocessor = joblib.load("Retail_sales_model_preprocessor")
    return model, preprocessor


model, preprocessor = load_artifacts()


# --------------------------------------------------
# MAPPING DICTIONARIES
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


# --------------------------------------------------
# INPUT FORM
# --------------------------------------------------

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

        open_store = st.selectbox(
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

    st.markdown("---")
    st.markdown("#### Promotions & Holidays")

    col3, col4 = st.columns(2)

    with col3:

        promo = st.selectbox(
            "Is a Promotion Active?",
            ["Yes", "No"]
        )

        state_holiday = st.selectbox(
            "Holiday Type",
            list(holiday_mapping.keys())
        )

        school_holiday = st.selectbox(
            "Is It a School Holiday?",
            ["Yes", "No"]
        )

    with col4:

        promo2 = st.selectbox(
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

    st.markdown("---")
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

    submit = st.form_submit_button("Predict Daily Sales")


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submit:

    try:

        # Mapping values

        store_type = store_type_mapping[store_type]
        assortment = assortment_mapping[assortment]
        state_holiday = holiday_mapping[state_holiday]

        # Binary values

        open_store = 1 if open_store == "Open" else 0
        promo = 1 if promo == "Yes" else 0
        school_holiday = 1 if school_holiday == "Yes" else 0
        promo2 = 1 if promo2 == "Yes" else 0

        # Continuing promotion handling

        if promo2 == 0:
            promo2_week = 0
            promo2_year = 0

        # Date values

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

        # Preprocessing

        processed_data = preprocessor.transform(input_data)

        # ANN Prediction

        prediction = model.predict(
            processed_data,
            verbose=0
        )[0][0]

        # Display Result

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


