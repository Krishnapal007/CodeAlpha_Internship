
import json
import joblib
import streamlit as st
import pandas as pd
import car_utils as cu

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# -------------------------------
# CUSTOM CSS
# -------------------------------

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.title {
    font-size: 36px;
    font-weight: 800;
    color: #172554;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    height: 48px;
    width: 100%;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# LOAD MODEL AND METADATA
# -------------------------------

@st.cache_resource
def load_model():
    return joblib.load(cu.MODEL_PATH)

@st.cache_data
def load_metadata():
    with open(cu.INFO_PATH, "r") as f:
        return json.load(f)

try:
    model = load_model()
    info = load_metadata()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.info("Please run: python train_model.py")
    st.stop()

# -------------------------------
# LOAD DATASET
# -------------------------------

try:
    df, report = cu.load_clean()
except Exception as e:
    st.error(f"Dataset loading failed: {e}")
    st.stop()

reference_year = int(info.get(
    "reference_year",
    report["reference_year"]
))

# -------------------------------
# HEADER
# -------------------------------

st.markdown(
    '<div class="title">🚗 Car Price Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Based Used Car Price Estimator'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# -------------------------------
# DASHBOARD METRICS
# -------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Dataset Records",
        len(df)
    )

with col2:
    st.metric(
        "Machine Learning Model",
        "Linear Regression"
    )

with col3:
    st.metric(
        "Reference Year",
        reference_year
    )

st.divider()

# -------------------------------
# PREDICTION SECTION
# -------------------------------

st.subheader("Enter Car Details")

left, right = st.columns(2)

with left:

    car_name = st.selectbox(
        "Select Car",
        sorted(df["car_name"].dropna().unique())
    )

    year = st.selectbox(
        "Manufacturing Year",
        sorted(
            df["year"].dropna().astype(int).unique(),
            reverse=True
        )
    )

    present_price = st.number_input(
        "Present Price (Lakhs)",
        min_value=0.1,
        max_value=float(
            df["present_price"].max() * 1.5
        ),
        value=float(
            df["present_price"].median()
        ),
        step=0.1
    )

    driven_kms = st.number_input(
        "Kilometers Driven",
        min_value=0,
        max_value=int(
            df["driven_kms"].max() * 1.5
        ),
        value=10000,
        step=1000
    )

with right:

    fuel_type = st.selectbox(
        "Fuel Type",
        sorted(df["fuel_type"].dropna().unique())
    )

    selling_type = st.selectbox(
        "Selling Type",
        sorted(df["selling_type"].dropna().unique())
    )

    transmission = st.selectbox(
        "Transmission",
        sorted(df["transmission"].dropna().unique())
    )

    owner = st.selectbox(
        "Previous Owners",
        sorted(df["owner"].dropna().unique().astype(int))
    )

st.divider()

# -------------------------------
# PREDICTION BUTTON
# -------------------------------

if st.button("🔍 Predict Car Selling Price"):

    if year > reference_year:
        st.error("Invalid manufacturing year.")
        st.stop()

    input_data = cu.build_input_row(
        car_name=car_name,
        year=int(year),
        present_price=float(present_price),
        driven_kms=int(driven_kms),
        fuel_type=fuel_type,
        selling_type=selling_type,
        transmission=transmission,
        owner=owner,
        reference_year=reference_year
    )

    try:
        prediction = float(model.predict(input_data)[0])

        prediction = max(0, prediction)

        st.success("Car Price Prediction Completed!")

        st.markdown("### Estimated Selling Price")

        st.markdown(
            f"""
            <div style="
                background: linear-gradient(135deg,#1d4ed8,#2563eb);
                padding:30px;
                border-radius:15px;
                text-align:center;
                color:white;
            ">
                <h2>Estimated Car Value</h2>
                <h1 style="font-size:42px;">
                    {cu.format_inr(prediction * 100000)}
                </h1>
                <p>Predicted price based on your car details</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption(
            "Note: This is an estimated value, "
            "not a guaranteed market selling price."
        )

        with st.expander("View Submitted Car Details"):
            st.dataframe(
                input_data,
                use_container_width=True
            )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# -------------------------------
# DATASET PREVIEW
# -------------------------------

st.divider()

with st.expander("View Dataset Preview"):

    st.dataframe(
        df,
        use_container_width=True
    )

# -------------------------------
# FOOTER
# -------------------------------

st.divider()

st.markdown(
    """
    <center>
    <p>
    Car Price Prediction | CodeAlpha Internship
    <br>
    Built using Python, Pandas, Scikit-learn and Streamlit
    </p>
    </center>
    """,
    unsafe_allow_html=True
)
