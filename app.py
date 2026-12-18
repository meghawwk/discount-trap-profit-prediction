
import streamlit as st
import pandas as pd
import joblib

# Load trained models
classification_model = joblib.load(
    "models/random_forest_classification.pkl"
)

regression_model = joblib.load(
    "models/random_forest_regression_small.pkl"
)

# Page configuration
st.set_page_config(
    page_title="The Discount Trap",
    page_icon="📊",
    layout="centered"
)

# Application title
st.title("The Discount Trap")
st.subheader("Retail Profit and Loss Prediction")

st.write(
    "Enter retail order details to predict potential "
    "losses and estimate the profit or loss amount."
)

st.divider()

# User inputs
st.header("Enter Order Details")

discount = st.slider(
    "Discount",
    0.0, 0.8, 0.2, 0.01
)

quantity = st.number_input(
    "Quantity",
    min_value=1,
    max_value=100,
    value=2
)

sales = st.number_input(
    "Sales Amount ($)",
    min_value=0.0,
    value=200.0
)

ship_mode = st.selectbox(
    "Ship Mode",
    ["Standard Class", "Second Class",
     "First Class", "Same Day"]
)

segment = st.selectbox(
    "Segment",
    ["Consumer", "Corporate", "Home Office"]
)

region = st.selectbox(
    "Region",
    ["West", "East", "Central", "South"]
)

category = st.selectbox(
    "Category",
    ["Furniture", "Office Supplies", "Technology"]
)

subcategory_options = {
    "Furniture": [
        "Bookcases", "Chairs", "Furnishings", "Tables"
    ],
    "Office Supplies": [
        "Appliances", "Art", "Binders", "Envelopes",
        "Fasteners", "Labels", "Paper", "Storage", "Supplies"
    ],
    "Technology": [
        "Accessories", "Copiers", "Machines", "Phones"
    ]
}

subcategory = st.selectbox(
    "Sub-Category",
    subcategory_options[category]
)

order_month = st.selectbox(
    "Order Month",
    list(range(1, 13))
)

st.divider()

# Prediction
if st.button("Predict Profit / Loss", use_container_width=True):

    input_data = pd.DataFrame([{
        "Discount": discount,
        "Quantity": quantity,
        "Sales": sales,
        "Ship Mode": ship_mode,
        "Segment": segment,
        "Region": region,
        "Category": category,
        "Sub-Category": subcategory,
        "Order Month": order_month
    }])

    # Classification prediction
    loss_prediction = classification_model.predict(
        input_data
    )[0]

    # Regression prediction
    profit_prediction = regression_model.predict(
        input_data
    )[0]

    st.header("Prediction Results")

    if loss_prediction == 1:
        st.error("Potential Loss")
    else:
        st.success("Potentially Profitable")

    st.metric(
        "Estimated Profit / Loss",
        f"-${abs(profit_prediction):,.2f}"
        if profit_prediction < 0
        else f"${profit_prediction:,.2f}"
    )

    st.caption(
        "Predictions are estimates based on historical data "
        "and trained machine learning models."
    )
