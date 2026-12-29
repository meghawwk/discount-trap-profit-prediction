
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import keras


# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="The Discount Trap",
    page_icon="📊",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent


# --------------------------------------------------
# 2. Load Trained Models
# --------------------------------------------------

@st.cache_resource
def load_models():

    models_dir = BASE_DIR / "models"
    dl_dir = BASE_DIR / "dl_models"

    # Machine Learning models
    classification_model = joblib.load(
        models_dir / "random_forest_classification.pkl"
    )

    regression_model = joblib.load(
        models_dir / "random_forest_regression_small.pkl"
    )

    # Deep Learning preprocessing
    dl_preprocessor = joblib.load(
        dl_dir / "dl_preprocessor.pkl"
    )

    # Deep Learning models
    mlp_classifier = keras.models.load_model(
        dl_dir / "mlp_classifier.keras"
    )

    mlp_regressor = keras.models.load_model(
        dl_dir / "mlp_regressor.keras"
    )

    autoencoder = keras.models.load_model(
        dl_dir / "retail_autoencoder.keras"
    )

    anomaly_threshold = float(
        joblib.load(dl_dir / "anomaly_threshold.pkl")
    )

    return (
        classification_model,
        regression_model,
        dl_preprocessor,
        mlp_classifier,
        mlp_regressor,
        autoencoder,
        anomaly_threshold
    )


# --------------------------------------------------
# 3. Application Title
# --------------------------------------------------

st.title("The Discount Trap")

st.subheader("Retail Profit and Loss Prediction")

st.write(
    "Explore potential order losses, estimate profit, and identify "
    "unusual transaction patterns using Machine Learning and "
    "Deep Learning models."
)

st.divider()


# --------------------------------------------------
# 4. Load Models Safely
# --------------------------------------------------

try:

    (
        classification_model,
        regression_model,
        dl_preprocessor,
        mlp_classifier,
        mlp_regressor,
        autoencoder,
        anomaly_threshold
    ) = load_models()

except Exception as error:

    st.error(
        "The models could not be loaded. "
        "Check the model folders and library versions "
        "in requirements.txt."
    )

    st.exception(error)
    st.stop()


# --------------------------------------------------
# 5. User Input
# --------------------------------------------------

st.header("Enter Order Details")

discount = st.slider(
    "Discount",
    min_value=0.0,
    max_value=0.8,
    value=0.2,
    step=0.01
)

sales = st.number_input(
    "Sales Amount ($)",
    min_value=0.0,
    value=100.0,
    step=10.0
)

quantity = st.number_input(
    "Quantity",
    min_value=1,
    max_value=100,
    value=2
)

order_month = st.selectbox(
    "Order Month",
    list(range(1, 13))
)

ship_mode = st.selectbox(
    "Ship Mode",
    [
        "Standard Class",
        "Second Class",
        "First Class",
        "Same Day"
    ]
)

segment = st.selectbox(
    "Segment",
    ["Consumer", "Corporate", "Home Office"]
)

region = st.selectbox(
    "Region",
    ["Central", "East", "South", "West"]
)

category = st.selectbox(
    "Category",
    ["Furniture", "Office Supplies", "Technology"]
)

subcategory_options = {
    "Furniture": [
        "Bookcases",
        "Chairs",
        "Furnishings",
        "Tables"
    ],

    "Office Supplies": [
        "Appliances",
        "Art",
        "Binders",
        "Envelopes",
        "Fasteners",
        "Labels",
        "Paper",
        "Storage",
        "Supplies"
    ],

    "Technology": [
        "Accessories",
        "Copiers",
        "Machines",
        "Phones"
    ]
}

subcategory = st.selectbox(
    "Sub-Category",
    subcategory_options[category]
)

st.divider()


# --------------------------------------------------
# 6. Prepare Input Data
# --------------------------------------------------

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


# --------------------------------------------------
# 7. Run Predictions
# --------------------------------------------------

if st.button("Run Predictions", use_container_width=True):

    # ----------------------------------------------
    # Random Forest Predictions
    # ----------------------------------------------

    rf_loss_prediction = int(
        classification_model.predict(input_data)[0]
    )

    rf_profit_prediction = float(
        regression_model.predict(input_data)[0]
    )


    # ----------------------------------------------
    # Deep Learning Preprocessing
    # ----------------------------------------------

    X_dl = dl_preprocessor.transform(input_data)

    if hasattr(X_dl, "toarray"):
        X_dl = X_dl.toarray()

    X_dl = np.asarray(
        X_dl,
        dtype=np.float32
    )


    # ----------------------------------------------
    # MLP Classifier
    # ----------------------------------------------

    mlp_loss_probability = float(
        mlp_classifier.predict(
            X_dl,
            verbose=0
        ).ravel()[0]
    )

    mlp_loss_prediction = int(
        mlp_loss_probability >= 0.5
    )


    # ----------------------------------------------
    # MLP Regressor
    # ----------------------------------------------

    mlp_profit_prediction = float(
        mlp_regressor.predict(
            X_dl,
            verbose=0
        ).ravel()[0]
    )


    # ----------------------------------------------
    # Autoencoder Anomaly Detection
    # ----------------------------------------------

    reconstructed = autoencoder.predict(
        X_dl,
        verbose=0
    )

    reconstruction_error = float(
        np.mean(
            np.square(X_dl - reconstructed),
            axis=1
        )[0]
    )

    is_anomaly = (
        reconstruction_error > anomaly_threshold
    )


    # --------------------------------------------------
    # 8. Display Results
    # --------------------------------------------------

    st.header("Prediction Results")


    # ----------------------------------------------
    # Loss Classification
    # ----------------------------------------------

    st.subheader("1. Loss Classification")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Random Forest Classifier**")

        if rf_loss_prediction == 1:
            st.error("Potential Loss")
        else:
            st.success("Potentially Profitable")

    with col2:

        st.markdown("**MLP Classifier**")

        if mlp_loss_prediction == 1:
            st.error("Potential Loss")
        else:
            st.success("Potentially Profitable")

        st.metric(
            "MLP Loss Probability",
            f"{mlp_loss_probability:.1%}"
        )


    st.divider()


    # ----------------------------------------------
    # Profit Estimation
    # ----------------------------------------------

    st.subheader("2. Profit Estimation")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Random Forest Regressor**")

        st.metric(
            "Estimated Profit",
            f"${rf_profit_prediction:,.2f}"
        )

    with col2:

        st.markdown("**MLP Regressor**")

        st.metric(
            "Estimated Profit",
            f"${mlp_profit_prediction:,.2f}"
        )


    st.divider()


    # ----------------------------------------------
    # Anomaly Detection
    # ----------------------------------------------

    st.subheader("3. Autoencoder Anomaly Detection")

    st.metric(
        "Reconstruction Error",
        f"{reconstruction_error:.6f}"
    )

    st.caption(
        f"Anomaly Threshold: {anomaly_threshold:.6f}"
    )

    if is_anomaly:

        st.warning(
            "Unusual transaction pattern detected. "
            "This transaction may need further investigation."
        )

    else:

        st.success(
            "No unusual transaction pattern detected "
            "by the Autoencoder."
        )


    # ----------------------------------------------
    # Final Note
    # ----------------------------------------------

    st.divider()

    st.caption(
        "An anomaly flag indicates an unusual pattern, "
        "not necessarily a financial loss. "
        "Profit and loss predictions are estimates, "
        "not guaranteed outcomes."
    )
