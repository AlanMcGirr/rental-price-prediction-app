import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "rental_price_prediction_model_v1_0.joblib"
METRICS_PATH = APP_DIR / "metrics.json"

# Category values exactly as they appear in the training data
ROOM_TYPES = ["Entire home/apt", "Private room", "Shared room"]
CANCELLATION_POLICIES = ["strict", "flexible", "moderate"]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def load_test_rmse():
    """Test RMSE on the log scale, written when the model was serialised.
    Returns None if metrics.json is missing."""
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH) as f:
        return float(json.load(f)["test_rmse_log"])


def build_input_row(room_type, accommodates, bathrooms, cancellation_policy,
                    cleaning_fee, instant_bookable, review_scores_rating,
                    bedrooms, beds):
    """Build the one-row DataFrame the model pipeline expects.

    Every value is cast explicitly to the type and spelling used in training.
    The encoder ignores unknown categories without an error, so a wrong type
    here would make an input silently stop affecting the price. Wrong types
    are therefore rejected rather than passed through.
    """
    if room_type not in ROOM_TYPES:
        raise ValueError(f"Unknown room_type: {room_type!r}")
    if cancellation_policy not in CANCELLATION_POLICIES:
        raise ValueError(f"Unknown cancellation_policy: {cancellation_policy!r}")
    if not isinstance(cleaning_fee, (bool, np.bool_)):
        raise TypeError("cleaning_fee must be a boolean, not " + type(cleaning_fee).__name__)
    if not isinstance(instant_bookable, (bool, np.bool_)):
        raise TypeError("instant_bookable must be a boolean, not " + type(instant_bookable).__name__)

    row = pd.DataFrame([{
        'room_type': str(room_type),
        'accommodates': float(accommodates),
        'bathrooms': float(bathrooms),
        'cancellation_policy': str(cancellation_policy),
        'cleaning_fee': bool(cleaning_fee),                 # training values: True / False
        'instant_bookable': 't' if instant_bookable else 'f',  # training values: 't' / 'f'
        'review_scores_rating': float(review_scores_rating),
        'bedrooms': float(bedrooms),
        'beds': float(beds),
    }])
    # The training column held Python booleans in an object column
    row['cleaning_fee'] = row['cleaning_fee'].astype(object)
    return row


def predict_price(model, input_data, rmse_log=None):
    """Return (price, low, high) in dollars. The model predicts log price.
    low and high are exp(pred - rmse) and exp(pred + rmse), or None if no
    RMSE is available."""
    pred = float(model.predict(input_data)[0])
    price = float(np.exp(pred))
    if rmse_log is None:
        return price, None, None
    return price, float(np.exp(pred - rmse_log)), float(np.exp(pred + rmse_log))


def main():
    model = load_model()
    rmse_log = load_test_rmse()

    st.title("Airbnb Rental Price Prediction App")
    st.write("This tool predicts the price of an Airbnb listing based on the property details.")

    st.subheader("Enter the listing details:")

    # Collect user input
    room_type = st.selectbox("Room Type", ROOM_TYPES)
    accommodates = st.number_input("Accommodates (Number of guests)", min_value=1, step=1, value=2)
    bathrooms = st.number_input("Bathrooms", min_value=0.0, step=0.5, value=2.0, format="%.1f")
    cancellation_policy = st.selectbox("Cancellation Policy (kind of cancellation policy)", CANCELLATION_POLICIES)
    cleaning_fee = st.selectbox("Cleaning Fee Charged?", ["True", "False"])
    instant_bookable = st.selectbox("Instantly Bookable?", ["False", "True"])
    review_scores_rating = st.number_input("Review Score Rating", min_value=0.0, max_value=100.0, step=1.0, value=90.0)
    bedrooms = st.number_input("Bedrooms", min_value=0, step=1, value=1)
    beds = st.number_input("Beds", min_value=0, step=1, value=1)

    # Convert user input into a DataFrame with explicit casts
    input_data = build_input_row(
        room_type=room_type,
        accommodates=accommodates,
        bathrooms=bathrooms,
        cancellation_policy=cancellation_policy,
        cleaning_fee=cleaning_fee == "True",
        instant_bookable=instant_bookable == "True",
        review_scores_rating=review_scores_rating,
        bedrooms=bedrooms,
        beds=beds,
    )

    # Predict button
    # Dollar signs are escaped so Streamlit does not read them as LaTeX
    if st.button("Predict"):
        price, low, high = predict_price(model, input_data, rmse_log)
        st.write(f"The predicted price of the rental property is \\${round(price):,}.")
        if low is None:
            st.warning("metrics.json was not found, so no typical range can be shown.")
        else:
            st.write(f"Typical range: \\${round(low):,} to \\${round(high):,}.")
            st.caption(
                "The typical range is the prediction plus or minus one test RMSE "
                "on the log scale. Actual prices often fall outside it."
            )


if __name__ == "__main__":
    main()
