# Airbnb Rental Price Prediction App

A Streamlit app that estimates the rental price of an Airbnb listing from nine
property details: room type, guests accommodated, bathrooms, bedrooms, beds,
cancellation policy, whether a cleaning fee is charged, whether the listing is
instantly bookable, and the review score.

The app shows a predicted price in whole dollars and a typical range around it.

## Model

- Tuned XGBoost regressor inside a scikit-learn pipeline (median imputation and
  scaling for numeric inputs, most-frequent imputation and one-hot encoding for
  categorical inputs).
- Target: log of the rental price. The app converts predictions back to dollars.
- Trained on 59,288 listings and tested on 14,823.
- Test R-squared: 0.550
- Test RMSE (log scale): 0.481
- Test MAE (log scale): 0.366

The typical range is exp(prediction - RMSE) to exp(prediction + RMSE). With this
RMSE it runs from about 38% below the predicted price to about 62% above it.

## How to run

```
pip install -r requirements.txt
python3 -m streamlit run app.py
```

The app opens on port 8501. In GitHub Codespaces the dev container installs the
requirements and forwards the port for you.

## Tests

```
python3 -m pytest
```

test_app_inputs.py changes each of the nine inputs in turn and fails if the
prediction does not move. It guards against inputs being sent in a type or
spelling the model does not recognise, which the encoder would ignore silently.

## Files

- app.py: the Streamlit app
- rental_price_prediction_model_v1_0.joblib: the trained pipeline
- metrics.json: test metrics written when the model was saved
- test_app_inputs.py: input checks
- requirements.txt: pinned dependencies
- .devcontainer/devcontainer.json: Codespaces setup (Python 3.12)

## Known limits

- The model explains about 55% of the variation in log price on unseen
  listings. Treat the output as a rough guide, not a quote.
- It uses nine inputs only. Location, season, amenities and demand are not in
  the data, and they matter.
- The typical range is plus or minus one test RMSE on the log scale. It is not
  a guaranteed or calibrated interval, and actual prices often fall outside it.
- The data gives the price for a fixed period without saying which period.
- The app accepts values beyond those seen in training (up to 16 guests, 8
  bathrooms, 10 bedrooms, 18 beds). A tree model does not extrapolate, so
  larger values give the same answer as the largest it has seen.
- The model file is a joblib pickle. Load it only with the pinned library
  versions in requirements.txt, and only from a source you trust.
