"""Serving checks for app.py.

The model pipeline one-hot encodes its categorical inputs and ignores values
it has not seen. An input sent in the wrong type or spelling is therefore
dropped without an error and stops affecting the price. These tests change one
input at a time and fail if the prediction does not move.

Run from this folder:  python3 -m pytest
"""
import joblib
import numpy as np
import pytest

import app

# Baseline listing, as the arguments app.main() passes to build_input_row
BASELINE = {
    "room_type": "Entire home/apt",
    "accommodates": 2,
    "bathrooms": 1.0,
    "cancellation_policy": "strict",
    "cleaning_fee": True,
    "instant_bookable": False,
    "review_scores_rating": 90.0,
    "bedrooms": 1,
    "beds": 1,
}

# One alternative value per input. Each test changes only that input.
ALTERNATIVES = {
    "room_type": "Private room",
    "accommodates": 6,
    "bathrooms": 2.5,
    "cancellation_policy": "flexible",
    "cleaning_fee": False,
    "instant_bookable": True,
    "review_scores_rating": 60.0,
    "bedrooms": 3,
    "beds": 4,
}


@pytest.fixture(scope="module")
def model():
    return joblib.load(app.MODEL_PATH)


def predict(model, **overrides):
    row = app.build_input_row(**{**BASELINE, **overrides})
    return float(model.predict(row)[0])


def test_every_input_is_covered():
    assert set(ALTERNATIVES) == set(BASELINE)
    assert len(BASELINE) == 9


@pytest.mark.parametrize("name", list(ALTERNATIVES))
def test_input_changes_prediction(model, name):
    base = predict(model)
    changed = predict(model, **{name: ALTERNATIVES[name]})
    assert not np.isclose(changed, base, rtol=0.0, atol=1e-9), (
        f"Changing {name} from {BASELINE[name]!r} to {ALTERNATIVES[name]!r} "
        f"does not change the prediction. The model is ignoring this input."
    )


def test_cleaning_fee_is_sent_as_a_boolean():
    row = app.build_input_row(**BASELINE)
    assert row.loc[0, "cleaning_fee"] is True


def test_string_cleaning_fee_is_rejected():
    # The original defect: the strings "True"/"False" were ignored by the encoder
    with pytest.raises(TypeError):
        app.build_input_row(**{**BASELINE, "cleaning_fee": "True"})


def test_instant_bookable_uses_training_values():
    assert app.build_input_row(**BASELINE).loc[0, "instant_bookable"] == "f"
    row = app.build_input_row(**{**BASELINE, "instant_bookable": True})
    assert row.loc[0, "instant_bookable"] == "t"


def test_unknown_categories_are_rejected():
    with pytest.raises(ValueError):
        app.build_input_row(**{**BASELINE, "room_type": "Castle"})
    with pytest.raises(ValueError):
        app.build_input_row(**{**BASELINE, "cancellation_policy": "Strict"})


def test_numeric_inputs_are_floats_and_keep_half_bathrooms():
    row = app.build_input_row(**{**BASELINE, "bathrooms": 1.5})
    for col in ["accommodates", "bathrooms", "review_scores_rating", "bedrooms", "beds"]:
        assert isinstance(row.loc[0, col], float), col
    assert row.loc[0, "bathrooms"] == 1.5


def test_range_brackets_the_point_prediction(model):
    rmse = app.load_test_rmse()
    assert rmse is not None and rmse > 0
    price, low, high = app.predict_price(model, app.build_input_row(**BASELINE), rmse)
    assert low < price < high


def test_app_runs_and_shows_typical_range():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(app.APP_DIR / "app.py"), default_timeout=60).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    shown = " ".join(m.value for m in at.markdown)
    assert "predicted price" in shown
    assert "Typical range" in shown
