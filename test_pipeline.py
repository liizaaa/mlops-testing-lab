"""Автоматические тесты валидации и обнаружения дрейфа."""

import pandas as pd
import pandera as pa
import pytest
from scipy.stats import ks_2samp
from sklearn.datasets import load_iris

from data_validation import (
    FEATURES,
    validate_data,
    validate_with_great_expectations,
)


@pytest.fixture
def iris_features() -> pd.DataFrame:
    return load_iris(as_frame=True).frame[FEATURES].copy()


def test_valid_data_pandera(iris_features):
    validated = validate_data(iris_features)
    assert not validated.empty
    assert list(validated.columns) == FEATURES


def test_invalid_data_pandera(iris_features):
    invalid = iris_features.copy()
    invalid.loc[0, "sepal length (cm)"] = -5.0
    with pytest.raises(pa.errors.SchemaError):
        validate_data(invalid)


def test_great_expectations_checks(iris_features):
    assert validate_with_great_expectations(iris_features) is True


def test_data_drift_detection_no_drift(iris_features):
    """Проверяем, что две непересекающиеся выборки из Iris не показывают значимого дрейфа."""
    reference = iris_features.sample(75, random_state=42)
    current = iris_features.drop(reference.index).copy()

    for column in FEATURES:
        p_value = ks_2samp(reference[column], current[column]).pvalue
        assert p_value > 0.01, f"Неожиданный дрейф в колонке {column}"


def test_simulated_drift_is_detected(iris_features):
    """Искусственно изменяем один признак и проверяем обнаружение дрейфа."""
    reference = iris_features.sample(75, random_state=42)
    current = iris_features.drop(reference.index).copy()
    current["petal length (cm)"] = current["petal length (cm)"] * 3.0

    p_value = ks_2samp(
        reference["petal length (cm)"],
        current["petal length (cm)"],
    ).pvalue
    assert p_value < 0.05
