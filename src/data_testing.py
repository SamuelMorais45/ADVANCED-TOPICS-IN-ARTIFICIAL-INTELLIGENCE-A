import os
import sys

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import pandas as pd
import pytest

from data_cleaning import remove_duplicates, handle_missing_values, encode_target
from split_data import split_features_target, split_train_test


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "fixed_acidity":  [7.0, 7.0, 8.5, np.nan, 9.1],
        "residual_sugar": [1.9, 1.9, 2.3, 3.1,    1.5],
        "alcohol":        [9.4, 9.4, 11.0, 10.5,  12.0],
        "density":        [0.998, 0.998, 0.995, 0.996, 0.990],
        "quality_label":  ["low", "low", "medium", "high", "high"],
    })


class TestRemoveDuplicates:
    def test_removes_exact_duplicates(self, sample_df):
        result = remove_duplicates(sample_df)
        assert len(result) == 4, "Expected 1 duplicate row to be dropped."

    def test_no_duplicates_unchanged(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = remove_duplicates(df)
        assert len(result) == 3

    def test_index_reset(self, sample_df):
        result = remove_duplicates(sample_df)
        assert list(result.index) == list(range(len(result)))


class TestHandleMissingValues:
    def test_imputes_numeric_nan(self, sample_df):
        result = handle_missing_values(sample_df, strategy="mean")
        assert result["fixed_acidity"].isnull().sum() == 0

    def test_drops_high_missing_column(self):
        df = pd.DataFrame({
            "good": [1, 2, 3, 4],
            "bad":  [np.nan, np.nan, np.nan, 1],
        })
        result = handle_missing_values(df, threshold=0.5)
        assert "bad" not in result.columns

    def test_returns_copy(self, sample_df):
        result = handle_missing_values(sample_df)
        assert result is not sample_df

class TestEncodeTarget:
    def test_encoding_values(self, sample_df):
        df, enc = encode_target(sample_df, "quality_label")
        assert set(df["quality_label"].unique()) == {0, 1, 2}

    def test_encoder_classes(self, sample_df):
        _, enc = encode_target(sample_df, "quality_label")
        assert list(enc.classes_) == ["low", "medium", "high"]


class TestSplitData:
    def test_split_features_target_shapes(self, sample_df):
        df, _ = encode_target(sample_df.dropna(), "quality_label")
        X, y = split_features_target(
            df,
            ["fixed_acidity", "residual_sugar", "alcohol", "density"],
            "quality_label",
        )
        assert X.shape[1] == 4
        assert len(y) == len(df)

    def test_missing_feature_raises(self, sample_df):
        with pytest.raises(ValueError, match="not found"):
            split_features_target(sample_df, ["nonexistent_col"], "quality_label")

    def test_train_test_sizes(self, sample_df):
        df = pd.concat([sample_df.dropna()] * 20, ignore_index=True)
        df, _ = encode_target(df, "quality_label")
        X, y = split_features_target(
            df,
            ["fixed_acidity", "residual_sugar", "alcohol", "density"],
            "quality_label",
        )
        X_train, X_test, y_train, y_test = split_train_test(X, y, test_size=0.2)
        total = len(X_train) + len(X_test)
        assert total == len(df)
        assert abs(len(X_test) / total - 0.2) < 0.05
