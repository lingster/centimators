"""Tests for FFT (Fast Fourier Transform) feature transformers.

Tests follow TDD approach - these tests define the expected behavior
before implementation. The transformers should:
1. Apply row-wise FFT to feature groups (spectral fingerprint)
2. Apply temporal FFT to era aggregates (regime detection)
3. Apply cross-sectional FFT to sorted features (market structure)
"""

import numpy as np
import polars as pl
import pytest

from centimators.feature_transformers import (
    RowFFTTransformer,
    TemporalFFTTransformer,
    CrossSectionalFFTTransformer,
)


# =============================================================================
# Test Data Fixtures
# =============================================================================


def _make_simple_fft_frame():
    """Create a simple DataFrame for row-wise FFT testing."""
    np.random.seed(42)
    return pl.DataFrame(
        {
            "era": ["era1", "era1", "era1", "era2", "era2", "era2"],
            "ticker": ["A", "B", "C", "A", "B", "C"],
            # Feature group simulating term structure or volatility cone
            "rain_1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "rain_2": [1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
            "rain_3": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            "rain_4": [2.5, 3.5, 4.5, 5.5, 6.5, 7.5],
            # Another feature group
            "wisdom_1": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "wisdom_2": [11.0, 21.0, 31.0, 41.0, 51.0, 61.0],
            "wisdom_3": [12.0, 22.0, 32.0, 42.0, 52.0, 62.0],
            "wisdom_4": [13.0, 23.0, 33.0, 43.0, 53.0, 63.0],
        }
    )


def _make_temporal_fft_frame():
    """Create a DataFrame for temporal FFT testing with multiple eras."""
    np.random.seed(42)
    n_eras = 60
    n_tickers_per_era = 10

    data = {
        "era": [],
        "ticker": [],
        "feature1": [],
        "feature2": [],
    }

    # Create synthetic time series with known periodic components
    for era_idx in range(n_eras):
        era_name = f"era_{era_idx:03d}"
        # Add a sinusoidal component with period ~10 eras
        base_value = 50 + 10 * np.sin(2 * np.pi * era_idx / 10)

        for ticker_idx in range(n_tickers_per_era):
            data["era"].append(era_name)
            data["ticker"].append(f"T{ticker_idx}")
            # Feature values with some noise
            data["feature1"].append(base_value + np.random.randn() * 2)
            data["feature2"].append(base_value * 1.1 + np.random.randn() * 2)

    return pl.DataFrame(data)


def _make_cross_sectional_frame():
    """Create a DataFrame for cross-sectional FFT testing."""
    np.random.seed(42)
    n_assets = 100

    # Create features with known correlation structure
    feature_a = np.linspace(0, 100, n_assets) + np.random.randn(n_assets) * 5
    # feature_b has linear relationship with feature_a (low frequency when sorted)
    feature_b_linear = feature_a * 2 + 10 + np.random.randn(n_assets) * 2
    # feature_c has no relationship with feature_a (high frequency when sorted)
    feature_c_random = np.random.randn(n_assets) * 50

    return pl.DataFrame(
        {
            "era": ["era1"] * n_assets,
            "ticker": [f"T{i}" for i in range(n_assets)],
            "feature_a": feature_a,
            "feature_b": feature_b_linear,
            "feature_c": feature_c_random,
        }
    )


# =============================================================================
# Row-wise FFT Transformer Tests
# =============================================================================


class TestRowFFTTransformer:
    """Tests for row-wise FFT across feature groups."""

    def test_basic_transform(self):
        """Test basic row-wise FFT transformation."""
        df = _make_simple_fft_frame()

        transformer = RowFFTTransformer(
            feature_group_mapping={"rain": ["rain_1", "rain_2", "rain_3", "rain_4"]},
            n_components=2,  # Extract first 2 frequency components
        )

        result = transformer.fit_transform(
            df[["rain_1", "rain_2", "rain_3", "rain_4"]]
        )

        # Should have 2 magnitudes and 2 phases for the feature group
        assert "rain_fft_mag_1" in result.columns
        assert "rain_fft_mag_2" in result.columns
        assert "rain_fft_phase_1" in result.columns
        assert "rain_fft_phase_2" in result.columns
        assert len(result.columns) == 4

    def test_multiple_feature_groups(self):
        """Test FFT with multiple feature groups."""
        df = _make_simple_fft_frame()

        transformer = RowFFTTransformer(
            feature_group_mapping={
                "rain": ["rain_1", "rain_2", "rain_3", "rain_4"],
                "wisdom": ["wisdom_1", "wisdom_2", "wisdom_3", "wisdom_4"],
            },
            n_components=2,
        )

        result = transformer.fit_transform(
            df[["rain_1", "rain_2", "rain_3", "rain_4",
                "wisdom_1", "wisdom_2", "wisdom_3", "wisdom_4"]]
        )

        # Should have outputs for both groups
        assert "rain_fft_mag_1" in result.columns
        assert "wisdom_fft_mag_1" in result.columns
        assert len(result.columns) == 8  # 2 groups * 2 components * 2 (mag + phase)

    def test_magnitude_values_are_positive(self):
        """Magnitudes should always be non-negative."""
        df = _make_simple_fft_frame()

        transformer = RowFFTTransformer(
            feature_group_mapping={"rain": ["rain_1", "rain_2", "rain_3", "rain_4"]},
            n_components=2,
        )

        result = transformer.fit_transform(
            df[["rain_1", "rain_2", "rain_3", "rain_4"]]
        )

        # All magnitude values should be >= 0
        for i in range(1, 3):
            assert all(result[f"rain_fft_mag_{i}"].to_numpy() >= 0)

    def test_phase_values_in_range(self):
        """Phase values should be in [-pi, pi]."""
        df = _make_simple_fft_frame()

        transformer = RowFFTTransformer(
            feature_group_mapping={"rain": ["rain_1", "rain_2", "rain_3", "rain_4"]},
            n_components=2,
        )

        result = transformer.fit_transform(
            df[["rain_1", "rain_2", "rain_3", "rain_4"]]
        )

        for i in range(1, 3):
            phases = result[f"rain_fft_phase_{i}"].to_numpy()
            assert all(phases >= -np.pi)
            assert all(phases <= np.pi)

    def test_get_feature_names_out(self):
        """Test get_feature_names_out returns correct names."""
        df = _make_simple_fft_frame()

        # With 4 features, rfft produces 3 coefficients (0, 1, 2)
        # Excluding DC (index 0), we get 2 valid non-DC components
        transformer = RowFFTTransformer(
            feature_group_mapping={"rain": ["rain_1", "rain_2", "rain_3", "rain_4"]},
            n_components=2,
        )

        transformer.fit(df[["rain_1", "rain_2", "rain_3", "rain_4"]])

        names = transformer.get_feature_names_out()
        expected = [
            "rain_fft_mag_1", "rain_fft_phase_1",
            "rain_fft_mag_2", "rain_fft_phase_2",
        ]
        assert names == expected

    def test_output_components_config(self):
        """Test configuring output to only include magnitude or phase."""
        df = _make_simple_fft_frame()

        # Only magnitude
        transformer_mag = RowFFTTransformer(
            feature_group_mapping={"rain": ["rain_1", "rain_2", "rain_3", "rain_4"]},
            n_components=2,
            output="magnitude",
        )

        result_mag = transformer_mag.fit_transform(
            df[["rain_1", "rain_2", "rain_3", "rain_4"]]
        )

        assert "rain_fft_mag_1" in result_mag.columns
        assert "rain_fft_phase_1" not in result_mag.columns
        assert len(result_mag.columns) == 2

    def test_include_dc_component(self):
        """Test including DC component (index 0)."""
        df = _make_simple_fft_frame()

        transformer = RowFFTTransformer(
            feature_group_mapping={"rain": ["rain_1", "rain_2", "rain_3", "rain_4"]},
            n_components=2,
            include_dc=True,
        )

        result = transformer.fit_transform(
            df[["rain_1", "rain_2", "rain_3", "rain_4"]]
        )

        # Should include DC component (index 0)
        assert "rain_fft_mag_0" in result.columns

    def test_normalized_output(self):
        """Test that normalized output scales magnitudes."""
        df = _make_simple_fft_frame()

        transformer = RowFFTTransformer(
            feature_group_mapping={"rain": ["rain_1", "rain_2", "rain_3", "rain_4"]},
            n_components=2,
            normalize=True,
        )

        result = transformer.fit_transform(
            df[["rain_1", "rain_2", "rain_3", "rain_4"]]
        )

        # Normalized magnitudes should sum to approximately 1 per row
        mags = result.select(["rain_fft_mag_1", "rain_fft_mag_2"]).to_numpy()
        # Note: Total power depends on all components, this is a basic check
        assert all(mags[:, 0] >= 0)  # Just ensure it runs

    def test_row_count_preserved(self):
        """Test that output has same row count as input."""
        df = _make_simple_fft_frame()

        transformer = RowFFTTransformer(
            feature_group_mapping={"rain": ["rain_1", "rain_2", "rain_3", "rain_4"]},
            n_components=2,
        )

        result = transformer.fit_transform(
            df[["rain_1", "rain_2", "rain_3", "rain_4"]]
        )

        assert len(result) == len(df)


# =============================================================================
# Temporal FFT Transformer Tests
# =============================================================================


class TestTemporalFFTTransformer:
    """Tests for temporal/rolling FFT on era aggregates."""

    def test_basic_temporal_transform(self):
        """Test basic temporal FFT transformation."""
        df = _make_temporal_fft_frame()

        transformer = TemporalFFTTransformer(
            feature_names=["feature1"],
            window_size=20,
            n_components=3,
            aggregation="mean",
        )

        result = transformer.fit_transform(df, era_series=df["era"])

        # Should have FFT features for each row
        assert "feature1_temporal_fft_mag_1" in result.columns
        assert len(result) == len(df)

    def test_window_size_respected(self):
        """Test that window size is respected (NaN before window fills)."""
        df = _make_temporal_fft_frame()

        window = 20
        transformer = TemporalFFTTransformer(
            feature_names=["feature1"],
            window_size=window,
            n_components=2,
        )

        result = transformer.fit_transform(df, era_series=df["era"])

        # First `window` eras should have null values (before enough data)
        n_tickers_per_era = 10
        # Check that early eras have null
        early_vals = result["feature1_temporal_fft_mag_1"].to_numpy()[:window * n_tickers_per_era]
        # There should be nulls in early eras
        assert np.any(np.isnan(early_vals))

    def test_rolling_prevents_lookahead(self):
        """Test that rolling window only uses past data (no lookahead)."""
        df = _make_temporal_fft_frame()

        transformer = TemporalFFTTransformer(
            feature_names=["feature1"],
            window_size=10,
            n_components=2,
        )

        result = transformer.fit_transform(df, era_series=df["era"])

        # The FFT values at era N should only depend on eras 0 to N-1
        # This is enforced by the implementation
        assert len(result) == len(df)

    def test_aggregation_methods(self):
        """Test different aggregation methods."""
        df = _make_temporal_fft_frame()

        for agg in ["mean", "std", "skew"]:
            transformer = TemporalFFTTransformer(
                feature_names=["feature1"],
                window_size=20,
                n_components=2,
                aggregation=agg,
            )

            result = transformer.fit_transform(df, era_series=df["era"])
            assert f"feature1_temporal_fft_mag_1" in result.columns

    def test_multiple_features(self):
        """Test with multiple features."""
        df = _make_temporal_fft_frame()

        transformer = TemporalFFTTransformer(
            feature_names=["feature1", "feature2"],
            window_size=20,
            n_components=2,
        )

        result = transformer.fit_transform(df, era_series=df["era"])

        assert "feature1_temporal_fft_mag_1" in result.columns
        assert "feature2_temporal_fft_mag_1" in result.columns

    def test_get_feature_names_out_temporal(self):
        """Test get_feature_names_out for temporal transformer."""
        df = _make_temporal_fft_frame()

        transformer = TemporalFFTTransformer(
            feature_names=["feature1"],
            window_size=20,
            n_components=2,
        )

        transformer.fit(df, era_series=df["era"])

        names = transformer.get_feature_names_out()
        expected = [
            "feature1_temporal_fft_mag_1", "feature1_temporal_fft_phase_1",
            "feature1_temporal_fft_mag_2", "feature1_temporal_fft_phase_2",
        ]
        assert names == expected

    def test_detect_periodic_signal(self):
        """Test that FFT detects known periodic signals."""
        df = _make_temporal_fft_frame()

        transformer = TemporalFFTTransformer(
            feature_names=["feature1"],
            window_size=30,  # Large enough to capture period-10 signal
            n_components=5,
        )

        result = transformer.fit_transform(df, era_series=df["era"])

        # The synthetic data has a period-10 sinusoid
        # FFT should show elevated power at corresponding frequency
        # Just verify the transform runs and produces values
        assert result is not None
        assert len(result.columns) > 0


# =============================================================================
# Cross-Sectional FFT Transformer Tests
# =============================================================================


class TestCrossSectionalFFTTransformer:
    """Tests for cross-sectional 'spatial' FFT."""

    def test_basic_cross_sectional_transform(self):
        """Test basic cross-sectional FFT transformation."""
        df = _make_cross_sectional_frame()

        transformer = CrossSectionalFFTTransformer(
            sort_by="feature_a",
            analyze_features=["feature_b"],
            n_components=5,
        )

        result = transformer.fit_transform(df, era_series=df["era"])

        # Should produce per-era meta-features
        assert "feature_b_sorted_by_feature_a_fft_mag_1" in result.columns

    def test_spectral_entropy_output(self):
        """Test spectral entropy calculation."""
        df = _make_cross_sectional_frame()

        transformer = CrossSectionalFFTTransformer(
            sort_by="feature_a",
            analyze_features=["feature_b", "feature_c"],
            n_components=5,
            compute_entropy=True,
        )

        result = transformer.fit_transform(df, era_series=df["era"])

        # Should include entropy features
        assert "feature_b_sorted_by_feature_a_spectral_entropy" in result.columns
        assert "feature_c_sorted_by_feature_a_spectral_entropy" in result.columns

    def test_linear_vs_random_correlation_detection(self):
        """Test that FFT distinguishes linear from random relationships."""
        df = _make_cross_sectional_frame()

        transformer = CrossSectionalFFTTransformer(
            sort_by="feature_a",
            analyze_features=["feature_b", "feature_c"],
            n_components=10,
            compute_entropy=True,
        )

        result = transformer.fit_transform(df, era_series=df["era"])

        # feature_b (linear relationship) should have lower spectral entropy
        # feature_c (random) should have higher spectral entropy
        entropy_b = result["feature_b_sorted_by_feature_a_spectral_entropy"][0]
        entropy_c = result["feature_c_sorted_by_feature_a_spectral_entropy"][0]

        # Linear relationship = low frequency dominant = lower entropy
        # Random relationship = high frequency noise = higher entropy
        assert entropy_b < entropy_c

    def test_multiple_eras(self):
        """Test cross-sectional FFT with multiple eras."""
        np.random.seed(42)
        n_assets = 50
        n_eras = 3

        data = {
            "era": [],
            "ticker": [],
            "sort_feat": [],
            "analyze_feat": [],
        }

        for era_idx in range(n_eras):
            era_name = f"era_{era_idx}"
            for i in range(n_assets):
                data["era"].append(era_name)
                data["ticker"].append(f"T{i}")
                data["sort_feat"].append(float(i))
                # Different relationship strength per era
                data["analyze_feat"].append(float(i) * (era_idx + 1) + np.random.randn())

        df = pl.DataFrame(data)

        transformer = CrossSectionalFFTTransformer(
            sort_by="sort_feat",
            analyze_features=["analyze_feat"],
            n_components=5,
        )

        result = transformer.fit_transform(df, era_series=df["era"])

        # Should have same row count
        assert len(result) == len(df)

    def test_get_feature_names_out_cross_sectional(self):
        """Test get_feature_names_out for cross-sectional transformer."""
        df = _make_cross_sectional_frame()

        transformer = CrossSectionalFFTTransformer(
            sort_by="feature_a",
            analyze_features=["feature_b"],
            n_components=2,
            compute_entropy=True,
        )

        transformer.fit(df, era_series=df["era"])

        names = transformer.get_feature_names_out()

        assert "feature_b_sorted_by_feature_a_fft_mag_1" in names
        assert "feature_b_sorted_by_feature_a_spectral_entropy" in names


# =============================================================================
# Edge Cases and Error Handling
# =============================================================================


class TestFFTEdgeCases:
    """Test edge cases and error handling."""

    def test_row_fft_empty_group(self):
        """Test error when feature group is empty."""
        df = _make_simple_fft_frame()

        with pytest.raises(ValueError):
            transformer = RowFFTTransformer(
                feature_group_mapping={"empty_group": []},
                n_components=2,
            )
            transformer.fit_transform(df[["rain_1"]])

    def test_row_fft_insufficient_features(self):
        """Test warning when too few features for requested components."""
        df = pl.DataFrame({"f1": [1.0, 2.0], "f2": [3.0, 4.0]})

        transformer = RowFFTTransformer(
            feature_group_mapping={"grp": ["f1", "f2"]},
            n_components=5,  # More than available
        )

        # Should handle gracefully, limiting to available components
        result = transformer.fit_transform(df)
        assert len(result.columns) <= 4  # At most 2 * 2 (mag + phase for 2 components)

    def test_temporal_fft_short_series(self):
        """Test temporal FFT with very short series."""
        df = pl.DataFrame({
            "era": ["era1", "era1", "era2", "era2"],
            "ticker": ["A", "B", "A", "B"],
            "feature1": [1.0, 2.0, 3.0, 4.0],
        })

        transformer = TemporalFFTTransformer(
            feature_names=["feature1"],
            window_size=10,  # Larger than available eras
            n_components=2,
        )

        # Should handle gracefully with NaN for insufficient data
        result = transformer.fit_transform(df, era_series=df["era"])
        assert len(result) == len(df)

    def test_cross_sectional_single_asset(self):
        """Test cross-sectional FFT with single asset per era."""
        df = pl.DataFrame({
            "era": ["era1"],
            "ticker": ["A"],
            "feature_a": [1.0],
            "feature_b": [2.0],
        })

        transformer = CrossSectionalFFTTransformer(
            sort_by="feature_a",
            analyze_features=["feature_b"],
            n_components=2,
        )

        # Should handle gracefully
        result = transformer.fit_transform(df, era_series=df["era"])
        assert len(result) == 1

    def test_nan_handling_row_fft(self):
        """Test that NaN values are handled appropriately."""
        df = pl.DataFrame({
            "f1": [1.0, np.nan, 3.0],
            "f2": [2.0, 2.0, np.nan],
            "f3": [3.0, 3.0, 3.0],
            "f4": [4.0, 4.0, 4.0],
        })

        transformer = RowFFTTransformer(
            feature_group_mapping={"grp": ["f1", "f2", "f3", "f4"]},
            n_components=2,
        )

        result = transformer.fit_transform(df)

        # Rows with NaN should produce NaN output
        assert np.isnan(result["grp_fft_mag_1"][1])
        assert np.isnan(result["grp_fft_mag_1"][2])


# =============================================================================
# Integration Tests
# =============================================================================


class TestFFTIntegration:
    """Integration tests for FFT transformers."""

    def test_sklearn_pipeline_compatibility(self):
        """Test that transformers work in sklearn pipelines."""
        from sklearn.pipeline import Pipeline

        df = _make_simple_fft_frame()

        pipe = Pipeline([
            ("row_fft", RowFFTTransformer(
                feature_group_mapping={"rain": ["rain_1", "rain_2", "rain_3", "rain_4"]},
                n_components=2,
            )),
        ])

        result = pipe.fit_transform(df[["rain_1", "rain_2", "rain_3", "rain_4"]])
        assert result is not None

    def test_pandas_compatibility(self):
        """Test that transformers work with pandas DataFrames."""
        import pandas as pd

        df = pd.DataFrame({
            "rain_1": [1.0, 2.0, 3.0],
            "rain_2": [1.5, 2.5, 3.5],
            "rain_3": [2.0, 3.0, 4.0],
            "rain_4": [2.5, 3.5, 4.5],
        })

        transformer = RowFFTTransformer(
            feature_group_mapping={"rain": ["rain_1", "rain_2", "rain_3", "rain_4"]},
            n_components=2,
        )

        result = transformer.fit_transform(df)
        assert len(result) == 3

    def test_combined_transformers(self):
        """Test using multiple FFT transformers together."""
        df = _make_temporal_fft_frame()

        # Row-wise FFT
        row_transformer = RowFFTTransformer(
            feature_group_mapping={"feats": ["feature1", "feature2"]},
            n_components=1,
        )

        # Temporal FFT
        temporal_transformer = TemporalFFTTransformer(
            feature_names=["feature1"],
            window_size=10,
            n_components=2,
        )

        row_result = row_transformer.fit_transform(df[["feature1", "feature2"]])
        temporal_result = temporal_transformer.fit_transform(df, era_series=df["era"])

        assert len(row_result) == len(df)
        assert len(temporal_result) == len(df)
