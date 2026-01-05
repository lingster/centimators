"""FFT (Fast Fourier Transform) feature transformers.

This module provides FFT-based transformers for advanced feature engineering:

1. **RowFFTTransformer** - Applies FFT row-wise across feature groups to extract
   spectral fingerprints. Useful for detecting patterns in features that represent
   progressions (e.g., term structures, volatility cones).

2. **TemporalFFTTransformer** - Applies rolling FFT on era-aggregated features
   to detect market cycles and regimes. Uses a rolling window to prevent lookahead bias.

3. **CrossSectionalFFTTransformer** - Applies FFT to sorted cross-sections to
   analyze the correlation structure between features. High spectral entropy
   indicates chaotic/uncorrelated relationships, low entropy indicates structured.

All transformers follow sklearn conventions and are backend-agnostic via narwhals.
"""

from typing import Literal

import narwhals as nw
import numpy as np
from narwhals.typing import FrameT, IntoSeries
from scipy import stats

from .base import _BaseFeatureTransformer, _attach_group


class RowFFTTransformer(_BaseFeatureTransformer):
    """Apply FFT row-wise across feature groups to extract spectral fingerprints.

    Treats features within a group as a 1D signal and extracts magnitude and phase
    of the dominant frequency components. Useful when features represent a progression
    (e.g., different window sizes of the same indicator).

    Args:
        feature_group_mapping: Dictionary mapping group names to lists of feature
            columns. Example: {'rain': ['rain_1', 'rain_2', 'rain_3', 'rain_4']}
        n_components: Number of frequency components to extract (excluding DC by default).
        output: What to output - "both" (magnitude and phase), "magnitude", or "phase".
        include_dc: Whether to include the DC component (index 0, mean of signal).
        normalize: Whether to normalize magnitudes by total power.

    Example:
        >>> transformer = RowFFTTransformer(
        ...     feature_group_mapping={'rain': ['rain_1', 'rain_2', 'rain_3', 'rain_4']},
        ...     n_components=2,
        ... )
        >>> result = transformer.fit_transform(df[['rain_1', 'rain_2', 'rain_3', 'rain_4']])
        >>> # Produces: rain_fft_mag_1, rain_fft_phase_1, rain_fft_mag_2, rain_fft_phase_2
    """

    def __init__(
        self,
        feature_group_mapping: dict[str, list[str]],
        n_components: int = 3,
        output: Literal["both", "magnitude", "phase"] = "both",
        include_dc: bool = False,
        normalize: bool = False,
    ):
        super().__init__(feature_names=None)
        self.feature_group_mapping = feature_group_mapping
        self.n_components = n_components
        self.output = output
        self.include_dc = include_dc
        self.normalize = normalize

        # Validate
        for group, cols in feature_group_mapping.items():
            if not cols:
                raise ValueError(f"Feature group '{group}' has no columns.")

        self._output_names: list[str] = []

    def fit(self, X: FrameT, y=None, **kwargs):
        """Fit the transformer and determine output feature names."""
        super().fit(X, y, **kwargs)

        # Determine actual number of components per group
        self._group_n_components: dict[str, int] = {}

        for group, cols in self.feature_group_mapping.items():
            n_features = len(cols)
            # rfft produces n//2 + 1 coefficients
            max_components = n_features // 2 + 1
            actual_components = min(self.n_components, max_components)

            # Adjust for DC component
            start_idx = 0 if self.include_dc else 1
            self._group_n_components[group] = min(
                actual_components, max_components - start_idx
            )

        # Build output names
        self._output_names = self._build_output_names()

        return self

    def _build_output_names(self) -> list[str]:
        """Build the list of output feature names."""
        names = []
        start_idx = 0 if self.include_dc else 1

        for group, n_comp in self._group_n_components.items():
            for i in range(n_comp):
                freq_idx = start_idx + i
                if self.output in ("both", "magnitude"):
                    names.append(f"{group}_fft_mag_{freq_idx}")
                if self.output in ("both", "phase"):
                    names.append(f"{group}_fft_phase_{freq_idx}")

        return names

    @nw.narwhalify(allow_series=True)
    def transform(self, X: FrameT, y=None, **kwargs) -> FrameT:
        """Apply row-wise FFT to extract spectral features.

        Args:
            X: Input DataFrame with feature columns.
            y: Ignored, for sklearn compatibility.

        Returns:
            DataFrame with FFT magnitude and/or phase features.
        """
        result_data: dict[str, np.ndarray] = {}

        start_idx = 0 if self.include_dc else 1

        for group, cols in self.feature_group_mapping.items():
            # Extract the feature values as numpy array
            values = X.select(cols).to_numpy()

            # Handle NaN: rows with any NaN will produce NaN output
            has_nan = np.any(np.isnan(values), axis=1)

            # Apply real FFT row-wise
            fft_result = np.fft.rfft(values, axis=1)

            # Calculate magnitude and phase
            magnitudes = np.abs(fft_result)
            phases = np.angle(fft_result)

            # Normalize if requested
            if self.normalize:
                total_power = np.sum(magnitudes ** 2, axis=1, keepdims=True)
                total_power = np.where(total_power > 0, total_power, 1.0)
                magnitudes = magnitudes / np.sqrt(total_power)

            # Extract requested components
            n_comp = self._group_n_components[group]

            for i in range(n_comp):
                freq_idx = start_idx + i

                if self.output in ("both", "magnitude"):
                    mag_col = f"{group}_fft_mag_{freq_idx}"
                    mag_values = magnitudes[:, freq_idx].copy()
                    mag_values[has_nan] = np.nan
                    result_data[mag_col] = mag_values

                if self.output in ("both", "phase"):
                    phase_col = f"{group}_fft_phase_{freq_idx}"
                    phase_values = phases[:, freq_idx].copy()
                    phase_values[has_nan] = np.nan
                    result_data[phase_col] = phase_values

        # Convert to native frame type
        return nw.from_dict(result_data, backend=nw.get_native_namespace(X))

    def get_feature_names_out(self, input_features=None) -> list[str]:
        """Return output feature names."""
        return self._output_names


class TemporalFFTTransformer(_BaseFeatureTransformer):
    """Apply rolling FFT on era-aggregated features for regime detection.

    Calculates summary statistics (mean, std, skew) for features within each era,
    creates a time series of these aggregates, and applies rolling FFT to detect
    market cycles. Uses a rolling window to prevent lookahead bias.

    Args:
        feature_names: List of feature columns to process.
        window_size: Rolling window size (number of eras).
        n_components: Number of frequency components to extract.
        aggregation: How to aggregate features within each era - "mean", "std", "skew".
        output: What to output - "both", "magnitude", or "phase".

    Example:
        >>> transformer = TemporalFFTTransformer(
        ...     feature_names=['feature1'],
        ...     window_size=20,
        ...     n_components=3,
        ... )
        >>> result = transformer.fit_transform(df, era_series=df['era'])
    """

    def __init__(
        self,
        feature_names: list[str],
        window_size: int = 50,
        n_components: int = 3,
        aggregation: Literal["mean", "std", "skew"] = "mean",
        output: Literal["both", "magnitude", "phase"] = "both",
    ):
        super().__init__(feature_names=feature_names)
        self.window_size = window_size
        self.n_components = n_components
        self.aggregation = aggregation
        self.output = output

        self._output_names: list[str] = []

    def fit(self, X: FrameT, y=None, **kwargs):
        """Fit the transformer."""
        super().fit(X, y, **kwargs)

        # Determine max components from window size
        max_components = self.window_size // 2 + 1
        self._actual_n_components = min(self.n_components, max_components - 1)  # exclude DC

        # Build output names
        self._output_names = self._build_output_names()

        return self

    def _build_output_names(self) -> list[str]:
        """Build the list of output feature names."""
        names = []

        for feat in self.feature_names:
            for i in range(1, self._actual_n_components + 1):
                if self.output in ("both", "magnitude"):
                    names.append(f"{feat}_temporal_fft_mag_{i}")
                if self.output in ("both", "phase"):
                    names.append(f"{feat}_temporal_fft_phase_{i}")

        return names

    @nw.narwhalify(allow_series=True)
    def transform(self, X: FrameT, y=None, era_series: IntoSeries = None) -> FrameT:
        """Apply rolling temporal FFT.

        Args:
            X: Input DataFrame with feature columns.
            y: Ignored, for sklearn compatibility.
            era_series: Series indicating era/time period for each row.

        Returns:
            DataFrame with temporal FFT features.
        """
        X, era_col = _attach_group(X, era_series, "era")

        # Get unique eras in order
        eras = X.select(era_col).unique(maintain_order=True).to_numpy().flatten()
        n_eras = len(eras)

        # Aggregate features by era
        agg_func = {
            "mean": lambda col: nw.col(col).mean(),
            "std": lambda col: nw.col(col).std(),
            "skew": lambda col: nw.col(col).skew(),
        }[self.aggregation]

        # Build aggregation expressions
        agg_exprs = [agg_func(feat).alias(feat) for feat in self.feature_names]

        era_aggregates = (
            X.group_by(era_col)
            .agg(agg_exprs)
            .sort(era_col)
        )

        # Convert to numpy for FFT processing
        era_data = {}
        for feat in self.feature_names:
            era_data[feat] = era_aggregates.select(feat).to_numpy().flatten()

        # Calculate rolling FFT for each feature
        fft_results: dict[str, np.ndarray] = {}

        for feat in self.feature_names:
            era_values = era_data[feat]

            # Initialize arrays for rolling FFT results
            mags = np.full((n_eras, self._actual_n_components), np.nan)
            phases = np.full((n_eras, self._actual_n_components), np.nan)

            # Rolling FFT (only use past data)
            for i in range(self.window_size, n_eras):
                window_slice = era_values[i - self.window_size : i]

                if np.any(np.isnan(window_slice)):
                    continue

                fft_out = np.fft.rfft(window_slice)

                # Extract components (skip DC at index 0)
                for j in range(self._actual_n_components):
                    mags[i, j] = np.abs(fft_out[j + 1])
                    phases[i, j] = np.angle(fft_out[j + 1])

            # Store results
            for j in range(self._actual_n_components):
                if self.output in ("both", "magnitude"):
                    fft_results[f"{feat}_temporal_fft_mag_{j + 1}"] = mags[:, j]
                if self.output in ("both", "phase"):
                    fft_results[f"{feat}_temporal_fft_phase_{j + 1}"] = phases[:, j]

        # Map era-level FFT results back to row-level
        era_to_idx = {era: idx for idx, era in enumerate(eras)}

        # Get era column from original data
        era_values_original = X.select(era_col).to_numpy().flatten()
        row_indices = np.array([era_to_idx.get(era, -1) for era in era_values_original])

        # Map results to rows
        result_data: dict[str, np.ndarray] = {}
        for col_name, era_level_values in fft_results.items():
            result_data[col_name] = np.where(
                row_indices >= 0,
                era_level_values[row_indices],
                np.nan
            )

        return nw.from_dict(result_data, backend=nw.get_native_namespace(X))

    def get_feature_names_out(self, input_features=None) -> list[str]:
        """Return output feature names."""
        return self._output_names


class CrossSectionalFFTTransformer(_BaseFeatureTransformer):
    """Apply FFT to sorted cross-sections for market structure analysis.

    Sorts assets within each era by a reference feature, then applies FFT to
    analyze features along this sorted sequence. Low spectral entropy indicates
    structured relationships (linear correlation), high entropy indicates chaos.

    Args:
        sort_by: Feature column to sort assets by within each era.
        analyze_features: List of feature columns to analyze via FFT.
        n_components: Number of frequency components to extract.
        output: What to output - "both", "magnitude", or "phase".
        compute_entropy: Whether to compute spectral entropy (meta-feature).

    Example:
        >>> transformer = CrossSectionalFFTTransformer(
        ...     sort_by='feature_a',
        ...     analyze_features=['feature_b', 'feature_c'],
        ...     n_components=5,
        ...     compute_entropy=True,
        ... )
        >>> result = transformer.fit_transform(df, era_series=df['era'])
    """

    def __init__(
        self,
        sort_by: str,
        analyze_features: list[str],
        n_components: int = 5,
        output: Literal["both", "magnitude", "phase"] = "both",
        compute_entropy: bool = False,
    ):
        super().__init__(feature_names=analyze_features)
        self.sort_by = sort_by
        self.analyze_features = analyze_features
        self.n_components = n_components
        self.output = output
        self.compute_entropy = compute_entropy

        self._output_names: list[str] = []

    def fit(self, X: FrameT, y=None, **kwargs):
        """Fit the transformer."""
        super().fit(X, y, **kwargs)
        self._output_names = self._build_output_names()
        return self

    def _build_output_names(self) -> list[str]:
        """Build the list of output feature names."""
        names = []

        for feat in self.analyze_features:
            prefix = f"{feat}_sorted_by_{self.sort_by}"

            for i in range(1, self.n_components + 1):
                if self.output in ("both", "magnitude"):
                    names.append(f"{prefix}_fft_mag_{i}")
                if self.output in ("both", "phase"):
                    names.append(f"{prefix}_fft_phase_{i}")

            if self.compute_entropy:
                names.append(f"{prefix}_spectral_entropy")

        return names

    @staticmethod
    def _spectral_entropy(magnitudes: np.ndarray) -> float:
        """Calculate spectral entropy from magnitude spectrum.

        Higher entropy = more uniform power distribution = chaotic/uncorrelated.
        Lower entropy = concentrated power = structured relationship.
        """
        # Normalize to probability distribution
        power = magnitudes ** 2
        total_power = np.sum(power)

        if total_power < 1e-10:
            return 0.0

        p = power / total_power
        # Avoid log(0)
        p = p[p > 0]

        # Shannon entropy
        return -np.sum(p * np.log(p))

    @nw.narwhalify(allow_series=True)
    def transform(self, X: FrameT, y=None, era_series: IntoSeries = None) -> FrameT:
        """Apply cross-sectional FFT analysis.

        Args:
            X: Input DataFrame with feature columns.
            y: Ignored, for sklearn compatibility.
            era_series: Series indicating era/time period for each row.

        Returns:
            DataFrame with cross-sectional FFT features.
        """
        X, era_col = _attach_group(X, era_series, "era")

        # Get unique eras
        eras = X.select(era_col).unique(maintain_order=True).to_numpy().flatten()
        n_eras = len(eras)

        # Process each era
        era_results: dict[str, dict[str, float]] = {era: {} for era in eras}

        for era in eras:
            # Filter to this era
            era_mask = X.select(nw.col(era_col) == era).to_numpy().flatten()
            era_data = X.filter(nw.col(era_col) == era)

            # Sort by reference feature
            era_sorted = era_data.sort(self.sort_by)
            n_assets = len(era_sorted)

            # Determine actual components for this era
            max_components = n_assets // 2 + 1
            actual_n_components = min(self.n_components, max_components - 1)

            for feat in self.analyze_features:
                prefix = f"{feat}_sorted_by_{self.sort_by}"

                # Get sorted feature values
                sorted_values = era_sorted.select(feat).to_numpy().flatten()

                if len(sorted_values) < 2 or np.any(np.isnan(sorted_values)):
                    # Not enough data or has NaN
                    for i in range(1, self.n_components + 1):
                        if self.output in ("both", "magnitude"):
                            era_results[era][f"{prefix}_fft_mag_{i}"] = np.nan
                        if self.output in ("both", "phase"):
                            era_results[era][f"{prefix}_fft_phase_{i}"] = np.nan
                    if self.compute_entropy:
                        era_results[era][f"{prefix}_spectral_entropy"] = np.nan
                    continue

                # Apply FFT
                fft_out = np.fft.rfft(sorted_values)
                magnitudes = np.abs(fft_out)
                phases = np.angle(fft_out)

                # Store components
                for i in range(1, self.n_components + 1):
                    if i < len(fft_out):
                        if self.output in ("both", "magnitude"):
                            era_results[era][f"{prefix}_fft_mag_{i}"] = magnitudes[i]
                        if self.output in ("both", "phase"):
                            era_results[era][f"{prefix}_fft_phase_{i}"] = phases[i]
                    else:
                        # Not enough frequencies
                        if self.output in ("both", "magnitude"):
                            era_results[era][f"{prefix}_fft_mag_{i}"] = np.nan
                        if self.output in ("both", "phase"):
                            era_results[era][f"{prefix}_fft_phase_{i}"] = np.nan

                # Compute spectral entropy if requested
                if self.compute_entropy:
                    # Use all magnitudes except DC for entropy
                    entropy = self._spectral_entropy(magnitudes[1:])
                    era_results[era][f"{prefix}_spectral_entropy"] = entropy

        # Map era-level results back to row-level
        era_values = X.select(era_col).to_numpy().flatten()

        result_data: dict[str, list[float]] = {name: [] for name in self._output_names}

        for era in era_values:
            era_result = era_results.get(era, {})
            for name in self._output_names:
                result_data[name].append(era_result.get(name, np.nan))

        # Convert to numpy arrays
        result_data = {k: np.array(v) for k, v in result_data.items()}

        return nw.from_dict(result_data, backend=nw.get_native_namespace(X))

    def get_feature_names_out(self, input_features=None) -> list[str]:
        """Return output feature names."""
        return self._output_names
