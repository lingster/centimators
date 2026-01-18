"""Time-series feature transformers for grouped temporal operations."""

from __future__ import annotations

import narwhals as nw
from narwhals.typing import FrameT, IntoSeries

from centimators.gpu_utils import should_use_gpu, to_cudf

from .base import _BaseFeatureTransformer, _attach_group


class LagTransformer(_BaseFeatureTransformer):
    """
    LagTransformer shifts features by specified lag windows within groups defined by a ticker series.

    Supports GPU acceleration via cuDF when available.

    Args:
        windows (iterable of int): Lag periods to compute. Each feature will have
            shifted versions for each lag.
        feature_names (list of str, optional): Names of columns to transform.
            If None, all columns of X are used.

    Examples:
        >>> import pandas as pd
        >>> from centimators.feature_transformers import LagTransformer
        >>> df = pd.DataFrame({
        ...     'ticker': ['A', 'A', 'A', 'B', 'B'],
        ...     'price': [10, 11, 12, 20, 21]
        ... })
        >>> transformer = LagTransformer(windows=[1, 2], feature_names=['price'])
        >>> result = transformer.fit_transform(df[['price']], ticker_series=df['ticker'])
        >>> print(result)
           price_lag1  price_lag2
        0         NaN         NaN
        1        10.0         NaN
        2        11.0        10.0
        3         NaN         NaN
        4        20.0         NaN
    """

    def __init__(self, windows, feature_names=None):
        self.windows = sorted(windows, reverse=True)
        super().__init__(feature_names)

    def transform(self, X, y=None, ticker_series=None):
        """Applies lag transformation to the features.

        Args:
            X: Input data frame (pandas, polars, or cuDF).
            y: Ignored. Kept for compatibility.
            ticker_series: Series defining groups for lagging (e.g., tickers).

        Returns:
            Transformed data frame with lagged features.
        """
        # GPU path
        if should_use_gpu():
            return self._transform_gpu(X, ticker_series)

        # CPU path (original narwhals implementation)
        return self._transform_cpu(X, ticker_series)

    @nw.narwhalify(allow_series=True)
    def _transform_cpu(self, X: FrameT, ticker_series: IntoSeries = None) -> FrameT:
        """CPU implementation using narwhals."""
        X, ticker_col_name = _attach_group(X, ticker_series, "ticker")

        lag_columns = [
            nw.col(feature_name)
            .shift(lag)
            .alias(f"{feature_name}_lag{lag}")
            .over(ticker_col_name)
            for lag in self.windows  # Iterate over lags first
            for feature_name in self.feature_names  # Then over feature names
        ]

        X = X.select(lag_columns)

        return X

    def _transform_gpu(self, X, ticker_series=None):
        """GPU implementation using cuDF."""
        import cudf

        # Convert to cuDF
        X_gpu = to_cudf(X, warn=False)
        if ticker_series is not None:
            ticker_series_gpu = cudf.Series(ticker_series) if not isinstance(ticker_series, cudf.Series) else ticker_series
            X_gpu["__ticker__"] = ticker_series_gpu.values
            ticker_col_name = "__ticker__"
        else:
            ticker_col_name = None

        result_cols = {}

        for lag in self.windows:
            for feature_name in self.feature_names:
                col_name = f"{feature_name}_lag{lag}"
                if ticker_col_name:
                    result_cols[col_name] = X_gpu.groupby(ticker_col_name)[feature_name].shift(lag)
                else:
                    result_cols[col_name] = X_gpu[feature_name].shift(lag)

        result = cudf.DataFrame(result_cols)
        return result

    def get_feature_names_out(self, input_features=None) -> list[str]:
        """Returns the output feature names.

        Args:
            input_features (list[str], optional): Ignored. Kept for compatibility.

        Returns:
            list[str]: List of transformed feature names, ordered by lag, then by feature.
        """
        return [
            f"{feature_name}_lag{lag}"
            for lag in self.windows  # Iterate over lags first
            for feature_name in self.feature_names  # Then over feature names
        ]


class MovingAverageTransformer(_BaseFeatureTransformer):
    """
    MovingAverageTransformer computes the moving average of a feature over a specified window.

    Supports GPU acceleration via cuDF when available.

    Args:
        windows (list of int): The windows over which to compute the moving average.
        feature_names (list of str, optional): The names of the features to compute
            the moving average for.
    """

    def __init__(self, windows, feature_names=None):
        self.windows = windows
        super().__init__(feature_names)

    def transform(self, X, y=None, ticker_series=None):
        """Applies moving average transformation to the features.

        Args:
            X: Input data frame (pandas, polars, or cuDF).
            y: Ignored. Kept for compatibility.
            ticker_series: Series defining groups for moving average (e.g., tickers).

        Returns:
            Transformed data frame with moving average features.
        """
        # GPU path
        if should_use_gpu():
            return self._transform_gpu(X, ticker_series)

        # CPU path (original narwhals implementation)
        return self._transform_cpu(X, ticker_series)

    @nw.narwhalify(allow_series=True)
    def _transform_cpu(self, X: FrameT, ticker_series: IntoSeries = None) -> FrameT:
        """CPU implementation using narwhals."""
        X, ticker_col_name = _attach_group(X, ticker_series, "ticker")

        ma_columns = [
            nw.col(feature_name)
            .rolling_mean(window_size=window)
            .over(ticker_col_name)
            .alias(f"{feature_name}_ma{window}")
            for feature_name in self.feature_names
            for window in self.windows
        ]

        X = X.select(ma_columns)

        return X

    def _transform_gpu(self, X, ticker_series=None):
        """GPU implementation using cuDF."""
        import cudf

        # Convert to cuDF
        X_gpu = to_cudf(X, warn=False)
        if ticker_series is not None:
            ticker_series_gpu = cudf.Series(ticker_series) if not isinstance(ticker_series, cudf.Series) else ticker_series
            X_gpu["__ticker__"] = ticker_series_gpu.values
            ticker_col_name = "__ticker__"
        else:
            ticker_col_name = None

        result_cols = {}

        for feature_name in self.feature_names:
            for window in self.windows:
                col_name = f"{feature_name}_ma{window}"
                if ticker_col_name:
                    result_cols[col_name] = X_gpu.groupby(ticker_col_name)[feature_name].rolling(
                        window=window
                    ).mean().reset_index(level=0, drop=True)
                else:
                    result_cols[col_name] = X_gpu[feature_name].rolling(window=window).mean()

        result = cudf.DataFrame(result_cols)
        return result

    def get_feature_names_out(self, input_features=None) -> list[str]:
        """Returns the output feature names.

        Args:
            input_features (list[str], optional): Ignored. Kept for compatibility.

        Returns:
            list[str]: List of transformed feature names.
        """
        return [
            f"{feature_name}_ma{window}"
            for feature_name in self.feature_names
            for window in self.windows
        ]


class LogReturnTransformer(_BaseFeatureTransformer):
    """
    LogReturnTransformer computes the log return of a feature.

    Supports GPU acceleration via cuDF/cupy when available.

    Args:
        feature_names (list of str, optional): Names of columns to transform.
            If None, all columns of X are used.
    """

    def __init__(self, feature_names=None):
        super().__init__(feature_names)

    def transform(self, X, y=None, ticker_series=None):
        """Applies log return transformation to the features.

        Args:
            X: Input data frame (pandas, polars, or cuDF).
            y: Ignored. Kept for compatibility.
            ticker_series: Series defining groups for log return (e.g., tickers).

        Returns:
            Transformed data frame with log return features.
        """
        # GPU path
        if should_use_gpu():
            return self._transform_gpu(X, ticker_series)

        # CPU path (original narwhals implementation)
        return self._transform_cpu(X, ticker_series)

    @nw.narwhalify(allow_series=True)
    def _transform_cpu(self, X: FrameT, ticker_series: IntoSeries = None) -> FrameT:
        """CPU implementation using narwhals."""
        X, ticker_col_name = _attach_group(X, ticker_series, "ticker")

        log_return_columns = [
            nw.col(feature_name)
            .log()
            .diff()
            .over(ticker_col_name)
            .alias(f"{feature_name}_logreturn")
            for feature_name in self.feature_names
        ]

        X = X.select(log_return_columns)

        return X

    def _transform_gpu(self, X, ticker_series=None):
        """GPU implementation using cuDF/cupy."""
        import cudf
        import cupy as cp

        # Convert to cuDF
        X_gpu = to_cudf(X, warn=False)
        if ticker_series is not None:
            ticker_series_gpu = cudf.Series(ticker_series) if not isinstance(ticker_series, cudf.Series) else ticker_series
            X_gpu["__ticker__"] = ticker_series_gpu.values
            ticker_col_name = "__ticker__"
        else:
            ticker_col_name = None

        result_cols = {}

        for feature_name in self.feature_names:
            col_name = f"{feature_name}_logreturn"
            if ticker_col_name:
                # Log then diff within groups
                log_vals = cp.log(X_gpu[feature_name].values)
                X_gpu["__log_temp__"] = log_vals
                result_cols[col_name] = X_gpu.groupby(ticker_col_name)["__log_temp__"].diff()
            else:
                # Log then diff globally
                log_vals = cp.log(X_gpu[feature_name].values)
                result_cols[col_name] = cudf.Series(cp.diff(log_vals, prepend=cp.nan))

        result = cudf.DataFrame(result_cols)
        return result

    def get_feature_names_out(self, input_features=None) -> list[str]:
        """Returns the output feature names.

        Args:
            input_features (list[str], optional): Ignored. Kept for compatibility.

        Returns:
            list[str]: List of transformed feature names.
        """
        return [f"{feature_name}_logreturn" for feature_name in self.feature_names]
