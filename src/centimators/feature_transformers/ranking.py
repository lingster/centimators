"""Ranking transformers for cross-sectional normalization."""

from __future__ import annotations

import narwhals as nw
from narwhals.typing import FrameT, IntoSeries

from centimators.gpu_utils import is_cudf_available, should_use_gpu, to_cudf, to_pandas

from .base import _BaseFeatureTransformer, _attach_group


class RankTransformer(_BaseFeatureTransformer):
    """
    RankTransformer transforms features into their normalized rank within groups defined by a date series.

    Supports GPU acceleration via cuDF when available.

    Args:
        feature_names (list of str, optional): Names of columns to transform.
            If None, all columns of X are used.

    Examples:
        >>> import pandas as pd
        >>> from centimators.feature_transformers import RankTransformer
        >>> df = pd.DataFrame({
        ...     'date': ['2021-01-01', '2021-01-01', '2021-01-02'],
        ...     'feature1': [3, 1, 2],
        ...     'feature2': [30, 20, 10]
        ... })
        >>> transformer = RankTransformer(feature_names=['feature1', 'feature2'])
        >>> result = transformer.fit_transform(df[['feature1', 'feature2']], date_series=df['date'])
        >>> print(result)
           feature1_rank  feature2_rank
        0            0.5            0.5
        1            1.0            1.0
        2            1.0            1.0
    """

    def __init__(self, feature_names=None):
        super().__init__(feature_names)

    def transform(self, X, y=None, date_series=None):
        """Transforms features to their normalized rank.

        Args:
            X: Input data frame (pandas, polars, or cuDF).
            y: Ignored. Kept for compatibility.
            date_series: Series defining groups for ranking (e.g., dates).

        Returns:
            Transformed data frame with ranked features.
        """
        # GPU path
        if should_use_gpu():
            return self._transform_gpu(X, date_series)

        # CPU path (original narwhals implementation)
        return self._transform_cpu(X, date_series)

    @nw.narwhalify(allow_series=True)
    def _transform_cpu(self, X: FrameT, date_series: IntoSeries = None) -> FrameT:
        """CPU implementation using narwhals."""
        X, date_col_name = _attach_group(X, date_series, "date")

        # compute absolute rank for each feature
        rank_columns: list[nw.Expr] = [
            nw.col(feature_name)
            .rank()
            .over(date_col_name)
            .alias(f"{feature_name}_rank_temp")
            for feature_name in self.feature_names
        ]

        # compute count for each feature
        count_columns: list[nw.Expr] = [
            nw.col(feature_name)
            .count()
            .over(date_col_name)
            .alias(f"{feature_name}_count")
            for feature_name in self.feature_names
        ]

        X = X.select([*rank_columns, *count_columns])

        # compute normalized rank for each feature
        final_columns: list[nw.Expr] = [
            (
                nw.col(f"{feature_name}_rank_temp") / nw.col(f"{feature_name}_count")
            ).alias(f"{feature_name}_rank")
            for feature_name in self.feature_names
        ]

        X = X.select(final_columns)

        return X

    def _transform_gpu(self, X, date_series=None):
        """GPU implementation using cuDF."""
        import cudf

        # Convert to cuDF
        X_gpu = to_cudf(X, warn=False)
        if date_series is not None:
            date_series_gpu = cudf.Series(date_series) if not isinstance(date_series, cudf.Series) else date_series
            X_gpu["__date__"] = date_series_gpu.values
            date_col_name = "__date__"
        else:
            date_col_name = None

        result_cols = {}

        for feature_name in self.feature_names:
            if date_col_name:
                # Rank within date groups
                X_gpu[f"{feature_name}_rank_temp"] = X_gpu.groupby(date_col_name)[feature_name].rank()
                X_gpu[f"{feature_name}_count"] = X_gpu.groupby(date_col_name)[feature_name].transform("count")
                result_cols[f"{feature_name}_rank"] = (
                    X_gpu[f"{feature_name}_rank_temp"] / X_gpu[f"{feature_name}_count"]
                )
            else:
                # Global rank
                rank = X_gpu[feature_name].rank()
                count = len(X_gpu)
                result_cols[f"{feature_name}_rank"] = rank / count

        result = cudf.DataFrame(result_cols)
        return result

    def get_feature_names_out(self, input_features=None) -> list[str]:
        """Returns the output feature names.

        Args:
            input_features (list[str], optional): Ignored. Kept for compatibility.

        Returns:
            list[str]: List of transformed feature names.
        """
        return [f"{feature_name}_rank" for feature_name in self.feature_names]
