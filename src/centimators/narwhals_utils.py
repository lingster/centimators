"""Narwhals utilities for centimators.

This module contains utilities for working with narwhals data structures:
- Data conversion utilities (DataFrame/Series -> numpy/cupy)
- Horizontal (row-wise) statistical operations using narwhals expressions
- GPU-accelerated versions for cuDF DataFrames
"""

from __future__ import annotations

import narwhals as nw
import numpy

from centimators.gpu_utils import (
    get_array_module,
    is_cudf_available,
    is_cupy_available,
    should_use_gpu,
)


def _ensure_numpy(data, allow_series: bool = False, use_gpu: bool = True):
    """Convert data to numpy/cupy array, handling both arrays and dataframes.

    Args:
        data: Input data (numpy/cupy array, dataframe, series, or PyTorch tensor)
        allow_series: Whether to allow series inputs
        use_gpu: Whether to use GPU (cupy) if available

    Returns:
        numpy.ndarray or cupy.ndarray: Data converted to array
    """
    # Check if already numpy
    if isinstance(data, numpy.ndarray):
        if use_gpu and should_use_gpu():
            import cupy as cp

            return cp.asarray(data)
        return data

    # Check if already cupy
    if is_cupy_available():
        import cupy as cp

        if isinstance(data, cp.ndarray):
            if not use_gpu:
                return cp.asnumpy(data)
            return data

    # Handle PyTorch tensors (must check before narwhals to handle CUDA tensors)
    try:
        import torch
        if isinstance(data, torch.Tensor):
            if data.is_cuda:
                # Handle CUDA tensor
                if use_gpu and is_cupy_available():
                    import cupy as cp
                    # Convert CUDA tensor to cupy using DLPack (zero-copy)
                    return cp.from_dlpack(data.detach())
                else:
                    # Convert CUDA tensor to CPU numpy
                    return data.cpu().detach().numpy()
            else:
                # Handle CPU tensor
                cpu_array = data.detach().numpy()
                if use_gpu and should_use_gpu():
                    import cupy as cp
                    return cp.asarray(cpu_array)
                return cpu_array
    except ImportError:
        pass  # PyTorch not available

    # Handle cuDF DataFrame/Series
    if is_cudf_available():
        import cudf

        if isinstance(data, (cudf.DataFrame, cudf.Series)):
            array = data.values  # Returns cupy array
            if not use_gpu:
                import cupy as cp

                return cp.asnumpy(array)
            return array

    # Handle narwhals
    try:
        np_array = nw.from_native(data, allow_series=allow_series).to_numpy()
        if use_gpu and should_use_gpu():
            import cupy as cp

            return cp.asarray(np_array)
        return np_array
    except Exception:
        array = numpy.asarray(data)
        if use_gpu and should_use_gpu():
            import cupy as cp

            return cp.asarray(array)
        return array


# Horizontal statistics using narwhals expressions
def var_horizontal(*exprs: nw.Expr, ddof: int = 1) -> nw.Expr:
    """Computes the variance horizontally (row-wise) across a set of expressions.

    Args:
        *exprs (nw.Expr): Narwhals expressions representing the columns to compute variance over.
        ddof (int, default=1): Delta Degrees of Freedom. The divisor used in calculations is N - ddof,
            where N represents the number of elements.

    Returns:
        nw.Expr: A Narwhals expression for the horizontal variance.
    """
    actual_exprs = list(exprs)
    n = len(actual_exprs)

    if not actual_exprs:
        return nw.lit(float("nan"), dtype=nw.Float64)

    mean_expr = nw.mean_horizontal(*actual_exprs)
    sum_sq_diff_expr = nw.sum_horizontal(
        *[(expr - mean_expr) ** 2 for expr in actual_exprs]
    )

    denominator = n - ddof
    if denominator <= 0:
        # Variance is undefined or NaN (e.g., single point with ddof=1)
        return nw.lit(float("nan"), dtype=nw.Float64)

    return sum_sq_diff_expr / nw.lit(denominator, dtype=nw.Float64)


def std_horizontal(*exprs: nw.Expr, ddof: int = 1) -> nw.Expr:
    """Computes the standard deviation horizontally (row-wise) across a set of expressions.

    Args:
        *exprs (nw.Expr): Narwhals expressions representing the columns to compute standard deviation over.
        ddof (int, default=1): Delta Degrees of Freedom. The divisor used in calculations is N - ddof.

    Returns:
        nw.Expr: A Narwhals expression for the horizontal standard deviation.
    """
    actual_exprs = list(exprs)
    if not actual_exprs:
        return nw.lit(float("nan"), dtype=nw.Float64)

    variance_expr = var_horizontal(*actual_exprs, ddof=ddof)
    # sqrt of NaN is NaN; sqrt of negative (float precision issues) also leads to NaN in backends
    return variance_expr**0.5


def skew_horizontal(*exprs: nw.Expr) -> nw.Expr:
    """Computes the skewness horizontally (row-wise) across a set of expressions.

    Uses a bias-corrected formula.

    Args:
        *exprs (nw.Expr): Narwhals expressions representing the columns to compute skewness over.

    Returns:
        nw.Expr: A Narwhals expression for the horizontal skewness.
    """
    actual_exprs = list(exprs)
    n = len(actual_exprs)

    if n < 3:
        # Skewness with this specific correction factor is undefined for n < 3
        return nw.lit(float("nan"), dtype=nw.Float64)

    mean_expr = nw.mean_horizontal(*actual_exprs)
    # ddof=1 for sample standard deviation is standard in skewness calculations
    std_dev_expr = std_horizontal(*actual_exprs, ddof=1)

    # Calculate sum of ((expr - mean) / std_dev)**3
    # This relies on (0/0) -> NaN propagation if std_dev_expr is 0.
    # If std_dev_expr is 0, all (expr - mean_expr) must also be 0 for finite mean.
    # Then (0/0)**3 is NaN. Sum of NaNs is NaN.
    standardized_cubed_deviations = [
        ((expr - mean_expr) / std_dev_expr) ** 3 for expr in actual_exprs
    ]
    sum_std_cubed = nw.sum_horizontal(*standardized_cubed_deviations)

    # Bias correction factor: n / ((n - 1) * (n - 2))
    correction_factor_val = n / ((n - 1) * (n - 2))

    # If std_dev_expr was 0, sum_std_cubed is NaN. NaN * factor is NaN.
    return sum_std_cubed * nw.lit(correction_factor_val, dtype=nw.Float64)


def kurtosis_horizontal(*exprs: nw.Expr) -> nw.Expr:
    """Computes the excess kurtosis (Fisher's g2) horizontally (row-wise)
    across a set of expressions. Uses a bias-corrected formula.

    Excess kurtosis indicates how much the tails of the distribution differ
    from the tails of a normal distribution. Positive values indicate heavier
    tails (leptokurtic), negative values indicate lighter tails (platykurtic).

    The formula for the sample excess kurtosis (G2) is used:
    G2 = { [n(n+1)] / [(n-1)(n-2)(n-3)] } * sum[ ( (x_i - mean) / std_sample )^4 ]
         - { [3(n-1)^2] / [(n-2)(n-3)] }
    This is undefined for n < 4.

    Args:
        *exprs (nw.Expr): Narwhals expressions representing the columns to compute kurtosis over.

    Returns:
        nw.Expr: A Narwhals expression for the horizontal excess kurtosis.
    """
    actual_exprs = list(exprs)
    n = len(actual_exprs)

    if n < 4:
        # Kurtosis with this specific correction factor is undefined for n < 4
        return nw.lit(float("nan"), dtype=nw.Float64)

    mean_expr = nw.mean_horizontal(*actual_exprs)
    # ddof=1 for sample standard deviation is standard in this kurtosis formula
    std_dev_expr = std_horizontal(*actual_exprs, ddof=1)

    # Calculate sum of ((expr - mean) / std_dev)**4
    # If std_dev_expr is 0 (constant data), (0/0) -> NaN. Sum of NaNs is NaN. Correct.
    standardized_fourth_powers = [
        ((expr - mean_expr) / std_dev_expr) ** 4 for expr in actual_exprs
    ]
    sum_std_fourth = nw.sum_horizontal(*standardized_fourth_powers)

    # Bias correction terms
    term1_coeff_val = (n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3))
    term2_val = (3 * (n - 1) ** 2) / ((n - 2) * (n - 3))

    # If sum_std_fourth is NaN, the result will be NaN.
    return (sum_std_fourth * nw.lit(term1_coeff_val, dtype=nw.Float64)) - nw.lit(
        term2_val, dtype=nw.Float64
    )


def range_horizontal(*exprs: nw.Expr) -> nw.Expr:
    """Computes the range (max - min) horizontally (row-wise) across a set of expressions.

    Args:
        *exprs (nw.Expr): Narwhals expressions representing the columns to compute range over.

    Returns:
        nw.Expr: A Narwhals expression for the horizontal range.
    """
    actual_exprs = list(exprs)

    if not actual_exprs:
        return nw.lit(float("nan"), dtype=nw.Float64)

    min_val = nw.min_horizontal(*actual_exprs)
    max_val = nw.max_horizontal(*actual_exprs)

    return max_val - min_val


def coefficient_of_variation_horizontal(*exprs: nw.Expr, ddof: int = 1) -> nw.Expr:
    """Computes the coefficient of variation (CV) horizontally (row-wise)
    across a set of expressions.

    CV = standard_deviation / mean

    Args:
        *exprs (nw.Expr): Narwhals expressions representing the columns to compute CV over.
        ddof (int, default=1): Delta Degrees of Freedom for the standard deviation calculation.

    Returns:
        nw.Expr: A Narwhals expression for the horizontal coefficient of variation.
            Returns NaN if mean is zero and std is zero.
            Returns Inf or -Inf if mean is zero and std is non-zero.
    """
    actual_exprs = list(exprs)

    if not actual_exprs:
        return nw.lit(float("nan"), dtype=nw.Float64)

    mean_expr = nw.mean_horizontal(*actual_exprs)
    std_expr = std_horizontal(*actual_exprs, ddof=ddof)

    # Division handles cases:
    # std/0 where std is non-zero -> inf
    # 0/0 -> NaN
    # std/mean
    return std_expr / mean_expr


# GPU-accelerated horizontal statistics for cuDF DataFrames
def var_horizontal_gpu(df, columns: list[str] | None = None, ddof: int = 1):
    """Compute variance horizontally (row-wise) using GPU acceleration.

    Args:
        df: cuDF DataFrame or pandas DataFrame (will be converted to cuDF if GPU available)
        columns: List of column names to compute variance over. If None, uses all columns.
        ddof: Delta Degrees of Freedom.

    Returns:
        cupy array or numpy array with row-wise variances.
    """
    if columns is None:
        columns = list(df.columns)

    if should_use_gpu() and is_cudf_available():
        import cudf
        import cupy as cp

        if not isinstance(df, cudf.DataFrame):
            df = cudf.from_pandas(df)

        values = df[columns].values  # cupy array (n_rows, n_cols)
        n = len(columns)

        if n <= ddof:
            return cp.full(len(df), cp.nan)

        mean = cp.mean(values, axis=1, keepdims=True)
        var = cp.sum((values - mean) ** 2, axis=1) / (n - ddof)
        return var
    else:
        # CPU fallback
        values = df[columns].values
        n = len(columns)

        if n <= ddof:
            return numpy.full(len(df), numpy.nan)

        mean = numpy.mean(values, axis=1, keepdims=True)
        var = numpy.sum((values - mean) ** 2, axis=1) / (n - ddof)
        return var


def std_horizontal_gpu(df, columns: list[str] | None = None, ddof: int = 1):
    """Compute standard deviation horizontally (row-wise) using GPU acceleration.

    Args:
        df: cuDF DataFrame or pandas DataFrame
        columns: List of column names. If None, uses all columns.
        ddof: Delta Degrees of Freedom.

    Returns:
        cupy array or numpy array with row-wise standard deviations.
    """
    var = var_horizontal_gpu(df, columns, ddof)
    xp = get_array_module(var)
    return xp.sqrt(var)


def skew_horizontal_gpu(df, columns: list[str] | None = None):
    """Compute skewness horizontally (row-wise) using GPU acceleration.

    Args:
        df: cuDF DataFrame or pandas DataFrame
        columns: List of column names. If None, uses all columns.

    Returns:
        cupy array or numpy array with row-wise skewness.
    """
    if columns is None:
        columns = list(df.columns)

    n = len(columns)
    if n < 3:
        xp = get_array_module(df[columns].values if hasattr(df[columns], "values") else numpy.array([]))
        return xp.full(len(df), xp.nan)

    if should_use_gpu() and is_cudf_available():
        import cudf
        import cupy as cp

        if not isinstance(df, cudf.DataFrame):
            df = cudf.from_pandas(df)

        values = df[columns].values
        mean = cp.mean(values, axis=1, keepdims=True)
        std = cp.std(values, axis=1, ddof=1, keepdims=True)

        # Avoid division by zero
        std = cp.where(std == 0, cp.nan, std)

        standardized = (values - mean) / std
        skew = cp.sum(standardized**3, axis=1) * (n / ((n - 1) * (n - 2)))
        return skew
    else:
        # CPU fallback
        values = df[columns].values
        mean = numpy.mean(values, axis=1, keepdims=True)
        std = numpy.std(values, axis=1, ddof=1, keepdims=True)

        std = numpy.where(std == 0, numpy.nan, std)

        standardized = (values - mean) / std
        skew = numpy.sum(standardized**3, axis=1) * (n / ((n - 1) * (n - 2)))
        return skew


def kurtosis_horizontal_gpu(df, columns: list[str] | None = None):
    """Compute excess kurtosis horizontally (row-wise) using GPU acceleration.

    Args:
        df: cuDF DataFrame or pandas DataFrame
        columns: List of column names. If None, uses all columns.

    Returns:
        cupy array or numpy array with row-wise excess kurtosis.
    """
    if columns is None:
        columns = list(df.columns)

    n = len(columns)
    if n < 4:
        xp = get_array_module(df[columns].values if hasattr(df[columns], "values") else numpy.array([]))
        return xp.full(len(df), xp.nan)

    if should_use_gpu() and is_cudf_available():
        import cudf
        import cupy as cp

        if not isinstance(df, cudf.DataFrame):
            df = cudf.from_pandas(df)

        values = df[columns].values
        mean = cp.mean(values, axis=1, keepdims=True)
        std = cp.std(values, axis=1, ddof=1, keepdims=True)

        std = cp.where(std == 0, cp.nan, std)

        standardized = (values - mean) / std
        term1_coeff = (n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3))
        term2 = (3 * (n - 1) ** 2) / ((n - 2) * (n - 3))

        kurt = cp.sum(standardized**4, axis=1) * term1_coeff - term2
        return kurt
    else:
        # CPU fallback
        values = df[columns].values
        mean = numpy.mean(values, axis=1, keepdims=True)
        std = numpy.std(values, axis=1, ddof=1, keepdims=True)

        std = numpy.where(std == 0, numpy.nan, std)

        standardized = (values - mean) / std
        term1_coeff = (n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3))
        term2 = (3 * (n - 1) ** 2) / ((n - 2) * (n - 3))

        kurt = numpy.sum(standardized**4, axis=1) * term1_coeff - term2
        return kurt


def range_horizontal_gpu(df, columns: list[str] | None = None):
    """Compute range (max - min) horizontally (row-wise) using GPU acceleration.

    Args:
        df: cuDF DataFrame or pandas DataFrame
        columns: List of column names. If None, uses all columns.

    Returns:
        cupy array or numpy array with row-wise ranges.
    """
    if columns is None:
        columns = list(df.columns)

    if should_use_gpu() and is_cudf_available():
        import cudf
        import cupy as cp

        if not isinstance(df, cudf.DataFrame):
            df = cudf.from_pandas(df)

        values = df[columns].values
        return cp.max(values, axis=1) - cp.min(values, axis=1)
    else:
        # CPU fallback
        values = df[columns].values
        return numpy.max(values, axis=1) - numpy.min(values, axis=1)


def coefficient_of_variation_horizontal_gpu(
    df, columns: list[str] | None = None, ddof: int = 1
):
    """Compute coefficient of variation horizontally (row-wise) using GPU acceleration.

    Args:
        df: cuDF DataFrame or pandas DataFrame
        columns: List of column names. If None, uses all columns.
        ddof: Delta Degrees of Freedom.

    Returns:
        cupy array or numpy array with row-wise CV.
    """
    if columns is None:
        columns = list(df.columns)

    if should_use_gpu() and is_cudf_available():
        import cudf
        import cupy as cp

        if not isinstance(df, cudf.DataFrame):
            df = cudf.from_pandas(df)

        values = df[columns].values
        mean = cp.mean(values, axis=1)
        std = cp.std(values, axis=1, ddof=ddof)
        return std / mean
    else:
        # CPU fallback
        values = df[columns].values
        mean = numpy.mean(values, axis=1)
        std = numpy.std(values, axis=1, ddof=ddof)
        return std / mean


# Example usage:
# var_expr = var_horizontal(nw.Float64(1), nw.Float64(2), nw.Float64(3))
# std_expr = std_horizontal(nw.Float64(1), nw.Float64(2), nw.Float64(3))
# skew_expr = skew_horizontal(nw.Float64(1), nw.Float64(2), nw.Float64(3))
# kurtosis_expr = kurtosis_horizontal(nw.Float64(1), nw.Float64(2), nw.Float64(3))
# range_expr = range_horizontal(nw.Float64(1), nw.Float64(2), nw.Float64(3))
# cv_expr = coefficient_of_variation_horizontal(nw.Float64(1), nw.Float64(2), nw.Float64(3))
