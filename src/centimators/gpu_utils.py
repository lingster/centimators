"""GPU utilities for CUDA/RAPIDS acceleration.

This module provides GPU detection, conversion utilities, and chunking support
for processing large datasets on GPU using RAPIDS (cuDF, cupy, cuML).

When GPU is not available, operations automatically fall back to CPU.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator


# GPU availability flags
_GPU_AVAILABLE = None
_CUDF_AVAILABLE = None
_CUPY_AVAILABLE = None
_CUML_AVAILABLE = None


def is_gpu_available() -> bool:
    """Check if GPU is available for computation.

    Returns:
        bool: True if CUDA GPU is available, False otherwise.
    """
    global _GPU_AVAILABLE
    if _GPU_AVAILABLE is not None:
        return _GPU_AVAILABLE

    try:
        import cupy as cp

        # Try to get device count
        device_count = cp.cuda.runtime.getDeviceCount()
        _GPU_AVAILABLE = device_count > 0
        if _GPU_AVAILABLE:
            # Get GPU info
            device = cp.cuda.Device(0)
            props = cp.cuda.runtime.getDeviceProperties(device.id)
            device_name = props["name"].decode("utf-8")
            print(f"GPU detected: {device_name}")
    except (ImportError, Exception):
        _GPU_AVAILABLE = False

    return _GPU_AVAILABLE


def is_cudf_available() -> bool:
    """Check if cuDF is available.

    Returns:
        bool: True if cuDF is installed, False otherwise.
    """
    global _CUDF_AVAILABLE
    if _CUDF_AVAILABLE is not None:
        return _CUDF_AVAILABLE

    try:
        import cudf  # noqa: F401

        _CUDF_AVAILABLE = True
    except ImportError:
        _CUDF_AVAILABLE = False

    return _CUDF_AVAILABLE


def is_cupy_available() -> bool:
    """Check if cupy is available.

    Returns:
        bool: True if cupy is installed, False otherwise.
    """
    global _CUPY_AVAILABLE
    if _CUPY_AVAILABLE is not None:
        return _CUPY_AVAILABLE

    try:
        import cupy  # noqa: F401

        _CUPY_AVAILABLE = True
    except ImportError:
        _CUPY_AVAILABLE = False

    return _CUPY_AVAILABLE


def is_cuml_available() -> bool:
    """Check if cuML is available.

    Returns:
        bool: True if cuML is installed, False otherwise.
    """
    global _CUML_AVAILABLE
    if _CUML_AVAILABLE is not None:
        return _CUML_AVAILABLE

    try:
        import cuml  # noqa: F401

        _CUML_AVAILABLE = True
    except ImportError:
        _CUML_AVAILABLE = False

    return _CUML_AVAILABLE


def should_use_gpu() -> bool:
    """Determine if GPU should be used for computation.

    Returns:
        bool: True if GPU is available and RAPIDS libraries are installed.
    """
    return is_gpu_available() and is_cudf_available() and is_cupy_available()


def to_cudf(df: Any, warn: bool = True) -> Any:
    """Convert a pandas/polars/narwhals DataFrame to cuDF.

    Args:
        df: Input DataFrame (pandas, polars, or narwhals).
        warn: Whether to warn if GPU is not available.

    Returns:
        cuDF DataFrame if GPU available, otherwise returns input unchanged.
    """
    if not should_use_gpu():
        if warn:
            warnings.warn(
                "GPU not available. Install RAPIDS with: pip install centimators[gpu]",
                stacklevel=2,
            )
        return df

    import cudf

    # If already cuDF, return as-is
    if isinstance(df, cudf.DataFrame):
        return df

    # Handle narwhals DataFrame
    try:
        import narwhals as nw

        if hasattr(df, "__narwhals_dataframe__"):
            # Convert narwhals to pandas first, then to cuDF
            df = nw.to_native(df)
    except ImportError:
        pass

    # Convert pandas to cuDF
    try:
        import pandas as pd

        if isinstance(df, pd.DataFrame):
            return cudf.from_pandas(df)
    except ImportError:
        pass

    # Convert polars to cuDF
    try:
        import polars as pl

        if isinstance(df, pl.DataFrame):
            return cudf.from_pandas(df.to_pandas())
    except ImportError:
        pass

    # Fallback: try to convert via pandas
    try:
        import pandas as pd

        pandas_df = pd.DataFrame(df)
        return cudf.from_pandas(pandas_df)
    except Exception as e:
        warnings.warn(
            f"Could not convert to cuDF: {e}. Falling back to CPU.",
            stacklevel=2,
        )
        return df


def to_cupy(array: Any, warn: bool = True) -> Any:
    """Convert a numpy array to cupy array.

    Args:
        array: Input array (numpy or similar).
        warn: Whether to warn if GPU is not available.

    Returns:
        cupy array if GPU available, otherwise returns input unchanged.
    """
    if not should_use_gpu():
        if warn:
            warnings.warn(
                "GPU not available. Install RAPIDS with: pip install centimators[gpu]",
                stacklevel=2,
            )
        return array

    import cupy as cp

    # If already cupy, return as-is
    if isinstance(array, cp.ndarray):
        return array

    # Convert numpy to cupy
    try:
        import numpy as np

        if isinstance(array, np.ndarray):
            return cp.asarray(array)
    except ImportError:
        pass

    # Try generic conversion
    try:
        return cp.asarray(array)
    except Exception as e:
        warnings.warn(
            f"Could not convert to cupy: {e}. Falling back to CPU.",
            stacklevel=2,
        )
        return array


def to_pandas(df: Any) -> Any:
    """Convert a cuDF DataFrame back to pandas.

    Args:
        df: Input DataFrame (cuDF or pandas).

    Returns:
        pandas DataFrame.
    """
    if not is_cudf_available():
        return df

    import cudf

    if isinstance(df, cudf.DataFrame):
        return df.to_pandas()
    return df


def to_numpy(array: Any) -> Any:
    """Convert a cupy array back to numpy.

    Args:
        array: Input array (cupy or numpy).

    Returns:
        numpy array.
    """
    if not is_cupy_available():
        return array

    import cupy as cp

    if isinstance(array, cp.ndarray):
        return cp.asnumpy(array)
    return array


def get_array_module(array: Any) -> Any:
    """Get the appropriate array module (numpy or cupy) for an array.

    Args:
        array: Input array.

    Returns:
        cupy module if array is cupy, otherwise numpy module.
    """
    if is_cupy_available():
        import cupy as cp

        if isinstance(array, cp.ndarray):
            return cp

    import numpy as np

    return np


def chunk_dataframe(
    df: Any,
    chunk_size: int | None = None,
    n_chunks: int | None = None,
) -> Iterator[tuple[int, int, Any]]:
    """Chunk a DataFrame for processing in batches.

    Args:
        df: Input DataFrame (pandas, cuDF, etc.).
        chunk_size: Number of rows per chunk. Mutually exclusive with n_chunks.
        n_chunks: Number of chunks to split into. Mutually exclusive with chunk_size.

    Yields:
        Tuple of (start_idx, end_idx, chunk_df).

    Raises:
        ValueError: If both or neither chunk_size and n_chunks are specified.
    """
    if (chunk_size is None) == (n_chunks is None):
        msg = "Must specify exactly one of chunk_size or n_chunks"
        raise ValueError(msg)

    n_rows = len(df)

    if n_chunks is not None:
        chunk_size = (n_rows + n_chunks - 1) // n_chunks  # Ceiling division

    for start_idx in range(0, n_rows, chunk_size):
        end_idx = min(start_idx + chunk_size, n_rows)
        chunk = df.iloc[start_idx:end_idx]
        yield start_idx, end_idx, chunk


def process_by_era(
    df: Any,
    era_column: str = "era",
) -> Iterator[tuple[Any, Any]]:
    """Process a DataFrame era by era.

    Args:
        df: Input DataFrame with an era column.
        era_column: Name of the era column.

    Yields:
        Tuple of (era_value, era_df).
    """
    # Check if cuDF is being used
    if is_cudf_available():
        import cudf

        if isinstance(df, cudf.DataFrame):
            unique_eras = df[era_column].unique().to_pandas()
            for era in unique_eras:
                era_df = df[df[era_column] == era]
                yield era, era_df
            return

    # Fallback to pandas-like groupby
    try:
        for era, era_df in df.groupby(era_column):
            yield era, era_df
    except Exception as e:
        msg = f"Could not process by era: {e}"
        raise ValueError(msg) from e


def get_gpu_memory_info() -> dict[str, float]:
    """Get GPU memory information.

    Returns:
        Dictionary with 'free', 'total', and 'used' memory in GB.
    """
    if not is_cupy_available():
        return {"free": 0.0, "total": 0.0, "used": 0.0}

    import cupy as cp

    mempool = cp.get_default_memory_pool()
    free_bytes = mempool.free_bytes()
    used_bytes = mempool.used_bytes()
    total_bytes = mempool.total_bytes()

    return {
        "free": free_bytes / 1e9,
        "total": total_bytes / 1e9,
        "used": used_bytes / 1e9,
    }


def clear_gpu_memory() -> None:
    """Clear GPU memory cache."""
    if not is_cupy_available():
        return

    import cupy as cp

    mempool = cp.get_default_memory_pool()
    pinned_mempool = cp.get_default_pinned_memory_pool()
    mempool.free_all_blocks()
    pinned_mempool.free_all_blocks()
