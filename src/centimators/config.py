"""Configuration utilities for centimators."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any


def load_config() -> dict[str, Any]:
    """Load configuration from config.yaml if it exists.

    Returns:
        Configuration dictionary.
    """
    config_path = Path("config.yaml")
    if not config_path.exists():
        return {}

    try:
        import yaml

        with open(config_path) as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        warnings.warn(
            "PyYAML not installed. Cannot load config.yaml. Install with: pip install pyyaml",
            stacklevel=2,
        )
        return {}
    except Exception as e:
        warnings.warn(f"Could not load config.yaml: {e}", stacklevel=2)
        return {}


def get_backend_from_config() -> str:
    """Get backend from config.yaml.

    Returns:
        Backend name from config, or 'jax' as default.
    """
    config = load_config()
    return config.get("backend", "jax")


def set_keras_backend(backend: str | None = None) -> None:
    """Set the Keras backend.

    Args:
        backend: The backend to use. Options are 'jax', 'tensorflow', or 'torch'.
                If None, reads from config.yaml or defaults to 'jax'.

    Notes:
        This function must be called before importing any centimators modules
        that use Keras (model_estimators, keras_cortex).
    """
    if backend is None:
        backend = get_backend_from_config()

    valid_backends = {"jax", "tensorflow", "torch"}
    if backend not in valid_backends:
        raise ValueError(f"Invalid backend: {backend}. Choose from {valid_backends}")

    if "KERAS_BACKEND" in os.environ and os.environ["KERAS_BACKEND"] != backend:
        warnings.warn(
            f"KERAS_BACKEND is already set to '{os.environ['KERAS_BACKEND']}'. "
            f"Overriding to '{backend}'. This may cause issues if Keras has already been imported.",
            RuntimeWarning,
            stacklevel=2,
        )

    os.environ["KERAS_BACKEND"] = backend


def get_keras_backend() -> str:
    """Get the current Keras backend.

    Returns:
        The current backend name ('jax', 'tensorflow', or 'torch').
    """
    return os.environ.get("KERAS_BACKEND", "jax")


def configure_jax_gpu() -> None:
    """Configure JAX to use GPU if available.

    This should be called before any JAX operations to ensure GPU is used.
    """
    try:
        import jax

        # Check if GPU is available
        devices = jax.devices()
        gpu_devices = [d for d in devices if d.platform == "gpu"]

        if gpu_devices:
            # Set JAX to use GPU by default
            os.environ["JAX_PLATFORMS"] = "cuda"
            print(f"JAX configured to use GPU: {len(gpu_devices)} device(s) found")
        else:
            print("No GPU devices found. JAX will use CPU.")

    except ImportError:
        pass
    except Exception as e:
        warnings.warn(f"Could not configure JAX GPU: {e}", stacklevel=2)


def configure_gpu() -> None:
    """Configure GPU settings for centimators.

    This sets up:
    - JAX GPU configuration
    - Keras backend from config
    """
    # Set Keras backend from config
    set_keras_backend()

    # Configure JAX to use GPU
    backend = get_keras_backend()
    if backend == "jax":
        configure_jax_gpu()


# Auto-configure on module import
configure_gpu()
