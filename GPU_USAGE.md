# GPU Acceleration with RAPIDS

Centimators v1.0.0 introduces full GPU acceleration support using NVIDIA RAPIDS (cuDF, cupy, cuML). All feature transformers and computations can now run entirely on GPU for massive performance improvements on large datasets.

## Installation

### GPU Support (CUDA 12.x)

```bash
pip install centimators[gpu]
```

This installs:
- `cudf-cu12`: GPU DataFrames
- `cupy-cuda12x`: GPU arrays (NumPy-like)
- `cuml-cu12`: GPU machine learning
- `rmm-cu12`: RAPIDS Memory Manager
- `jax[cuda12]`: JAX with CUDA support

### Complete Installation (GPU + All Features)

```bash
pip install centimators[gpu,all]
```

## Requirements

- NVIDIA GPU (CUDA Compute Capability 7.0+)
- CUDA 12.x or 13.x
- Linux (recommended) or WSL2

Tested on: NVIDIA A6000 Ada with CUDA 13.x

## Usage

### Automatic GPU Detection

Centimators automatically detects and uses GPU when RAPIDS is installed:

```python
import centimators

# Check GPU status
from centimators import gpu_utils
print(f"GPU Available: {gpu_utils.is_gpu_available()}")
print(f"GPU Memory: {gpu_utils.get_gpu_memory_info()}")

# All transformers automatically use GPU when available
from centimators import RankTransformer
import pandas as pd

df = pd.DataFrame({
    'era': ['era1'] * 6000 + ['era2'] * 6000,
    'feature1': range(12000),
    'feature2': range(12000)
})

# Automatically runs on GPU if available
transformer = RankTransformer(feature_names=['feature1', 'feature2'])
result = transformer.fit_transform(
    df[['feature1', 'feature2']],
    date_series=df['era']
)
```

### GPU-Accelerated Transformers

All transformers support GPU acceleration:

- **RankTransformer**: cuDF groupby + ranking
- **LagTransformer**: cuDF shift operations
- **MovingAverageTransformer**: cuDF rolling windows
- **LogReturnTransformer**: cupy log/diff operations
- **GroupStatsTransformer**: cupy horizontal statistics
- **FeatureNeutralizer**: cupy linear algebra (lstsq)
- **FeaturePenalizer**: JAX GPU operations
- **DimReducer**: cuML PCA/TSNE/UMAP
- **CyclicalDateTransformer**: cupy sin/cos

### Chunking for Large Datasets

For datasets larger than GPU memory, use chunking:

```python
from centimators.gpu_utils import chunk_dataframe, process_by_era

# Process by chunks
for start_idx, end_idx, chunk in chunk_dataframe(df, chunk_size=100000):
    result_chunk = transformer.transform(chunk)
    # Process chunk results

# Process era by era (Numerai-style)
for era, era_df in process_by_era(df, era_column='era'):
    result_era = transformer.transform(era_df)
    # Process era results
```

### Backend Configuration

Configure JAX backend via config.yaml:

```yaml
# config.yaml
backend: jax  # or 'torch' for PyTorch
```

Or programmatically:

```python
from centimators import set_keras_backend

set_keras_backend('jax')  # JAX (default)
# set_keras_backend('torch')  # PyTorch
```

### CPU Fallback

Transformers automatically fall back to CPU if GPU is not available:

```python
# Same code works on both CPU and GPU
transformer = RankTransformer()
result = transformer.fit_transform(X)  # Uses GPU if available, CPU otherwise
```

## Performance Benefits

Typical speedups on Numerai dataset (2500 features × 3.6M rows):

- **RankTransformer**: 10-50x faster
- **GroupStatsTransformer**: 20-100x faster
- **FeatureNeutralizer**: 5-20x faster
- **DimReducer (PCA)**: 10-30x faster

## Memory Management

Monitor and manage GPU memory:

```python
from centimators.gpu_utils import get_gpu_memory_info, clear_gpu_memory

# Check memory usage
memory = get_gpu_memory_info()
print(f"GPU Memory - Used: {memory['used']:.2f} GB, Free: {memory['free']:.2f} GB")

# Clear GPU memory cache
clear_gpu_memory()
```

## Troubleshooting

### ImportError: No module named 'cudf'

Install GPU dependencies:
```bash
pip install centimators[gpu]
```

### CUDA Version Mismatch

Ensure CUDA 12.x or 13.x is installed:
```bash
nvidia-smi  # Check CUDA version
```

### Out of GPU Memory

Use chunking or process era-by-era:
```python
from centimators.gpu_utils import process_by_era

for era, era_df in process_by_era(large_df, era_column='era'):
    result = transformer.transform(era_df)
```

## Version History

- **v1.0.0**: Full GPU support with RAPIDS
- **v0.3.1**: CPU-only version

## Examples

See the migration guide and examples in the `examples/` directory for complete workflows.
