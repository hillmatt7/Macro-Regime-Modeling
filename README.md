# Macro Regime Modeling

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.20+-FF4B4B.svg)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A quantitative pipeline for detecting, interpreting, and forecasting macroeconomic market regimes using Gaussian Mixture Models, with an interactive Streamlit interface for exploration and reporting.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [Usage Guide](#usage-guide)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [API Reference](#api-reference)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

This pipeline provides a systematic approach to identifying market regimes from macroeconomic and financial data. It combines:

- **Data Integration**: FRED macroeconomic indicators with publication-lag adjustment, market OHLCV data, and optional user-supplied datasets
- **Statistical Rigor**: ADF stationarity testing, block bootstrap validation, and time-series-aware cross-validation
- **Explainability**: SHAP-based feature importance and interpretable Markov chain forecasting
- **Interactivity**: Full-featured Streamlit application for configuration, visualization, and export

---

## Features

| Category | Capability |
|----------|------------|
| **Data Sources** | FRED API (macro indicators), Yahoo Finance (market data), user CSV upload, synthetic demo data |
| **NaN Handling** | Configurable strategies: forward-fill + median imputation, zero-fill, or row dropping |
| **Feature Screening** | NaN ratio filter, variance filter, ADF stationarity test, correlation pruning, near-constant detection |
| **Preprocessing** | Publication-lag adjustment, ADF stationarity testing, automatic differencing, multicollinearity filtering, Winsorization |
| **Dimensionality Reduction** | Optional PCA with variance threshold, cross-validated stability, or ICL-based component selection |
| **Regime Detection** | GMM with ICL criterion, elbow detection, block bootstrap ARI validation |
| **Label Processing** | Temporal smoothing (minimum duration, sticky Viterbi), cross-window alignment via Hungarian algorithm |
| **Interpretation** | LightGBM classifier with TimeSeriesSplit CV, SHAP feature importance |
| **Forecasting** | Markov chain transition matrix, multi-step probability forecasts, expanding-window evaluation |
| **Evaluation** | Bootstrap ARI, F1 score, log-loss, per-regime precision/recall, realized Sharpe ratio |

---

## Installation

### Prerequisites

- Python 3.9 or higher
- pip package manager

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/macro-regime-modeling.git
cd macro-regime-modeling

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Optional: FRED API Key

To fetch live macroeconomic data, obtain a free API key from [FRED](https://fred.stlouisfed.org/docs/api/api_key.html) and either:

- Set the environment variable: `export FRED_API_KEY=your_key_here`
- Create a `.env` file: `FRED_API_KEY=your_key_here`
- Enter it directly in the application sidebar

---

## Quick Start

```bash
# Launch the application
streamlit run app.py
```

1. **Configure data source** — Enter a FRED API key, upload a CSV, or enable demo data
2. **Set parameters** — Adjust date range, regime count bounds, and advanced options
3. **Run pipeline** — Click "Run Pipeline" and review results across the tabbed interface

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Data Ingestion                              │
│  FRED (lag-adjusted) + Market OHLCV + User CSV → Merged DataFrame   │
└─────────────────────────────┬───────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       NaN Handling                                  │
│  Forward-fill → Median Imputation (or zero-fill / drop rows)        │
└─────────────────────────────┬───────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    Feature Screening (opt.)                         │
│  NaN ratio → Variance → Stationarity → Correlation → Near-constant  │
└─────────────────────────────┬───────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         Preprocessing                               │
│  Winsorization → ADF Test → Differencing → Multicollinearity Filter │
└─────────────────────────────┬───────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    GMM Fitting & Selection                          │
│  Z-score → [Optional PCA] → ICL Selection → Bootstrap Validation    │
└─────────────────────────────┬───────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                  Label Processing & Detection                       │
│  [Optional Smoothing] → [Alignment] → Change Detection              │
└─────────────────────────────┬───────────────────────────────────────┘
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
┌─────────────────────────────┐ ┌─────────────────────────────────────┐
│   Interpretation (opt.)     │ │        Forecasting (opt.)           │
│  LightGBM + SHAP            │ │  Markov Chain + OOS Evaluation      │
└─────────────────────────────┘ └─────────────────────────────────────┘
```

---

## Usage Guide

### Sidebar Controls

| Section | Options |
|---------|---------|
| **Data Sources** | FRED API key, CSV upload, demo data toggle |
| **Preprocessing** | NaN handling strategy, feature screening toggles |
| **Date Range** | Start/end dates for analysis window |
| **Regime Detection** | Min/max k, ARI threshold, bootstrap samples |
| **FRED Series Filter** | Include or exclude specific macro indicators |
| **PCA Settings** | Enable/disable, component selection method, variance threshold |
| **Label Smoothing** | Method selection, minimum duration, sticky strength |
| **Pipeline Steps** | Toggle interpretation and forecasting independently |

### Results Tabs

- **Regime Timeline** — Interactive time series with regime overlay and feature selection
- **Model Selection** — ICL curves, bootstrap ARI distributions, selection metadata
- **Feature Importance** — SHAP summary plots and per-regime feature rankings
- **Regime Forecasts** — Transition matrix heatmap, probability forecasts, performance metrics
- **Data Explorer** — Raw and processed data inspection
- **Export** — Download regime labels, model artifacts, and full reports

### CLI Diagnostics

For headless stability analysis:

```bash
python scripts/stability_diagnose.py \
    --start-date 2019-01-01 \
    --end-date 2024-01-01 \
    --k-min 2 \
    --k-max 5 \
    --use-pca \
    --pca-method variance_threshold \
    --pca-variance 0.85
```

---

## Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `FRED_API_KEY` | FRED API authentication key | No (demo data available) |

### Advanced Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `seed` | 42 | Random seed for reproducibility |
| `bootstrap_samples` | 50 | Number of bootstrap iterations for ARI validation |
| `ari_threshold` | 0.7 | Minimum bootstrap ARI for regime acceptance |
| `min_bootstrap_convergence` | 0.8 | Minimum GMM convergence rate in bootstrap |

### NaN Handling Options

| Strategy | Description |
|----------|-------------|
| `auto` / `ffill_median` | Forward-fill then median imputation (time-series safe) |
| `zero` | Fill all NaN values with 0 |
| `drop_rows` | Remove rows containing any NaN values |

### Feature Screening Options

| Method | Description |
|--------|-------------|
| `nan_ratio` | Drop features with NaN ratio above threshold (default: 0.3) |
| `variance` | Drop features with variance below threshold (default: 0.001) |
| `stationarity` | Drop non-stationary features (ADF test p-value > 0.05) |
| `correlation_pruning` | Drop highly correlated features (|r| > 0.9) |
| `near_constant` | Drop features with low unique value ratio (default: 0.01) |

### PCA Options

| Method | Description |
|--------|-------------|
| `variance_threshold` | Select components explaining N% of variance |
| `cv_stability` | Maximize cross-validated clustering ARI |
| `icl` | Minimize Integrated Complete-data Likelihood |

### Smoothing Methods

| Method | Description |
|--------|-------------|
| `none` | No temporal smoothing applied |
| `min_duration` | Enforce minimum regime persistence using posteriors |
| `sticky_viterbi` | Viterbi decoding with diagonal-boosted transitions |

---

## Project Structure

```
macro-regime-modeling/
├── app.py                    # Streamlit application entry point
├── core.py                   # Data ingestion, preprocessing, GMM fitting
├── analysis.py               # Label processing, interpretation, forecasting
├── operations.py             # Seed control, manifests, window utilities
├── optimization_utils.py     # Parallel bootstrap and grid search
├── generate_demo_data.py     # Synthetic data generator
├── evaluation.py             # Model evaluation utilities
├── requirements.txt          # Python dependencies
├── README.md
├── LICENSE
└── scripts/
    └── stability_diagnose.py # CLI diagnostics tool
```

### Module Responsibilities

| Module | Responsibility |
|--------|----------------|
| `core.py` | Data fetching, NaN handling, feature screening, stationarity testing, differencing, GMM fitting, PCA, TimeAwareScaler |
| `analysis.py` | Label smoothing, cross-window alignment, LightGBM/SHAP interpretation, Markov forecasting |
| `operations.py` | Reproducibility (seed management), execution manifests, rolling window logic |
| `optimization_utils.py` | Parallel block bootstrap, multi-threaded GMM grid search |
| `app.py` | UI layout, visualization, state management, export functionality |

---

## API Reference

### NaN Handling Functions (`core.py`)

#### `normalize_nan_strategy(value) -> str`

Normalizes the NaN handling strategy parameter to a valid option.

```python
strategy = normalize_nan_strategy("auto")  # Returns "ffill_median"
```

#### `fit_nan_handler(df, nan_strategy="auto") -> Dict`

Fits NaN handling parameters from a DataFrame. Returns a state dict containing medians and configuration for later transformation.

```python
from core import fit_nan_handler, transform_nan_handler

# Fit on training data
nan_state = fit_nan_handler(train_df, nan_strategy="ffill_median")

# Transform any data using fitted state
clean_df = transform_nan_handler(test_df, nan_state)
```

**Parameters:**
- `df`: DataFrame with numeric columns
- `nan_strategy`: One of `"auto"`, `"ffill_median"`, `"zero"`, `"drop_rows"`

**Returns:** Dict with keys `nan_strategy`, `ffill`, `feature_cols`, `medians`, `all_nan_cols`

#### `transform_nan_handler(df, state) -> DataFrame`

Applies a fitted NaN handler state to transform a DataFrame.

**Parameters:**
- `df`: DataFrame to transform
- `state`: Output from `fit_nan_handler()`

**Returns:** DataFrame with NaNs handled according to fitted state

---

### Feature Screening Functions (`core.py`)

#### `screen_features(df, methods=None, ...) -> Tuple[List[str], Dict]`

Applies unsupervised statistical filters to screen features. Returns selected feature names and detailed screening statistics.

```python
from core import screen_features

selected_cols, stats = screen_features(
    df,
    methods=["nan_ratio", "variance", "correlation_pruning"],
    max_nan_ratio=0.3,
    min_variance=0.001,
    corr_threshold=0.9
)
```

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `df` | DataFrame | required | Input data |
| `methods` | List[str] | all | Screening methods to apply |
| `min_variance` | float | 0.001 | Minimum variance threshold |
| `max_nan_ratio` | float | 0.3 | Maximum allowed NaN ratio |
| `corr_threshold` | float | 0.9 | Correlation threshold for pruning |
| `stationarity_pvalue` | float | 0.05 | ADF test p-value threshold |
| `min_unique_ratio` | float | 0.01 | Minimum unique value ratio |
| `verbose` | bool | True | Print screening summary |

**Returns:** Tuple of `(selected_feature_names, screening_results_dict)`

#### `apply_feature_screening(df, ...) -> Tuple[DataFrame, Dict]`

Convenience wrapper that screens features and returns the filtered DataFrame.

```python
from core import apply_feature_screening

filtered_df, results = apply_feature_screening(
    df,
    methods=["nan_ratio", "variance", "stationarity", "correlation_pruning"],
    verbose=True
)
```

**Returns:** Tuple of `(filtered_dataframe, screening_results_dict)`

---

### Data Ingestion (`core.py`)

#### `DataIngestionPreprocessing.ingest_and_preprocess(...)`

Main entry point for data loading and preprocessing. Now returns preprocessing metadata as a third value.

```python
from core import DataIngestionPreprocessing

processor = DataIngestionPreprocessing()
raw_df, tensor, metadata = processor.ingest_and_preprocess(
    window_start="2020-01-01",
    window_end="2024-01-01",
    nan_strategy="ffill_median",
    use_feature_screening=True,
    screening_methods=["nan_ratio", "variance", "correlation_pruning"],
    screening_max_nan_ratio=0.3,
    screening_corr_threshold=0.9
)

# Access preprocessing details
print(metadata["nan_handler_state"])
print(metadata["feature_screening"])
```

**New Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `nan_strategy` | str | "auto" | NaN handling strategy |
| `use_feature_screening` | bool | False | Enable feature screening |
| `screening_methods` | List[str] | None | Screening methods to apply |
| `screening_min_variance` | float | 0.001 | Min variance threshold |
| `screening_max_nan_ratio` | float | 0.3 | Max NaN ratio |
| `screening_corr_threshold` | float | 0.9 | Correlation threshold |
| `screening_stationarity_pvalue` | float | 0.05 | ADF p-value threshold |
| `screening_min_unique_ratio` | float | 0.01 | Min unique ratio |

**Returns:** Tuple of `(raw_dataframe, winsorized_tensor, preprocessing_metadata)`

---

## Limitations

| Limitation | Implication | Mitigation |
|------------|-------------|------------|
| Full-window GMM fitting | Regime labels use future information within window | Use expanding-window fitting for strict OOS |
| Approximate FRED lags | Actual release dates vary by series | Conservative lag estimates used |
| Stationary transition assumption | Markov matrix assumes constant dynamics | Consider time-varying models for structural breaks |
| Correlation-based feature reduction | May miss nonlinear redundancies | PCA available; no full feature search |

---

## Contributing

Contributions are welcome. Please follow these guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit changes with clear messages
4. Ensure code passes linting and existing tests
5. Submit a pull request with a description of changes

For bug reports or feature requests, please open an issue.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  <sub>Built for quantitative research and exploration.</sub>
</p>
