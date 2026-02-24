# core.py
"""
Core components: Data ingestion, preprocessing, GMM fitting, and selection
Consolidates Steps 1-4 of the pipeline with COMPLETE GMM implementation
"""

import pandas as pd
import numpy as np
from datetime import datetime
import pickle
import hashlib
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import os
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import adjusted_rand_score
import json
import yfinance as yf
from fredapi import Fred
from dotenv import load_dotenv
import warnings
from optimization_utils import (
    parallel_bootstrap_stability,
    parallel_gmm_grid_search_safe,
)

warnings.filterwarnings('ignore')


# =============================================================================
# NaN Handling Utilities
# =============================================================================

def normalize_nan_strategy(value) -> str:
    """Normalize the NaN handling strategy parameter."""
    s = str(value or "auto").strip().lower()
    if s not in {"auto", "ffill_median", "zero", "drop_rows"}:
        s = "auto"
    if s == "auto":
        return "ffill_median"
    return s


def fit_nan_handler(df: pd.DataFrame, nan_strategy: str = "auto") -> Dict:
    """
    Fit NaN handling parameters from a DataFrame (training data).
    
    Args:
        df: Training DataFrame with numeric columns
        nan_strategy: One of 'auto', 'ffill_median', 'zero', 'drop_rows'
    
    Returns:
        Dict with fitted parameters for transform
    """
    nan_strategy = normalize_nan_strategy(nan_strategy)
    feature_cols = [str(c) for c in df.columns if c != 'date']
    
    Xn = df[feature_cols].copy()
    Xn = Xn.apply(lambda s: pd.to_numeric(s, errors="coerce"))
    Xn = Xn.replace([np.inf, -np.inf], np.nan)
    
    if nan_strategy == "zero":
        X_work = Xn
        medians = pd.Series(0.0, index=X_work.columns, dtype=float)
        ffill = False
    else:
        X_work = Xn.ffill()
        medians = X_work.median(numeric_only=True)
        ffill = True
    
    all_nan_cols = [str(c) for c in X_work.columns if bool(X_work[c].isna().all())]
    medians = pd.to_numeric(medians, errors="coerce").astype(float)
    medians = medians.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    return {
        "nan_strategy": nan_strategy,
        "ffill": bool(ffill),
        "feature_cols": feature_cols,
        "medians": {str(k): float(v) for k, v in medians.to_dict().items()},
        "all_nan_cols": all_nan_cols,
    }


def transform_nan_handler(df: pd.DataFrame, state: Dict) -> pd.DataFrame:
    """
    Apply fitted NaN handler to a DataFrame.
    
    Args:
        df: DataFrame to transform
        state: Output of fit_nan_handler
    
    Returns:
        DataFrame with NaNs handled
    """
    feature_cols = [str(c) for c in (state.get("feature_cols") or [])]
    if not feature_cols:
        feature_cols = [c for c in df.columns if c != 'date']
    
    has_date = 'date' in df.columns
    date_col = df['date'].copy() if has_date else None
    
    Xn = df.copy()
    for c in feature_cols:
        if c not in Xn.columns:
            Xn[c] = np.nan
    
    cols_to_process = [c for c in feature_cols if c in Xn.columns]
    Xn[cols_to_process] = Xn[cols_to_process].apply(lambda s: pd.to_numeric(s, errors="coerce"))
    Xn[cols_to_process] = Xn[cols_to_process].replace([np.inf, -np.inf], np.nan)
    
    if bool(state.get("ffill", False)):
        Xn[cols_to_process] = Xn[cols_to_process].ffill()
    
    medians = state.get("medians") or {}
    try:
        med_s = pd.Series({str(k): float(v) for k, v in dict(medians).items()})
    except Exception:
        med_s = pd.Series(dtype=float)
    
    if not med_s.empty:
        for col in cols_to_process:
            if col in med_s.index:
                Xn[col] = Xn[col].fillna(med_s[col])
    
    all_nan_cols = [str(c) for c in (state.get("all_nan_cols") or [])]
    for c in all_nan_cols:
        if c in Xn.columns:
            Xn[c] = 0.0
    
    Xn[cols_to_process] = Xn[cols_to_process].fillna(0.0)
    
    if has_date and date_col is not None:
        Xn['date'] = date_col
    
    return Xn


# =============================================================================
# Feature Screening Utilities
# =============================================================================

def screen_features(
    df: pd.DataFrame,
    methods: Optional[List[str]] = None,
    min_variance: float = 0.001,
    max_nan_ratio: float = 0.3,
    corr_threshold: float = 0.9,
    stationarity_pvalue: float = 0.05,
    min_unique_ratio: float = 0.01,
    verbose: bool = True
) -> Tuple[List[str], Dict]:
    """
    Apply unsupervised hard filters to screen features.
    
    Args:
        df: DataFrame with features to screen
        methods: List of methods to apply. Options:
                 'nan_ratio', 'variance', 'stationarity', 
                 'correlation_pruning', 'near_constant'
                 If None, applies all methods.
        min_variance: Minimum variance threshold (default 0.001)
        max_nan_ratio: Maximum allowed NaN ratio (default 0.3)
        corr_threshold: Correlation threshold for pruning (default 0.9)
        stationarity_pvalue: P-value threshold for ADF test (default 0.05)
        min_unique_ratio: Minimum unique value ratio (default 0.01)
        verbose: Print screening summary
    
    Returns:
        Tuple of (selected_feature_names, screening_stats)
    """
    if methods is None:
        methods = ["nan_ratio", "variance", "stationarity", "correlation_pruning", "near_constant"]
    
    methods = [str(m).strip().lower() for m in methods]
    
    base_cols = {"open", "high", "low", "close", "volume", "date", "datetime", "timestamp"}
    
    def _looks_like_id(name: str) -> bool:
        n = name.strip().lower()
        if not n or n.startswith("unnamed"):
            return True
        if n in {"instrument_id", "publisher_id", "rtype", "symbol", "ts_event", "id"}:
            return True
        if n.endswith("_id") or n.startswith("id_"):
            return True
        return False
    
    feature_cols = [c for c in df.columns if c.lower() not in base_cols and not _looks_like_id(str(c))]
    if not feature_cols:
        return [], {"initial_features": 0, "final_features": 0, "dropped": {}}
    
    stats = {}
    for col in feature_cols:
        series = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if series.isna().all():
            continue
        first_valid = series.first_valid_index()
        series_eval = series if first_valid is None else series.loc[first_valid:]
        nan_ratio = float(series_eval.isna().mean())
        variance = float(series_eval.var()) if nan_ratio < 1 else 0.0
        unique_ratio = float(series_eval.nunique(dropna=True) / max(len(series_eval), 1))
        stats[col] = {"nan_ratio": nan_ratio, "variance": variance, "unique_ratio": unique_ratio}
    
    candidates = list(stats.keys())
    dropped = {"nan_ratio": [], "variance": [], "near_constant": [], "stationarity": [], "correlation": []}
    
    if "nan_ratio" in methods:
        new_candidates = [c for c in candidates if stats[c]["nan_ratio"] <= max_nan_ratio]
        dropped["nan_ratio"] = [c for c in candidates if c not in new_candidates]
        candidates = new_candidates
    
    if "variance" in methods:
        new_candidates = [c for c in candidates if stats[c]["variance"] >= min_variance]
        dropped["variance"] = [c for c in candidates if c not in new_candidates]
        candidates = new_candidates
    
    if "near_constant" in methods:
        new_candidates = [c for c in candidates if stats[c]["unique_ratio"] >= min_unique_ratio]
        dropped["near_constant"] = [c for c in candidates if c not in new_candidates]
        candidates = new_candidates
    
    if "stationarity" in methods and candidates:
        try:
            from statsmodels.tsa.stattools import adfuller
            stationary = []
            for col in candidates:
                vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
                if len(vals) < 50:
                    continue
                try:
                    pval = float(adfuller(vals, maxlag=1, regression="c", autolag=None)[1])
                except Exception:
                    continue
                if pval <= stationarity_pvalue:
                    stationary.append(col)
                else:
                    dropped["stationarity"].append(col)
            candidates = stationary
        except ImportError:
            if verbose:
                print("Warning: statsmodels not available; stationarity filter skipped")
    
    if "correlation_pruning" in methods and len(candidates) > 1:
        Xc = df[candidates].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        Xc = Xc.fillna(Xc.median()).fillna(0.0)
        corr = Xc.corr().abs()
        pruned: List[str] = []
        for col in candidates:
            drop = False
            for prev in pruned:
                if corr.loc[col, prev] > corr_threshold:
                    drop = True
                    dropped["correlation"].append(col)
                    break
            if not drop:
                pruned.append(col)
        candidates = pruned
    
    screening_results = {
        "initial_features": len(feature_cols),
        "final_features": len(candidates),
        "dropped": dropped,
        "stats": stats,
        "methods_applied": methods,
        "params": {
            "min_variance": min_variance,
            "max_nan_ratio": max_nan_ratio,
            "corr_threshold": corr_threshold,
            "stationarity_pvalue": stationarity_pvalue,
            "min_unique_ratio": min_unique_ratio,
        }
    }
    
    if verbose:
        total_dropped = sum(len(v) for v in dropped.values())
        print(f"Feature screening: {len(feature_cols)} -> {len(candidates)} features "
              f"({total_dropped} dropped)")
        for method, cols in dropped.items():
            if cols:
                print(f"  - {method}: dropped {len(cols)} features")
    
    return candidates, screening_results


def apply_feature_screening(
    df: pd.DataFrame,
    methods: Optional[List[str]] = None,
    min_variance: float = 0.001,
    max_nan_ratio: float = 0.3,
    corr_threshold: float = 0.9,
    stationarity_pvalue: float = 0.05,
    min_unique_ratio: float = 0.01,
    verbose: bool = True
) -> Tuple[pd.DataFrame, Dict]:
    """
    Screen features and return filtered DataFrame.
    
    Args:
        df: Input DataFrame
        methods: List of screening methods (see screen_features)
        min_variance: Minimum variance threshold
        max_nan_ratio: Maximum NaN ratio
        corr_threshold: Correlation threshold
        stationarity_pvalue: ADF test p-value threshold
        min_unique_ratio: Minimum unique ratio
        verbose: Print summary
    
    Returns:
        Tuple of (filtered_df, screening_results)
    """
    selected_cols, results = screen_features(
        df=df,
        methods=methods,
        min_variance=min_variance,
        max_nan_ratio=max_nan_ratio,
        corr_threshold=corr_threshold,
        stationarity_pvalue=stationarity_pvalue,
        min_unique_ratio=min_unique_ratio,
        verbose=verbose
    )
    
    keep_cols = ['date'] if 'date' in df.columns else []
    keep_cols.extend(selected_cols)
    
    return df[keep_cols].copy(), results


class TimeAwareScaler:
    """
    Z-score scaler that enforces temporal awareness to prevent data leakage.
    Fit statistics are computed only on training data (up to fit_end_index),
    then applied to transform both training and future data.
    """

    def __init__(self):
        self.means_ = None
        self.stds_ = None
        self.feature_names_ = None
        self.is_fitted_ = False

    def fit(self, data: np.ndarray, feature_names: Optional[List[str]] = None) -> 'TimeAwareScaler':
        """Compute mean and std from training data only."""
        self.means_ = np.nanmean(data, axis=0)
        self.stds_ = np.nanstd(data, axis=0)
        # Prevent division by zero
        self.stds_[self.stds_ == 0] = 1.0
        self.feature_names_ = feature_names
        self.is_fitted_ = True
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Transform data using previously fitted statistics."""
        if not self.is_fitted_:
            raise RuntimeError("TimeAwareScaler must be fit before transform")
        scaled = (data - self.means_) / self.stds_
        # Replace any remaining NaN/Inf
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
        return scaled

    def fit_transform(self, data: np.ndarray, feature_names: Optional[List[str]] = None) -> np.ndarray:
        """Fit and transform in one step (use only on training data)."""
        self.fit(data, feature_names)
        return self.transform(data)

    def get_params(self) -> Dict:
        """Return fitted parameters for persistence."""
        if not self.is_fitted_:
            return {}
        return {
            'means': self.means_.tolist(),
            'stds': self.stds_.tolist(),
            'feature_names': self.feature_names_
        }


class DataIngestionPreprocessing:
    """Combines data ingestion (Step 1) and preprocessing (Step 2)"""

    # Publication lags for FRED series — how many days after the reference
    # period ends before the data is actually released.  Models should only
    # see values that were publicly available on each date.
    FRED_PUBLICATION_LAGS = {
        'gdp':                pd.DateOffset(months=1),    # ~1 month after quarter end
        'unemployment':       pd.DateOffset(days=7),      # ~1 week after month end
        'cpi':                pd.DateOffset(days=14),     # ~2 weeks after month end
        'pce':                pd.DateOffset(months=1),    # ~1 month after month end
        'fed_funds':          pd.DateOffset(days=1),      # next business day
        'treasury_30y':       pd.DateOffset(days=1),
        'treasury_10y':       pd.DateOffset(days=1),
        'treasury_5y':        pd.DateOffset(days=1),
        'treasury_2y':        pd.DateOffset(days=1),
        'industrial_prod':    pd.DateOffset(days=16),     # ~16 days after month end
        'retail_sales':       pd.DateOffset(days=14),
        'consumer_sentiment': pd.DateOffset(days=0),      # released same day (survey)
        'm2_money':           pd.DateOffset(days=21),     # ~3 weeks lag
        'housing_starts':     pd.DateOffset(days=18),
    }

    def __init__(self):
        load_dotenv()

        # Create directories
        self.raw_snapshot_dir = "raw_snapshots"
        self.processed_snapshot_dir = "processed_snapshots"
        os.makedirs(self.raw_snapshot_dir, exist_ok=True)
        os.makedirs(self.processed_snapshot_dir, exist_ok=True)

        self.transform_params = {}

        # FRED API configuration
        self.fred_api_key = os.getenv('FRED_API_KEY', 'demo_key')
        
        # Define FRED series to always fetch
        self.fred_series = {
            'gdp': 'GDP',
            'unemployment': 'UNRATE', 
            'cpi': 'CPIAUCSL',
            'pce': 'PCE',
            'fed_funds': 'DFF',
            'treasury_30y': 'DGS30',         # Daily
            'treasury_10y': 'DGS10',         # Daily
            'treasury_5y': 'DGS5',           # Daily
            'treasury_2y': 'DGS2',           # Daily
            'industrial_prod': 'INDPRO',
            'retail_sales': 'RSXFS',
            'consumer_sentiment': 'UMCSENT',
            'm2_money': 'M2SL',
            'housing_starts': 'HOUST'
        }
        
        # Define market tickers to always fetch
        self.market_tickers = {
            'spy': 'SPY',
            'es': 'ES=F',  # E-mini S&P futures
            'nq': 'NQ=F',  # E-mini Nasdaq futures
            'vix': '^VIX',
            'dxy': 'DX-Y.NYB',  # Dollar index
            'tlt': 'TLT',  # 20+ year treasuries
            'gld': 'GLD',  # Gold
            'uso': 'USO'   # Oil
        }
    
    def ingest_and_preprocess(self, window_start: str, window_end: str,
                            user_csv_path: Optional[str] = None,
                            use_demo_data: bool = False,
                            selected_fred_series: Optional[List[str]] = None,
                            fred_selection_mode: str = "All",
                            nan_strategy: str = "auto",
                            use_feature_screening: bool = False,
                            screening_methods: Optional[List[str]] = None,
                            screening_min_variance: float = 0.001,
                            screening_max_nan_ratio: float = 0.3,
                            screening_corr_threshold: float = 0.9,
                            screening_stationarity_pvalue: float = 0.05,
                            screening_min_unique_ratio: float = 0.01) -> Tuple[pd.DataFrame, np.ndarray, Dict]:
        """
        Ingest data from multiple sources and preprocess.
        
        Returns:
            Tuple of (processed_df, winsorized_tensor, preprocessing_metadata)
            - processed_df: Raw data aligned to processed rows
            - winsorized_tensor: Winsorized but NOT z-score normalized
            - preprocessing_metadata: Dict with NaN handler state, screening results, etc.
        
        Args:
            window_start: Start date
            window_end: End date
            user_csv_path: Optional path to user CSV
            use_demo_data: Use synthetic demo data
            selected_fred_series: FRED series to include/exclude
            fred_selection_mode: 'All', 'Include only selected', 'Exclude selected'
            nan_strategy: NaN handling strategy ('auto', 'ffill_median', 'zero', 'drop_rows')
            use_feature_screening: Whether to apply feature screening
            screening_methods: List of screening methods to apply
            screening_min_variance: Minimum variance threshold for screening
            screening_max_nan_ratio: Maximum NaN ratio for screening
            screening_corr_threshold: Correlation threshold for screening
            screening_stationarity_pvalue: ADF p-value threshold for screening
            screening_min_unique_ratio: Minimum unique ratio for screening
        """
        preprocessing_metadata = {
            "nan_strategy": nan_strategy,
            "nan_handler_state": None,
            "feature_screening": None,
        }
        # Step 1: Collect data from all sources with validation
        all_data = []

        # Always fetch FRED data
        fred_data = self._fetch_fred_data(
            window_start,
            window_end,
            selected_series=selected_fred_series,
            selection_mode=fred_selection_mode
        )
        fred_data = self._validate_and_clean_data(fred_data, "FRED")
        if not fred_data.empty:
            all_data.append(fred_data)

        # Always fetch market OHLCV data
        market_data = self._fetch_market_data(window_start, window_end)
        market_data = self._validate_and_clean_data(market_data, "Market")
        if not market_data.empty:
            all_data.append(market_data)

        # Add user CSV if provided
        if user_csv_path:
            try:
                user_data = self._load_user_csv(user_csv_path, window_start, window_end)
                user_data = self._validate_and_clean_data(user_data, "User CSV")
                if not user_data.empty:
                    all_data.append(user_data)
            except Exception as e:
                print(f"Warning: Could not load user CSV: {e}")

        # Use demo data if requested or if insufficient real data
        if use_demo_data or len(all_data) == 0:
            demo_data = self._generate_demo_data(window_start, window_end)
            demo_data = self._validate_and_clean_data(demo_data, "Demo")
            all_data = [demo_data]

        # Merge all data sources with improved logic
        if len(all_data) == 0:
            raise ValueError("No data available from any source")

        # Start with the dataset that has the most recent/complete date range
        # Usually market data is more complete
        if len(all_data) > 1:
            # Sort by date range completeness (prefer datasets with more recent data)
            all_data = sorted(all_data, key=lambda x: (x['date'].max(), len(x)), reverse=True)

        raw_df = all_data[0].copy()
        print(f"Base dataset: {raw_df.shape[0]} rows, {raw_df.shape[1]-1} features")

        for i, df in enumerate(all_data[1:], 1):
            before_cols = len(raw_df.columns)
            before_rows = len(raw_df)

            # Use inner join to only keep dates where we have data from both sources
            # This prevents the coverage issues
            raw_df = pd.merge(raw_df, df, on='date', how='inner', suffixes=('', f'_dup{i}'))

            # Remove duplicate columns
            dup_cols = [col for col in raw_df.columns if col.endswith(f'_dup{i}')]
            if dup_cols:
                raw_df = raw_df.drop(dup_cols, axis=1)

            after_cols = len(raw_df.columns)
            after_rows = len(raw_df)
            print(f"After merging source {i+1}: {after_rows} rows ({before_rows - after_rows} dropped), "
                  f"{after_cols - before_cols} new columns")

        # Apply optional FRED series filtering (for demo data or mixed sources)
        raw_df = self._filter_fred_columns(raw_df, selected_fred_series, fred_selection_mode)

        # Sort by date and filter to exact window
        raw_df = raw_df.sort_values('date')
        start_dt = pd.to_datetime(window_start)
        end_dt = pd.to_datetime(window_end)
        raw_df = raw_df[(raw_df['date'] >= start_dt) & (raw_df['date'] <= end_dt)]

        print(f"Final dataset: {raw_df.shape[0]} rows, {raw_df.shape[1]-1} features")

        # Check if we have enough data
        if len(raw_df) < 252:  # Less than 1 year of trading days
            print(f"Warning: Only {len(raw_df)} days of data available (less than 1 year)")
        
        # Validate coverage
        self._validate_coverage(raw_df)
        
        # Handle missing values with proper NaN handling
        processed_df = self._handle_missing_values(raw_df)
        
        # Fit NaN handler on the data
        nan_handler_state = fit_nan_handler(processed_df, nan_strategy)
        processed_df = transform_nan_handler(processed_df, nan_handler_state)
        preprocessing_metadata["nan_handler_state"] = nan_handler_state
        print(f"NaN handling: strategy='{nan_handler_state['nan_strategy']}', "
              f"all-NaN cols={len(nan_handler_state['all_nan_cols'])}")
        
        # Add technical indicators
        processed_df = self._add_technical_indicators(processed_df)
        
        # Apply feature screening if enabled
        if use_feature_screening:
            processed_df, screening_results = apply_feature_screening(
                df=processed_df,
                methods=screening_methods,
                min_variance=screening_min_variance,
                max_nan_ratio=screening_max_nan_ratio,
                corr_threshold=screening_corr_threshold,
                stationarity_pvalue=screening_stationarity_pvalue,
                min_unique_ratio=screening_min_unique_ratio,
                verbose=True
            )
            preprocessing_metadata["feature_screening"] = screening_results
        
        # Persist raw snapshot
        self._persist_raw_snapshot(processed_df, window_start, window_end)

        # Keep a copy before filtering for downstream use (e.g. Sharpe
        # calculation needs spy_returns which may be dropped for collinearity)
        raw_before_filtering = processed_df.copy()

        # Step 2: Preprocessing — stationarity and multicollinearity
        processed_df = self._test_and_enforce_stationarity(processed_df)
        processed_df = self._filter_multicollinearity(processed_df)

        # Step 3: Winsorize (no z-score — downstream handles scaling)
        winsorised_tensor = self._preprocess_data(processed_df, window_end)

        # Align raw copy to processed rows (differencing may drop rows)
        if 'date' in raw_before_filtering.columns and 'date' in processed_df.columns:
            keep_dates = set(processed_df['date'])
            raw_before_filtering = raw_before_filtering[
                raw_before_filtering['date'].isin(keep_dates)
            ].reset_index(drop=True)
        else:
            raw_before_filtering = raw_before_filtering.iloc[-len(processed_df):].reset_index(drop=True)

        return raw_before_filtering, winsorised_tensor, preprocessing_metadata
    
    def _get_fred_series_to_fetch(self, selected_series: Optional[List[str]],
                                  selection_mode: str) -> Dict[str, str]:
        """Filter FRED series based on optional selection."""
        if not selected_series or selection_mode == "All":
            return self.fred_series

        selected_set = set(selected_series)
        if selection_mode == "Include only selected":
            return {k: v for k, v in self.fred_series.items() if k in selected_set}
        if selection_mode == "Exclude selected":
            return {k: v for k, v in self.fred_series.items() if k not in selected_set}
        return self.fred_series

    def _filter_fred_columns(self, df: pd.DataFrame,
                             selected_series: Optional[List[str]],
                             selection_mode: str) -> pd.DataFrame:
        """Filter FRED-prefixed columns in a merged dataset."""
        if not selected_series or selection_mode == "All":
            return df

        fred_cols = [c for c in df.columns if c.startswith('fred_')]
        if not fred_cols:
            return df

        selected_cols = {f'fred_{k}' for k in selected_series}
        if selection_mode == "Include only selected":
            drop_cols = [c for c in fred_cols if c not in selected_cols]
        elif selection_mode == "Exclude selected":
            drop_cols = [c for c in fred_cols if c in selected_cols]
        else:
            drop_cols = []

        if drop_cols:
            df = df.drop(columns=drop_cols)
        return df

    def _fetch_fred_data(self, window_start: str, window_end: str,
                         selected_series: Optional[List[str]] = None,
                         selection_mode: str = "All") -> pd.DataFrame:
        """Fetch macroeconomic data from FRED with proper forward fill strategy"""
        series_to_fetch = self._get_fred_series_to_fetch(selected_series, selection_mode)
        if self.fred_api_key == 'demo_key':
            print("Using simulated FRED data (set FRED_API_KEY in .env for real data)")
            return self._simulate_fred_data(
                window_start, window_end, selected_series=list(series_to_fetch.keys())
            )
        
        try:
            all_series = {}
            failed_series = []

            # Create target date range (business days only)
            start_dt = pd.to_datetime(window_start)
            end_dt = pd.to_datetime(window_end)
            target_dates = pd.bdate_range(start=start_dt, end=end_dt, freq='B')

            fred = Fred(api_key=self.fred_api_key)

            for name, series_id in series_to_fetch.items():
                try:
                    # Fetch the raw data (with some buffer before start date for forward fill)
                    buffer_start = start_dt - pd.DateOffset(years=1)

                    series_data = fred.get_series(
                        series_id,
                        observation_start=buffer_start,
                        observation_end=end_dt
                    )

                    if series_data is not None and not series_data.empty:
                        # Remove NaN values
                        series_data = series_data.dropna()
                        
                        if len(series_data) > 0:
                            # Convert to DataFrame for resampling
                            temp_df = pd.DataFrame({
                                'date': series_data.index,
                                'value': series_data.values
                            })
                            temp_df['date'] = pd.to_datetime(temp_df['date'])
                            temp_df = temp_df.set_index('date').sort_index()

                            # Remove duplicate index entries (can occur with
                            # quarterly FRED series like GDP and PCE)
                            temp_df = temp_df[~temp_df.index.duplicated(keep='last')]

                            # Forward fill to target business days
                            resampled = temp_df.reindex(target_dates, method='ffill')

                            # Apply publication lag: shift the series forward so
                            # that on any date t the model only sees the value
                            # that was actually publicly available on date t.
                            pub_lag = self.FRED_PUBLICATION_LAGS.get(name, pd.DateOffset(days=0))
                            if pub_lag != pd.DateOffset(days=0):
                                resampled.index = resampled.index + pub_lag
                                # Shifting can create duplicate indices; keep last
                                resampled = resampled[~resampled.index.duplicated(keep='last')]
                                # Re-align to original target dates after shift
                                resampled = resampled.reindex(target_dates, method='ffill')

                            # Store the lag-adjusted series
                            all_series[f'fred_{name}'] = resampled['value']
                            
                            # Log the resampling info
                            original_count = len(series_data)
                            final_count = len(resampled.dropna())
                            print(f"  FRED {name}: {original_count} releases → {final_count} business days")
                        else:
                            failed_series.append(name)
                    else:
                        failed_series.append(name)
                        
                except Exception as e:
                    print(f"Could not fetch {name} ({series_id}): {str(e)}")
                    failed_series.append(name)
            
            if failed_series:
                print(f"Failed to fetch FRED series: {failed_series}")
            
            if all_series:
                # Create final DataFrame
                fred_df = pd.DataFrame(all_series, index=target_dates)
                fred_df = fred_df.reset_index()
                fred_df = fred_df.rename(columns={'index': 'date'})
                
                # Remove any rows where ALL FRED series are NaN
                # (this happens at the very beginning if no series have data yet)
                fred_cols = [col for col in fred_df.columns if col.startswith('fred_')]
                fred_df = fred_df.dropna(subset=fred_cols, how='all')
                
                print(f"FRED data forward-filled to {len(fred_df)} business days")
                return fred_df
                
        except Exception as e:
            print(f"FRED fetch error: {str(e)}")
        
        return None
    
    def _fetch_market_data(self, window_start: str, window_end: str) -> pd.DataFrame:
        """Fetch OHLCV data with proper business day alignment"""
        all_data = {}

        # Create target business day range
        start_dt = pd.to_datetime(window_start)
        end_dt = pd.to_datetime(window_end)
        target_dates = pd.bdate_range(start=start_dt, end=end_dt, freq='B')

        for name, ticker in self.market_tickers.items():
            try:
                # Download with proper error handling
                data = yf.download(
                    ticker,
                    start=window_start,
                    end=end_dt,
                    progress=False,
                    auto_adjust=True,
                    prepost=False,
                    threads=True
                )

                if data.empty:
                    print(f"No data returned for {ticker}")
                    continue

                # Handle MultiIndex columns if present
                if isinstance(data.columns, pd.MultiIndex):
                    data.columns = [col[0] if col[1] == ticker else f"{col[0]}_{col[1]}"
                                    for col in data.columns]

                # Ensure we have the expected columns
                expected_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
                available_cols = [col for col in expected_cols if col in data.columns]

                if not available_cols:
                    print(f"No expected columns found for {ticker}")
                    continue

                # Reindex to target business days with forward fill
                data = data.reindex(target_dates, method='ffill')

                # Add OHLCV data with proper naming
                for col in available_cols:
                    if col in data.columns:
                        all_data[f'{name}_{col.lower()}'] = data[col]

                # Add calculated features
                if 'Close' in data.columns:
                    close_prices = data['Close']

                    # Returns
                    filled_close = close_prices.ffill()
                    all_data[f'{name}_returns'] = filled_close.pct_change()

                    # Volatility, 20-day rolling
                    returns = filled_close.pct_change()
                    all_data[f'{name}_volatility'] = returns.rolling(20).std() * np.sqrt(252)

                    # RSI
                    all_data[f'{name}_rsi'] = self._calculate_rsi(filled_close)

            except Exception as e:
                print(f"Could not fetch {ticker}: {str(e)}")
                continue

        if all_data:
            market_df = pd.DataFrame(all_data, index=target_dates)
            market_df = market_df.reset_index()
            market_df = market_df.rename(columns={'index': 'date'})

            # Forward fill NaNs
            market_cols = [col for col in market_df.columns if col != 'date']
            market_df[market_cols] = market_df[market_cols].ffill()

            print(f"✓ Market data aligned to {len(market_df)} business days")
            return market_df

        return None
    
    def _validate_and_clean_data(self, df: pd.DataFrame, source_name: str) -> pd.DataFrame:
        """Validate and clean data from any source"""
        if df is None or df.empty:
            print(f"No data from {source_name}")
            return pd.DataFrame()
        
        # Ensure date column exists
        if 'date' not in df.columns:
            if df.index.name in ['Date', 'DATE', 'date'] or isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index()
                df = df.rename(columns={df.columns[0]: 'date'})
            else:
                print(f"Warning: No date column found in {source_name}")
                return pd.DataFrame()
        
        # Ensure date is datetime
        try:
            df['date'] = pd.to_datetime(df['date'])
        except Exception as e:
            print(f"Could not convert date column in {source_name}: {e}")
            return pd.DataFrame()
        
        # Remove any non-numeric columns except date
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'date' not in numeric_cols:
            numeric_cols = ['date'] + numeric_cols
        
        df = df[numeric_cols]
        
        # Remove columns that are all NaN
        df = df.dropna(axis=1, how='all')
        
        # Sort by date
        df = df.sort_values('date')
        
        print(f"Validated {source_name}: {df.shape[0]} rows, {df.shape[1]-1} features")
        
        return df
    
    def _load_user_csv(self, csv_path: str, window_start: str, window_end: str) -> pd.DataFrame:
        """Load user-provided CSV data"""
        df = pd.read_csv(csv_path)
        
        # Find date column
        date_cols = [col for col in df.columns if 'date' in col.lower()]
        if date_cols:
            date_col = date_cols[0]
            df['date'] = pd.to_datetime(df[date_col])
            if date_col != 'date':
                df = df.drop(date_col, axis=1)
        else:
            # Assume first column is date
            df.columns = ['date'] + list(df.columns[1:])
            df['date'] = pd.to_datetime(df['date'])
        
        # Filter to window
        start_dt = pd.to_datetime(window_start)
        end_dt = pd.to_datetime(window_end)
        df = df[(df['date'] >= start_dt) & (df['date'] <= end_dt)]
        
        # Prefix user columns to avoid conflicts
        user_cols = [col for col in df.columns if col != 'date']
        rename_dict = {col: f'user_{col}' for col in user_cols}
        df = df.rename(columns=rename_dict)
        
        return df
    
    def _simulate_fred_data(self, window_start: str, window_end: str,
                            selected_series: Optional[List[str]] = None) -> pd.DataFrame:
        """Simulate FRED-like macro data for demo purposes"""
        dates = pd.date_range(start=window_start, end=window_end, freq='D')
        n_days = len(dates)
        
        # Simulate macro indicators with realistic patterns
        data = {
            'date': dates,
            'fred_gdp': 2 + 0.03 * np.sin(np.arange(n_days) * 2 * np.pi / 365) + np.random.normal(0, 0.1, n_days),
            'fred_unemployment': 5 + 2 * np.sin(np.arange(n_days) * 2 * np.pi / 1000) + np.random.normal(0, 0.2, n_days),
            'fred_cpi': 2 + 0.5 * np.sin(np.arange(n_days) * 2 * np.pi / 365) + np.cumsum(np.random.normal(0, 0.01, n_days)),
            'fred_fed_funds': 2 + np.sin(np.arange(n_days) * 2 * np.pi / 500) + np.random.normal(0, 0.1, n_days),
            'fred_industrial_prod': 100 + 5 * np.sin(np.arange(n_days) * 2 * np.pi / 250) + np.random.normal(0, 1, n_days)
        }

        # Add generic series for any missing FRED keys
        for key in self.fred_series.keys():
            col = f'fred_{key}'
            if col not in data:
                base = np.random.uniform(1.0, 5.0)
                seasonal = 0.2 * np.sin(np.arange(n_days) * 2 * np.pi / 365)
                noise = np.cumsum(np.random.normal(0, 0.01, n_days))
                data[col] = base + seasonal + noise

        df = pd.DataFrame(data)
        if selected_series:
            keep_cols = ['date'] + [f'fred_{k}' for k in selected_series]
            keep_cols = [c for c in keep_cols if c in df.columns]
            df = df[keep_cols]
        return df
    
    def _generate_demo_data(self, window_start: str, window_end: str) -> pd.DataFrame:
        """Generate complete demo dataset with regime-like patterns"""
        dates = pd.date_range(start=window_start, end=window_end, freq='D')
        n_days = len(dates)
        
        # Generate regime sequence
        regime_sequence = []
        current_regime = 0
        regime_duration = 0
        
        for i in range(n_days):
            if regime_duration > np.random.poisson(100):  # Average 100 days per regime
                current_regime = np.random.choice([0, 1, 2])
                regime_duration = 0
            regime_sequence.append(current_regime)
            regime_duration += 1
        
        regime_sequence = np.array(regime_sequence)
        
        # Base data
        data = {'date': dates}
        
        # Regime-dependent features
        regime_means = {
            0: {'return': 0.0001, 'vol': 0.15},  # Normal
            1: {'return': 0.0005, 'vol': 0.10},  # Bull
            2: {'return': -0.0003, 'vol': 0.25}  # Bear
        }
        
        # Market data
        returns = np.array([regime_means[r]['return'] + np.random.normal(0, regime_means[r]['vol']/np.sqrt(252)) 
                           for r in regime_sequence])
        prices = 100 * np.exp(np.cumsum(returns))
        
        data['spy_close'] = prices
        data['spy_returns'] = returns
        data['spy_volatility'] = pd.Series(returns).rolling(20).std() * np.sqrt(252)
        
        # VIX-like
        data['vix_close'] = 15 + 10 * (regime_sequence == 2) + np.random.normal(0, 3, n_days)
        
        # Macro features
        data['fred_unemployment'] = 5 + 2 * (regime_sequence == 2) - (regime_sequence == 1) + np.random.normal(0, 0.5, n_days)
        data['fred_gdp'] = 2 + 2 * (regime_sequence == 1) - 3 * (regime_sequence == 2) + np.random.normal(0, 0.5, n_days)
        data['fred_cpi'] = 2 + 0.5 * np.sin(np.arange(n_days) * 2 * np.pi / 365) + np.random.normal(0, 0.3, n_days)
        
        # Technical indicators
        data['spy_rsi'] = 50 + 20 * (regime_sequence == 1) - 20 * (regime_sequence == 2) + np.random.normal(0, 10, n_days)
        
        # Ensure no negative values where inappropriate
        data['vix_close'] = np.maximum(data['vix_close'], 5)
        data['spy_rsi'] = np.clip(data['spy_rsi'], 0, 100)
        
        df = pd.DataFrame(data)
        
        # Fill NaNs from rolling calculations
        df = df.bfill().ffill()
        
        # Final check - fill any remaining NaNs with column mean
        for col in df.columns:
            if col != 'date' and df[col].isna().any():
                df[col] = df[col].fillna(df[col].mean())
        
        return df
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators to market data"""
        df = df.copy()
        
        # For each ticker with close price, add indicators
        close_cols = [col for col in df.columns if col.endswith('_close') and not col.startswith('user_')]
        
        for close_col in close_cols:
            ticker = close_col.replace('_close', '')
            
            if f'{ticker}_close' in df.columns:
                # RSI
                df[f'{ticker}_rsi'] = self._calculate_rsi(df[f'{ticker}_close'])
                
                # Moving averages
                df[f'{ticker}_ma20'] = df[f'{ticker}_close'].rolling(20).mean()
                df[f'{ticker}_ma50'] = df[f'{ticker}_close'].rolling(50).mean()
                
                # Bollinger bands
                ma20 = df[f'{ticker}_ma20']
                std20 = df[f'{ticker}_close'].rolling(20).std()
                df[f'{ticker}_bb_upper'] = ma20 + 2 * std20
                df[f'{ticker}_bb_lower'] = ma20 - 2 * std20
        
        # Term structure if we have yields
        if 'tlt_returns' in df.columns and 'spy_returns' in df.columns:
            df['term_spread'] = df['tlt_returns'] - df['spy_returns'].rolling(20).mean()
        
        # Fill NaN values created by rolling calculations
        # Forward fill first, then backward fill for any remaining at the start
        df = df.ffill().bfill()
        
        # For any remaining NaNs, fill with column mean
        for col in df.columns:
            if col != 'date' and df[col].isna().any():
                df[col] = df[col].fillna(df[col].mean())
        
        return df
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _validate_coverage(self, df: pd.DataFrame) -> None:
        """Validate coverage with different thresholds for different data types"""
        coverage_threshold = 0.97
        macro_threshold = 0.70  # Relaxed threshold for macro data

        for col in df.columns:
            if col == 'date':
                continue

            coverage = df[col].notna().sum() / len(df)

            # Use relaxed threshold for FRED macro data
            if col.startswith('fred_'):
                threshold = macro_threshold
                data_type = "macro"
            else:
                threshold = coverage_threshold
                data_type = "market"

            if coverage < threshold:
                print(f"Warning: {data_type} series '{col}' has {coverage:.1%} coverage, "
                      f"below {threshold:.0%} threshold")

                # Only raise error for market data with very low coverage
                if not col.startswith('fred_') and coverage < 0.50:
                    raise ValueError(
                        f"Market series '{col}' has {coverage:.1%} coverage, "
                        f"below minimum 50% threshold"
                    )
            else:
                print(f"✓ {col}: {coverage:.1%} coverage")
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Forward-fill ≤ 3 consecutive NaNs and drop rows with wider gaps"""
        df = df.copy()
        
        # First, forward fill up to 3 consecutive NaNs
        for col in df.columns:
            if col == 'date':
                continue
            df[col] = df[col].ffill(limit=3)
        
        # Check how many NaNs remain
        nan_counts = df.isna().sum()
        if nan_counts.any():
            print(f"NaN counts before dropping rows:")
            for col, count in nan_counts[nan_counts > 0].items():
                print(f"  {col}: {count} NaNs")
        
        # Drop rows with remaining NaNs
        before_rows = len(df)
        df = df.dropna()
        after_rows = len(df)
        
        if after_rows < before_rows:
            print(f"Dropped {before_rows - after_rows} rows with missing values")
            
        # Ensure we still have enough data
        if len(df) < 100:
            raise ValueError(f"Only {len(df)} rows remaining after cleaning. Need at least 100 rows.")
        
        return df
    
    def _persist_raw_snapshot(self, df: pd.DataFrame, 
                            window_start: str, window_end: str) -> str:
        """Persist the data snapshot"""
        content_hash = hashlib.sha256(
            df.to_csv(index=False).encode()
        ).hexdigest()[:16]
        
        filename = f"raw_snapshot_{window_start}_{window_end}_{content_hash}.pkl"
        filepath = os.path.join(self.raw_snapshot_dir, filename)
        
        snapshot = {
            'data': df,
            'window_start': window_start,
            'window_end': window_end,
            'created_at': datetime.now().isoformat(),
            'content_hash': content_hash,
            'feature_list': [col for col in df.columns if col != 'date']
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(snapshot, f)
        
        return filepath
    
    def _test_and_enforce_stationarity(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run ADF test on each numeric column.  Non-stationary features
        (p > 0.05) are first-differenced.  Stores which features were
        differenced for reproducibility.
        """
        try:
            from statsmodels.tsa.stattools import adfuller
        except ImportError:
            print("Warning: statsmodels not installed — skipping stationarity test. "
                  "Install with: pip install statsmodels")
            return df

        df = df.copy()
        self.differenced_features = []

        numeric_cols = [c for c in df.columns if c != 'date']
        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) < 30:
                continue
            try:
                result = adfuller(series, maxlag=min(20, len(series) // 5),
                                  autolag='AIC')
                p_value = result[1]
                if p_value > 0.05:
                    df[col] = df[col].diff()
                    self.differenced_features.append(col)
            except Exception:
                continue

        if self.differenced_features:
            print(f"Differenced {len(self.differenced_features)} non-stationary features: "
                  f"{self.differenced_features[:5]}{'...' if len(self.differenced_features) > 5 else ''}")
            # Drop the first row (NaN from differencing)
            df = df.iloc[1:].reset_index(drop=True)

        return df

    def _filter_multicollinearity(self, df: pd.DataFrame,
                                   threshold: float = 0.95) -> pd.DataFrame:
        """
        Drop features with pairwise |correlation| > threshold, keeping
        the higher-variance feature.  Prevents distorted SHAP values and
        inflated feature counts.
        """
        numeric_cols = [c for c in df.columns if c != 'date']
        if len(numeric_cols) < 2:
            return df

        corr = df[numeric_cols].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

        to_drop = set()
        for col in upper.columns:
            highly_correlated = upper.index[upper[col] > threshold].tolist()
            for hc in highly_correlated:
                if hc in to_drop or col in to_drop:
                    continue
                # Keep the one with higher variance
                if df[col].var() >= df[hc].var():
                    to_drop.add(hc)
                else:
                    to_drop.add(col)

        if to_drop:
            print(f"Dropped {len(to_drop)} highly correlated features (|r| > {threshold}): "
                  f"{list(to_drop)[:5]}{'...' if len(to_drop) > 5 else ''}")
            df = df.drop(columns=list(to_drop))

        return df

    def _preprocess_data(self, df: pd.DataFrame, window_end: str) -> np.ndarray:
        """
        Winsorise data and return as numpy tensor.
        Z-score normalization is NOT applied here — it must be done
        downstream with TimeAwareScaler using proper temporal splits
        to prevent data leakage.
        """
        # Separate date column
        if 'date' in df.columns:
            dates = df['date']
            numeric_df = df.drop('date', axis=1)
        else:
            numeric_df = df
            dates = None

        # Final check for NaNs before processing
        if numeric_df.isna().any().any():
            print("Warning: NaN values detected before preprocessing. Filling with column means.")
            for col in numeric_df.columns:
                if numeric_df[col].isna().any():
                    numeric_df[col] = numeric_df[col].fillna(numeric_df[col].mean())

        # Winsorise at 0.1% and 99.9% quantiles
        winsorised_df = numeric_df.copy()
        for col in numeric_df.columns:
            q_low = numeric_df[col].quantile(0.001)
            q_high = numeric_df[col].quantile(0.999)
            winsorised_df[col] = numeric_df[col].clip(lower=q_low, upper=q_high)

        winsorised_tensor = winsorised_df.values.astype(np.float64)

        # Final check for NaN/Inf in tensor
        if np.isnan(winsorised_tensor).any() or np.isinf(winsorised_tensor).any():
            print("Warning: NaN or Inf detected in tensor. Replacing with 0.")
            winsorised_tensor = np.nan_to_num(winsorised_tensor, nan=0.0, posinf=0.0, neginf=0.0)

        # Store feature names
        self.feature_names = list(winsorised_df.columns)

        return winsorised_tensor
    


@dataclass
class GMMCandidate:
    """Container for GMM candidate results with complete implementation"""
    k: int
    log_likelihood: float
    bic: float
    icl: float
    aic: float
    labels: np.ndarray
    posterior_probs: np.ndarray
    model: GaussianMixture
    converged: bool
    n_iter: int


class GMMFittingSelection:
    """Complete GMM implementation with proper BIC/ICL selection"""
    
    def __init__(self, k_min: int = 1, k_max: int = 10, random_seed: int = 42):
        self.k_min = k_min
        self.k_max = k_max
        self.random_seed = random_seed
        self.bootstrap_samples = 500
        self.ari_threshold = 0.60
        self.bootstrap_min_convergence = 0.80
        self.max_flip_rate = None
        self.min_median_run_length = None
        self.min_regime_share = None
        self.use_pca = False
        self.pca_variance_threshold = 0.95
        self.pca_max_components = None
        self.pca_min_components = 2
        self.pca_component_selection = "variance_threshold"
        self.pca_cv_splits = 3
        self.pca_cv_n_init = 10
        self.pca_cv_max_iter = 300
        self.pca_icl_n_init = 10
        self.pca_icl_max_iter = 500
        self.pca_model = None
        self._pca_metadata = {'enabled': False}
        
        # GMM parameters
        self.n_init = 100  # Number of initializations as specified
        self.max_iter = 1000
        self.covariance_type = 'full'
        self.reg_covar = 1e-6
        
        # Bootstrap GMM parameters (defaults; can be overridden)
        self.bootstrap_n_init = 50
        self.bootstrap_max_iter = self.max_iter
        self.bootstrap_tol = 1e-3
        
        # Create directories
        self.candidates_dir = "gmm_candidates"
        self.results_dir = "selection_results"
        self.labels_dir = "regime_labels"
        os.makedirs(self.candidates_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.labels_dir, exist_ok=True)
    
    def fit_and_select(
        self,
        tensor: np.ndarray,
        window_end: str,
        force_k: Optional[int] = None
    ) -> Tuple[int, Dict, Dict[int, GMMCandidate], np.ndarray]:
        """
        Fit GMM(s) and return (k_star, metadata, all_candidates, posteriors).
        The input tensor is winsorized but unscaled — we z-score normalize
        it here for GMM fitting (unsupervised, so full-window scaling is fine).
        """
        # Scale the tensor for GMM fitting
        self._gmm_scaler = TimeAwareScaler()
        scaled_tensor = self._gmm_scaler.fit_transform(tensor)

        if self.use_pca:
            scaled_tensor = self._apply_pca(scaled_tensor)
        else:
            self._pca_metadata = {'enabled': False}

        # 1.  Forced-k path  → fit ONE model, skip auto-selection
        if force_k is not None:
            print(f"Forced k={force_k}: fitting only that model.")
            candidate = self._fit_single_gmm_complete(scaled_tensor, force_k)
            candidates = {force_k: candidate}

            k_star, selection_metadata = self._force_selection(
                candidates, scaled_tensor, window_end, force_k
            )

            # nothing else to pick, so continue with post-processing
        else:

            # 2.  Normal path  → fit full grid, then choose k*
            print(f"Fitting GMMs for k={self.k_min} to k={self.k_max}...")
            candidates = self._fit_all_gmm_candidates(scaled_tensor, window_end)

            print("Selecting optimal k using ICL criterion...")
            k_star, selection_metadata = self._select_optimal_k_icl(
                candidates, scaled_tensor, window_end
            )

        
        posterior_probs = candidates[k_star].posterior_probs
        self._persist_regime_outputs(candidates[k_star], window_end, selection_metadata)

        return k_star, selection_metadata, candidates, posterior_probs

    
    def _fit_all_gmm_candidates(self, tensor: np.ndarray, window_end: str) -> Dict[int, GMMCandidate]:
        """Fit GMMs for all k values"""
        print(f"Fitting of GMMs for k={self.k_min} to k={self.k_max}...")

        candidates = parallel_gmm_grid_search_safe(
            tensor=tensor,
            k_min=self.k_min,
            k_max=self.k_max,
            n_init=self.n_init,
            max_iter=self.max_iter,
            covariance_type=self.covariance_type,
            reg_covar=self.reg_covar,
            random_seed=self.random_seed,
            window_end=window_end
        )

        # Log results
        for k, candidate in candidates.items():
            print(f"  k={k}: Log-likelihood={candidate.log_likelihood:.2f}, "
                  f"BIC={candidate.bic:.2f}, ICL={candidate.icl:.2f}, "
                  f"Converged={candidate.converged}")

            self._serialise_candidate(candidate, window_end)

        return candidates
    
    def _fit_single_gmm_complete(self, tensor: np.ndarray, k: int) -> GMMCandidate:
        """Fit a single GMM with complete implementation"""
        # Initialize and fit GMM
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=self.covariance_type,
            n_init=self.n_init,  # 100 restarts as specified
            random_state=self.random_seed,
            max_iter=self.max_iter,
            init_params='kmeans',
            reg_covar=self.reg_covar,
            warm_start=False
        )
        
        # Fit the model
        gmm.fit(tensor)
        
        # Get predictions and probabilities
        labels = gmm.predict(tensor)
        posterior_probs = gmm.predict_proba(tensor)
        
        # Calculate metrics
        n_samples = len(tensor)
        n_features = tensor.shape[1]
        
        # Log-likelihood
        log_likelihood = gmm.score_samples(tensor).sum()
        
        # BIC = -2 * log_likelihood + k * log(n)
        n_parameters = self._count_gmm_parameters(k, n_features)
        bic = -2 * log_likelihood + n_parameters * np.log(n_samples)
        
        # AIC = -2 * log_likelihood + 2 * k
        aic = -2 * log_likelihood + 2 * n_parameters
        
        # ICL = BIC - 2 * entropy(classification)
        # Entropy measures uncertainty in cluster assignments
        entropy = 0.0
        for i in range(n_samples):
            for j in range(k):
                if posterior_probs[i, j] > 0:
                    entropy -= posterior_probs[i, j] * np.log(posterior_probs[i, j])
        
        icl = bic - 2 * entropy
        
        return GMMCandidate(
            k=k,
            log_likelihood=log_likelihood,
            bic=bic,
            icl=icl,
            aic=aic,
            labels=labels,
            posterior_probs=posterior_probs,
            model=gmm,
            converged=gmm.converged_,
            n_iter=gmm.n_iter_
        )
    
    def _count_gmm_parameters(self, k: int, n_features: int) -> int:
        """Count number of parameters in GMM with full covariance"""
        # Means: k * n_features
        # Covariances (full): k * n_features * (n_features + 1) / 2
        # Weights: k - 1 (sum to 1 constraint)
        n_means = k * n_features
        n_cov = k * n_features * (n_features + 1) // 2
        n_weights = k - 1
        
        return n_means + n_cov + n_weights

    def _apply_pca(self, tensor: np.ndarray) -> np.ndarray:
        """Apply PCA to reduce dimensionality before GMM fitting."""
        n_features = tensor.shape[1]
        if n_features <= 1:
            self._pca_metadata = {'enabled': False, 'reason': 'n_features<=1'}
            return tensor

        max_components = n_features
        if self.pca_max_components is not None:
            max_components = min(max_components, int(self.pca_max_components))
        min_components = max(1, min(self.pca_min_components, max_components))

        if self.pca_component_selection == "cv_stability":
            n_components, selection_meta = self._select_pca_components_cv(
                tensor, min_components, max_components
            )
        elif self.pca_component_selection == "icl":
            n_components, selection_meta = self._select_pca_components_icl(
                tensor, min_components, max_components
            )
        else:
            n_components, selection_meta = self._select_pca_components_by_variance(
                tensor, min_components, max_components
            )

        self.pca_model = PCA(n_components=n_components, svd_solver='full')
        transformed = self.pca_model.fit_transform(tensor)

        self._pca_metadata = {
            'enabled': True,
            'n_components': int(n_components),
            'variance_threshold': float(self.pca_variance_threshold),
            'explained_variance_ratio': self.pca_model.explained_variance_ratio_.tolist(),
            'cumulative_variance': float(np.sum(self.pca_model.explained_variance_ratio_)),
            'original_n_features': int(n_features),
            'selection_method': self.pca_component_selection,
            'selection_details': selection_meta
        }

        print(
            f"PCA enabled: {n_components}/{n_features} components "
            f"({self._pca_metadata['cumulative_variance']:.3f} variance)"
        )

        return transformed

    def _select_pca_components_by_variance(self, tensor: np.ndarray,
                                           min_components: int,
                                           max_components: int) -> Tuple[int, Dict]:
        pca_full = PCA(svd_solver='full')
        pca_full.fit(tensor)
        cumulative = np.cumsum(pca_full.explained_variance_ratio_)
        n_components = int(np.searchsorted(cumulative, self.pca_variance_threshold) + 1)
        n_components = max(min_components, min(n_components, max_components))
        return n_components, {
            'method': 'variance_threshold',
            'cumulative_variance': cumulative.tolist()
        }

    def _compute_icl(self, gmm: GaussianMixture, tensor: np.ndarray) -> float:
        """Compute ICL for a fitted GMM on tensor."""
        n_samples, n_features = tensor.shape
        log_likelihood = gmm.score_samples(tensor).sum()
        n_parameters = self._count_gmm_parameters(gmm.n_components, n_features)
        bic = -2 * log_likelihood + n_parameters * np.log(n_samples)

        posteriors = gmm.predict_proba(tensor)
        clipped = np.clip(posteriors, 1e-10, 1.0)
        entropy = -np.sum(posteriors * np.log(clipped))
        icl = bic - 2 * entropy
        return float(icl)

    def _fit_gmm_for_pca(self, tensor: np.ndarray, k: int,
                         n_init: int, max_iter: int) -> Optional[GaussianMixture]:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=self.covariance_type,
            n_init=n_init,
            random_state=self.random_seed,
            max_iter=max_iter,
            init_params='kmeans',
            reg_covar=self.reg_covar,
            warm_start=False,
            tol=1e-3
        )
        try:
            gmm.fit(tensor)
            if not gmm.converged_:
                return None
            return gmm
        except Exception:
            return None

    def _select_k_by_icl_for_pca(self, tensor: np.ndarray,
                                 n_init: int, max_iter: int) -> Optional[int]:
        best_k = None
        best_icl = None
        for k in range(self.k_min, self.k_max + 1):
            gmm = self._fit_gmm_for_pca(tensor, k, n_init, max_iter)
            if gmm is None:
                continue
            icl = self._compute_icl(gmm, tensor)
            if best_icl is None or icl < best_icl:
                best_icl = icl
                best_k = k
        return best_k

    def _select_pca_components_icl(self, tensor: np.ndarray,
                                   min_components: int,
                                   max_components: int) -> Tuple[int, Dict]:
        scores = {}
        best_components = min_components
        best_score = None
        best_k = None

        for n_components in range(min_components, max_components + 1):
            pca = PCA(n_components=n_components, svd_solver='full')
            transformed = pca.fit_transform(tensor)
            k_selected = self._select_k_by_icl_for_pca(
                transformed, self.pca_icl_n_init, self.pca_icl_max_iter
            )
            if k_selected is None:
                continue
            gmm = self._fit_gmm_for_pca(
                transformed, k_selected, self.pca_icl_n_init, self.pca_icl_max_iter
            )
            if gmm is None:
                continue
            icl = self._compute_icl(gmm, transformed)
            scores[n_components] = {'icl': icl, 'k_selected': k_selected}
            if best_score is None or icl < best_score:
                best_score = icl
                best_components = n_components
                best_k = k_selected

        return best_components, {
            'method': 'icl',
            'scores': scores,
            'best_k': best_k
        }

    def _select_pca_components_cv(self, tensor: np.ndarray,
                                  min_components: int,
                                  max_components: int) -> Tuple[int, Dict]:
        tscv = TimeSeriesSplit(n_splits=self.pca_cv_splits)
        scores = {}
        best_components = min_components
        best_score = None

        for n_components in range(min_components, max_components + 1):
            fold_scores = []
            for train_idx, val_idx in tscv.split(tensor):
                pca = PCA(n_components=n_components, svd_solver='full')
                train = pca.fit_transform(tensor[train_idx])
                val = pca.transform(tensor[val_idx])

                k_selected = self._select_k_by_icl_for_pca(
                    train, self.pca_cv_n_init, self.pca_cv_max_iter
                )
                if k_selected is None:
                    continue

                gmm_train = self._fit_gmm_for_pca(
                    train, k_selected, self.pca_cv_n_init, self.pca_cv_max_iter
                )
                gmm_val = self._fit_gmm_for_pca(
                    val, k_selected, self.pca_cv_n_init, self.pca_cv_max_iter
                )
                if gmm_train is None or gmm_val is None:
                    continue

                labels_train_on_val = gmm_train.predict(val)
                labels_val = gmm_val.predict(val)
                fold_scores.append(adjusted_rand_score(labels_val, labels_train_on_val))

            mean_score = float(np.mean(fold_scores)) if fold_scores else float('nan')
            scores[n_components] = mean_score

            if fold_scores and (best_score is None or mean_score > best_score):
                best_score = mean_score
                best_components = n_components

        return best_components, {
            'method': 'cv_stability',
            'scores': scores,
            'cv_splits': self.pca_cv_splits
        }
    
    def _select_optimal_k_icl(self, candidates: Dict, tensor: np.ndarray, 
                            window_end: str) -> Tuple[int, Dict]:
        """Select optimal k using ICL criterion with elbow detection"""
        # Extract ICL values
        k_values = sorted(candidates.keys())
        icl_values = [candidates[k].icl for k in k_values]
        bic_values = [candidates[k].bic for k in k_values]
        
        # Primary criterion: minimum ICL
        k_star_icl = k_values[np.argmin(icl_values)]
        
        # Secondary check: elbow in log-likelihood
        k_elbow = self._detect_elbow(candidates)
        
        # Choose k_star from neighborhood of elbow, minimizing ICL
        k_neighborhood = [k for k in [k_elbow - 1, k_elbow, k_elbow + 1] 
                         if k in candidates and k >= self.k_min]
        
        k_star = min(k_neighborhood, key=lambda k: candidates[k].icl)
        
        print(f"Selected k_star={k_star} (ICL={candidates[k_star].icl:.2f})")

        evaluation_order = [k_star] + [k for k in range(k_star - 1, self.k_min - 1, -1)]
        fallback_from_k = None
        fallback_reason = None

        for k_eval in evaluation_order:
            candidate = candidates[k_eval]
            print(f"Running bootstrap stability check for k={k_eval} with {self.bootstrap_samples} samples...")
            bootstrap_results = self._bootstrap_stability_check(
                tensor, k_eval, candidate.labels
            )

            mean_ari = bootstrap_results['mean_ari']
            std_ari = bootstrap_results['std_ari']
            convergence_rate = bootstrap_results.get('convergence_rate', 0.0)
            n_unique = bootstrap_results.get('n_unique_regimes', -1)
            change_rate = bootstrap_results.get('regime_change_rate', -1)

            print(f"Bootstrap ARI (valid): {mean_ari:.3f} ± {std_ari:.3f} "
                  f"(convergence {convergence_rate:.1%})")
            print(f"Reference labels: {n_unique} unique regimes, "
                  f"{change_rate:.3f} change rate")

            # Reject degenerate solutions: constant or near-constant regimes
            if n_unique < 2:
                fallback_reason = (
                    f"Degenerate regime solution for k={k_eval}: only {n_unique} unique regimes."
                )
                continue

            min_change_rate = 0.01  # At least 1% of transitions should be changes
            if change_rate < min_change_rate:
                fallback_reason = (
                    f"Near-constant regime labels for k={k_eval}: change rate {change_rate:.4f}."
                )
                continue

            if not np.isfinite(mean_ari):
                fallback_reason = (
                    f"Bootstrap validation failed for k={k_eval}: no converged samples."
                )
                continue

            if convergence_rate < self.bootstrap_min_convergence:
                fallback_reason = (
                    f"Low bootstrap convergence for k={k_eval}: {convergence_rate:.1%}."
                )
                continue

            if mean_ari < self.ari_threshold:
                fallback_reason = (
                    f"Low bootstrap ARI for k={k_eval}: {mean_ari:.3f}."
                )
                continue

            diagnostics = self._compute_regime_diagnostics(
                candidate.labels, candidate.posterior_probs
            )
            failures = self._check_regime_constraints(diagnostics)
            if failures:
                fallback_reason = (
                    f"Regime choppiness failed for k={k_eval}: {', '.join(failures)}."
                )
                continue

            if k_eval != k_star:
                fallback_from_k = k_star
                k_star = k_eval

            # Compile selection metadata
            selection_metadata = {
                'k_star': k_star,
                'k_elbow': k_elbow,
                'k_icl_min': k_star_icl,
                'bic': candidate.bic,
                'icl': candidate.icl,
                'aic': candidate.aic,
                'log_likelihood': candidate.log_likelihood,
                'bootstrap_mean_ari': mean_ari,
                'bootstrap_std_ari': std_ari,
                'bootstrap_median_ari': bootstrap_results.get('median_ari', float('nan')),
                'bootstrap_p10_ari': bootstrap_results.get('p10_ari', float('nan')),
                'bootstrap_p90_ari': bootstrap_results.get('p90_ari', float('nan')),
                'bootstrap_samples': self.bootstrap_samples,
                'bootstrap_convergence_rate': convergence_rate,
                'bootstrap_n_valid': bootstrap_results.get('n_successful', 0),
                'ari_threshold': self.ari_threshold,
                'window_end': window_end,
                'selection_criteria': 'ICL with elbow detection',
                'converged': candidate.converged,
                'n_iter': candidate.n_iter,
                'regime_diagnostics': diagnostics,
                'pca': self._pca_metadata,
                'fallback_from_k': fallback_from_k,
                'fallback_reason': fallback_reason
            }

            self._save_selection_results(selection_metadata, window_end)
            return k_star, selection_metadata

        raise ValueError(
            f"No candidate met stability/consistency constraints. Last issue: {fallback_reason}"
        )
    
    def _detect_elbow(self, candidates: Dict) -> int:
        """Detect elbow in log-likelihood curve"""
        k_values = sorted(candidates.keys())
        
        if len(k_values) < 2:
            return k_values[0]
        
        # Calculate log-likelihood differences
        delta_logl = []
        for i in range(1, len(k_values)):
            k_curr = k_values[i]
            k_prev = k_values[i-1]
            delta = candidates[k_curr].log_likelihood - candidates[k_prev].log_likelihood
            delta_logl.append((k_curr, delta))
        
        if not delta_logl:
            return self.k_min
        
        # Find maximum jump
        max_jump = max(delta for _, delta in delta_logl)
        threshold = 0.1 * max_jump  # 10% of max as specified
        
        # Find first k where jump is less than threshold
        k_elbow = self.k_min
        for k, delta in delta_logl:
            if delta < threshold:
                k_elbow = k
                break
        
        return k_elbow
    
    
    def _bootstrap_stability_check(self, tensor: np.ndarray, k_star: int,
                                 reference_labels: np.ndarray) -> Dict:
        """Bootstrap validation with parallel processing"""
        results = parallel_bootstrap_stability(
            tensor=tensor,
            k_star=k_star,
            reference_labels=reference_labels,
            n_samples=self.bootstrap_samples,
            random_seed=self.random_seed,
            covariance_type=self.covariance_type,
            reg_covar=self.reg_covar,
            gmm_n_init=min(self.bootstrap_n_init, self.n_init),
            gmm_max_iter=self.bootstrap_max_iter,
            gmm_tol=self.bootstrap_tol,
            gmm_random_state=self.random_seed
        )
        
        return results
    
    def _force_selection(self, candidates: Dict, tensor: np.ndarray,
                       window_end: str, force_k: int) -> Tuple[int, Dict]:
        """Force selection of specific k with validation"""
        if force_k not in candidates:
            raise ValueError(f"k={force_k} not in candidates ({self.k_min}-{self.k_max})")
        
        print(f"Running bootstrap validation for forced k={force_k}...")
        
        bootstrap_results = self._bootstrap_stability_check(
            tensor, force_k, candidates[force_k].labels
        )
        
        mean_ari = bootstrap_results['mean_ari']
        convergence_rate = bootstrap_results.get('convergence_rate', 0.0)
        if not np.isfinite(mean_ari):
            raise ValueError(
                "Bootstrap validation failed: no converged samples. "
                "Try reducing k, increasing reg_covar, or lowering bootstrap samples."
            )
        if convergence_rate < self.bootstrap_min_convergence:
            raise ValueError(
                f"Low bootstrap convergence: {convergence_rate:.1%} < "
                f"minimum {self.bootstrap_min_convergence:.0%}. "
                f"Try increasing reg_covar or lowering k."
            )
        if mean_ari < self.ari_threshold:
            raise ValueError(
                f"Low regime stability: Bootstrap mean ARI {mean_ari:.3f} < "
                f"threshold {self.ari_threshold}. Regimes are not reproducible "
                f"across bootstrap samples. Try fewer components or different features."
            )

        diagnostics = self._compute_regime_diagnostics(
            candidates[force_k].labels, candidates[force_k].posterior_probs
        )
        failures = self._check_regime_constraints(diagnostics)
        if failures:
            raise ValueError(
                f"Regime choppiness failed for k={force_k}: {', '.join(failures)}."
            )

        metadata = {
            'k_star': force_k,
            'k_elbow': force_k,
            'k_icl_min': force_k,
            'bic': candidates[force_k].bic,
            'icl': candidates[force_k].icl,
            'aic': candidates[force_k].aic,
            'log_likelihood': candidates[force_k].log_likelihood,
            'bootstrap_mean_ari': mean_ari,
            'bootstrap_std_ari': bootstrap_results['std_ari'],
            'bootstrap_median_ari': bootstrap_results.get('median_ari', float('nan')),
            'bootstrap_p10_ari': bootstrap_results.get('p10_ari', float('nan')),
            'bootstrap_p90_ari': bootstrap_results.get('p90_ari', float('nan')),
            'bootstrap_samples': self.bootstrap_samples,
            'bootstrap_convergence_rate': convergence_rate,
            'bootstrap_n_valid': bootstrap_results.get('n_successful', 0),
            'ari_threshold': self.ari_threshold,
            'window_end': window_end,
            'forced_selection': True,
            'selection_criteria': 'Forced k selection',
            'converged': candidates[force_k].converged,
            'n_iter': candidates[force_k].n_iter,
            'regime_diagnostics': diagnostics,
            'pca': self._pca_metadata
        }
        
        self._save_selection_results(metadata, window_end)
        
        return force_k, metadata

    def _compute_regime_diagnostics(self, labels: np.ndarray,
                                    posterior_probs: np.ndarray) -> Dict:
        """Compute flip rate, run lengths, regime shares, and confidence stats."""
        n = len(labels)
        if n == 0:
            return {
                'flip_rate': float('nan'),
                'avg_run_length': float('nan'),
                'median_run_length': float('nan'),
                'min_run_length': float('nan'),
                'max_run_length': float('nan'),
                'min_regime_share': float('nan'),
                'confidence_p10': float('nan'),
                'confidence_p50': float('nan'),
                'confidence_p90': float('nan')
            }

        changes = int(np.sum(labels[1:] != labels[:-1]))
        flip_rate = changes / max(1, n - 1)

        run_lengths = []
        current_run = 1
        for i in range(1, n):
            if labels[i] == labels[i - 1]:
                current_run += 1
            else:
                run_lengths.append(current_run)
                current_run = 1
        run_lengths.append(current_run)

        run_lengths = np.array(run_lengths, dtype=float)
        avg_run = float(np.mean(run_lengths))
        median_run = float(np.median(run_lengths))
        min_run = float(np.min(run_lengths))
        max_run = float(np.max(run_lengths))

        regime_counts = np.bincount(labels)
        min_share = float(np.min(regime_counts) / n) if len(regime_counts) > 0 else float('nan')

        max_probs = np.max(posterior_probs, axis=1)
        confidence_p10 = float(np.percentile(max_probs, 10))
        confidence_p50 = float(np.percentile(max_probs, 50))
        confidence_p90 = float(np.percentile(max_probs, 90))

        return {
            'flip_rate': float(flip_rate),
            'avg_run_length': avg_run,
            'median_run_length': median_run,
            'min_run_length': min_run,
            'max_run_length': max_run,
            'min_regime_share': min_share,
            'confidence_p10': confidence_p10,
            'confidence_p50': confidence_p50,
            'confidence_p90': confidence_p90
        }

    def _check_regime_constraints(self, diagnostics: Dict) -> List[str]:
        """Validate optional regime stability constraints."""
        failures = []
        if self.max_flip_rate is not None:
            if diagnostics['flip_rate'] > self.max_flip_rate:
                failures.append(
                    f"flip_rate {diagnostics['flip_rate']:.3f} > {self.max_flip_rate:.3f}"
                )
        if self.min_median_run_length is not None:
            if diagnostics['median_run_length'] < self.min_median_run_length:
                failures.append(
                    f"median_run {diagnostics['median_run_length']:.2f} < {self.min_median_run_length:.2f}"
                )
        if self.min_regime_share is not None:
            if diagnostics['min_regime_share'] < self.min_regime_share:
                failures.append(
                    f"min_share {diagnostics['min_regime_share']:.3f} < {self.min_regime_share:.3f}"
                )
        return failures
    
    def _persist_regime_outputs(self, candidate: GMMCandidate, 
                              window_end: str, metadata: Dict) -> None:
        """Persist regime labels and posterior probabilities"""

        # Save hard labels
        labels_file = os.path.join(
            self.labels_dir,
            f"regime_labels_{window_end}.npy"
        )
        np.save(labels_file, candidate.labels)
        
        # Save posterior probabilities
        probs_file = os.path.join(
            self.labels_dir,
            f"regime_posteriors_{window_end}.npy"
        )
        np.save(probs_file, candidate.posterior_probs)
        
        # Save complete GMM model
        model_file = os.path.join(
            self.candidates_dir,
            f"gmm_model_k{candidate.k}_{window_end}.pkl"
        )
        with open(model_file, 'wb') as f:
            pickle.dump({
                'model': candidate.model,
                'metadata': metadata,
                'feature_params': {
                    'n_features': candidate.model.means_.shape[1],
                    'n_components': candidate.k
                }
            }, f)
        
        # Save regime statistics
        self._save_regime_statistics(candidate, window_end)
    
    def _save_regime_statistics(self, candidate: GMMCandidate, window_end: str) -> None:
        """Save detailed regime statistics"""
        diagnostics = self._compute_regime_diagnostics(
            candidate.labels, candidate.posterior_probs
        )
        stats = {
            'k': candidate.k,
            'window_end': window_end,
            'regime_counts': np.bincount(candidate.labels).tolist(),
            'regime_proportions': (np.bincount(candidate.labels) / len(candidate.labels)).tolist(),
            'regime_means': candidate.model.means_.tolist(),
            'regime_covariances_diagonal': [np.diag(cov).tolist() 
                                           for cov in candidate.model.covariances_],
            'transition_matrix': self._calculate_transition_matrix(candidate.labels),
            'average_posterior_confidence': np.mean(np.max(candidate.posterior_probs, axis=1)),
            'diagnostics': diagnostics
        }
        
        stats_file = os.path.join(
            self.results_dir,
            f"regime_statistics_{window_end}.json"
        )
        
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
    
    def _calculate_transition_matrix(self, labels: np.ndarray) -> List[List[float]]:
        """Calculate empirical regime transition matrix"""
        n_regimes = len(np.unique(labels))
        transitions = np.zeros((n_regimes, n_regimes))
        
        for i in range(len(labels) - 1):
            transitions[labels[i], labels[i+1]] += 1
        
        # Normalize rows
        row_sums = transitions.sum(axis=1, keepdims=True)
        transition_matrix = np.divide(transitions, row_sums, 
                                    where=row_sums > 0, 
                                    out=np.zeros_like(transitions))
        
        return transition_matrix.tolist()
    
    def _serialise_candidate(self, candidate: GMMCandidate, window_end: str) -> None:
        """Serialise complete candidate for diagnostics"""
        filename = f"gmm_candidate_k{candidate.k}_{window_end}.pkl"
        filepath = os.path.join(self.candidates_dir, filename)
        
        save_candidate = GMMCandidate(
            k=candidate.k,
            log_likelihood=candidate.log_likelihood,
            bic=candidate.bic,
            icl=candidate.icl,
            aic=candidate.aic,
            labels=candidate.labels,
            posterior_probs=candidate.posterior_probs,
            model=None,
            converged=candidate.converged,
            n_iter=candidate.n_iter
        )
        
        with open(filepath, 'wb') as f:
            pickle.dump(save_candidate, f)
    
    def _save_selection_results(self, metadata: Dict, window_end: str) -> None:
        """Save selection results as JSON"""
        filename = f"selection_results_{window_end}.json"
        filepath = os.path.join(self.results_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def load_gmm_model(self, k: int, window_end: str) -> GaussianMixture:
        """Load a previously fitted GMM model"""
        model_file = os.path.join(
            self.candidates_dir,
            f"gmm_model_k{k}_{window_end}.pkl"
        )
        
        with open(model_file, 'rb') as f:
            data = pickle.load(f)
            return data['model']
    
    def load_regime_outputs(self, window_end: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load regime labels and posterior probabilities"""
        labels_file = os.path.join(
            self.labels_dir,
            f"regime_labels_{window_end}.npy"
        )
        labels = np.load(labels_file)
        
        probs_file = os.path.join(
            self.labels_dir,
            f"regime_posteriors_{window_end}.npy"
        )
        posteriors = np.load(probs_file)
        
        return labels, posteriors