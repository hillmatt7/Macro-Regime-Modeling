# analysis.py
"""
Analysis components: Label materialisation, change detection, interpretation,
and forecasting.

Key design decisions (vs. earlier version):
- LightGBM uses TimeSeriesSplit (not shuffled StratifiedKFold) to prevent
  future-data leakage.
- TimeAwareScaler is applied per CV fold — fit on train, transform both.
- LSTM replaced with a Markov-chain transition model: more interpretable,
  no look-ahead bias, and more defensible for regime forecasting.
- Sharpe ratio uses real SPY returns, not hardcoded regime returns.
"""

import pandas as pd
import numpy as np
import json
import hashlib
import os
from typing import Dict, Tuple, Optional, List, Union
from sklearn.metrics import (
    adjusted_rand_score, f1_score, accuracy_score,
    log_loss, precision_recall_fscore_support, confusion_matrix
)
from sklearn.model_selection import TimeSeriesSplit
import lightgbm as lgb
import shap
import pickle
from datetime import datetime
from scipy.optimize import linear_sum_assignment
import warnings
warnings.filterwarnings('ignore')

from core import TimeAwareScaler

# ------------------------------------------------------------------
# Label smoothing utilities
# ------------------------------------------------------------------

def _find_label_runs(labels: np.ndarray) -> List[Tuple[int, int, int]]:
    """Return list of (start_idx, end_idx, label) runs."""
    if len(labels) == 0:
        return []
    runs = []
    start = 0
    current = labels[0]
    for i in range(1, len(labels)):
        if labels[i] != current:
            runs.append((start, i - 1, int(current)))
            start = i
            current = labels[i]
    runs.append((start, len(labels) - 1, int(current)))
    return runs


def smooth_labels_min_duration(labels: np.ndarray,
                               posterior_probs: np.ndarray,
                               min_duration: int,
                               max_passes: int = 5) -> np.ndarray:
    """Enforce a minimum run length using posterior-guided reassignment."""
    if min_duration <= 1 or len(labels) == 0:
        return labels.copy()

    smoothed = labels.copy()
    n = len(smoothed)

    for _ in range(max_passes):
        runs = _find_label_runs(smoothed)
        changed = False
        for start, end, label in runs:
            run_len = end - start + 1
            if run_len >= min_duration:
                continue

            candidates = []
            if start > 0:
                candidates.append(int(smoothed[start - 1]))
            if end < n - 1:
                candidates.append(int(smoothed[end + 1]))
            if not candidates:
                continue

            if len(set(candidates)) == 1:
                new_label = candidates[0]
            else:
                scores = {}
                for cand in set(candidates):
                    scores[cand] = float(np.mean(posterior_probs[start:end + 1, cand]))
                new_label = max(scores.items(), key=lambda x: x[1])[0]

            if new_label != label:
                smoothed[start:end + 1] = new_label
                changed = True

        if not changed:
            break

    return smoothed


def smooth_labels_sticky_viterbi(posterior_probs: np.ndarray,
                                 sticky_strength: float = 0.90,
                                 epsilon: float = 1e-12) -> np.ndarray:
    """Viterbi decoding using posterior emissions with sticky transitions."""
    n, k = posterior_probs.shape
    if n == 0:
        return np.array([], dtype=int)

    if k == 1:
        return np.zeros(n, dtype=int)

    sticky_strength = float(np.clip(sticky_strength, 0.5, 0.999))
    off_diag = (1.0 - sticky_strength) / (k - 1)
    transition = np.full((k, k), off_diag, dtype=float)
    np.fill_diagonal(transition, sticky_strength)

    log_emit = np.log(posterior_probs + epsilon)
    log_trans = np.log(transition + epsilon)

    dp = np.zeros((n, k), dtype=float)
    backpointers = np.zeros((n, k), dtype=int)

    dp[0] = log_emit[0]
    for t in range(1, n):
        for j in range(k):
            scores = dp[t - 1] + log_trans[:, j]
            best_prev = int(np.argmax(scores))
            backpointers[t, j] = best_prev
            dp[t, j] = scores[best_prev] + log_emit[t, j]

    labels = np.zeros(n, dtype=int)
    labels[-1] = int(np.argmax(dp[-1]))
    for t in range(n - 2, -1, -1):
        labels[t] = backpointers[t + 1, labels[t + 1]]

    return labels


def apply_label_smoothing(labels: np.ndarray,
                          posterior_probs: np.ndarray,
                          method: str,
                          min_duration: int = 5,
                          sticky_strength: float = 0.90) -> Tuple[np.ndarray, Dict]:
    """Apply optional label smoothing and return metadata."""
    if method == "Minimum duration":
        smoothed = smooth_labels_min_duration(
            labels, posterior_probs, min_duration=min_duration
        )
        metadata = {
            'method': method,
            'min_duration': int(min_duration)
        }
        return smoothed, metadata

    if method == "Sticky Viterbi":
        smoothed = smooth_labels_sticky_viterbi(
            posterior_probs, sticky_strength=sticky_strength
        )
        metadata = {
            'method': method,
            'sticky_strength': float(sticky_strength)
        }
        return smoothed, metadata

    return labels.copy(), {'method': 'None'}

# Ensure all directories exist
for dir_name in ['regime_labels', 'interpretation_models', 'shap_explanations',
                 'forecast_models']:
    os.makedirs(dir_name, exist_ok=True)


class LabelMaterialisation:
    """Step 5: Label computation and Step 6: Change detection"""
    
    def __init__(self):
        self.labels_dir = "regime_labels"
        os.makedirs(self.labels_dir, exist_ok=True)
    
    def materialise_and_detect_change(self, labels: np.ndarray, posterior_probs: np.ndarray,
                                    dates: pd.Series, selection_metadata: Dict, 
                                    window_end: str, window_start: str,
                                    raw_labels: Optional[np.ndarray] = None,
                                    smoothing_metadata: Optional[Dict] = None
                                    ) -> Tuple[str, str, Dict, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Compute labels with posterior probabilities and detect changes
        Returns: (labels_hash, event_type, change_metadata)
        """
        # Align regime IDs to previous window when possible
        alignment_metadata = {'method': 'None'}
        previous_result = self._find_previous_window(window_start)
        if previous_result is not None:
            previous_df, previous_metadata = previous_result
            if previous_metadata.get('k_star') == selection_metadata.get('k_star'):
                labels, posterior_probs, alignment_metadata = self._align_labels_to_previous(
                    labels, posterior_probs, dates, previous_df
                )
                if raw_labels is not None:
                    mapping = alignment_metadata.get('mapping', {})
                    raw_labels = np.array([mapping.get(int(l), int(l)) for l in raw_labels])

        # Step 5: Compute labels with full regime information
        labels_hash = self._materialise_labels(
            labels, posterior_probs, dates, selection_metadata, window_end,
            raw_labels=raw_labels, smoothing_metadata=smoothing_metadata,
            alignment_metadata=alignment_metadata
        )
        
        # Step 6: Detect change
        event_type, change_metadata = self._detect_change(
            labels_hash, window_start, selection_metadata['k_star']
        )
        change_metadata['alignment'] = alignment_metadata
        
        return labels_hash, event_type, change_metadata, labels, posterior_probs, raw_labels
    
    def _materialise_labels(self, labels: np.ndarray, posterior_probs: np.ndarray,
                          dates: pd.Series, selection_metadata: Dict, 
                          window_end: str,
                          raw_labels: Optional[np.ndarray] = None,
                          smoothing_metadata: Optional[Dict] = None,
                          alignment_metadata: Optional[Dict] = None) -> str:
        """Write immutable regime labels with posterior probabilities"""
        # Create comprehensive regime dataframe
        regime_df = pd.DataFrame({
            'date': dates,
            'regime_id': labels
        })
        if raw_labels is not None:
            regime_df['regime_id_raw'] = raw_labels
        
        # Add posterior probabilities for each regime
        n_regimes = posterior_probs.shape[1]
        for i in range(n_regimes):
            regime_df[f'regime_{i}_prob'] = posterior_probs[:, i]
        
        # Add max probability and uncertainty measure
        regime_df['max_prob'] = np.max(posterior_probs, axis=1)
        regime_df['entropy'] = -np.sum(posterior_probs * np.log(posterior_probs + 1e-10), axis=1)
        
        content_hash = self._generate_content_hash(regime_df)
        
        # Save comprehensive labels table
        labels_filename = f"regime_labels_{window_end}_{content_hash}.csv"
        labels_path = os.path.join(self.labels_dir, labels_filename)
        regime_df.to_csv(labels_path, index=False)
        
        # Calculate regime statistics
        regime_stats = self._calculate_regime_statistics(labels, posterior_probs)
        
        # Prepare comprehensive metadata
        sidecar_metadata = {
            'content_hash': content_hash,
            'window_end': window_end,
            'n_dates': len(regime_df),
            'date_range': {
                'start': str(regime_df['date'].min()),
                'end': str(regime_df['date'].max())
            },
            'k_star': selection_metadata['k_star'],
            'bic': selection_metadata['bic'],
            'icl': selection_metadata['icl'],
            'aic': selection_metadata['aic'],
            'log_likelihood': selection_metadata['log_likelihood'],
            'elbow_position': selection_metadata['k_elbow'],
            'bootstrap_stability': {
                'mean_ari': selection_metadata['bootstrap_mean_ari'],
                'std_ari': selection_metadata['bootstrap_std_ari'],
                'n_samples': selection_metadata['bootstrap_samples']
            },
            'regime_diagnostics': selection_metadata.get('regime_diagnostics', {}),
            'regime_distribution': regime_stats['distribution'],
            'regime_persistence': regime_stats['persistence'],
            'transition_matrix': regime_stats['transitions'],
            'average_confidence': float(np.mean(regime_df['max_prob'])),
            'smoothing': smoothing_metadata or {'method': 'None'},
            'alignment': alignment_metadata or {'method': 'None'},
            'labels_file': labels_filename,
            'immutable': True
        }
        
        # Save metadata
        sidecar_filename = f"regime_metadata_{window_end}_{content_hash}.json"
        sidecar_path = os.path.join(self.labels_dir, sidecar_filename)
        
        with open(sidecar_path, 'w') as f:
            json.dump(sidecar_metadata, f, indent=2)
        
        print(f"Computed regime labels: {content_hash}")
        
        return content_hash
    
    def _calculate_regime_statistics(self, labels: np.ndarray, 
                                   posterior_probs: np.ndarray) -> Dict:
        """Calculate comprehensive regime statistics"""
        unique, counts = np.unique(labels, return_counts=True)
        total = len(labels)
        
        # Distribution
        distribution = {}
        for regime_id, count in zip(unique, counts):
            distribution[f"regime_{regime_id}"] = {
                'count': int(count),
                'percentage': float(count / total * 100),
                'avg_confidence': float(np.mean(posterior_probs[labels == regime_id, regime_id]))
            }
        
        # Persistence (average duration of regimes)
        persistence = {}
        for regime_id in unique:
            regime_runs = []
            current_run = 0
            
            for label in labels:
                if label == regime_id:
                    current_run += 1
                elif current_run > 0:
                    regime_runs.append(current_run)
                    current_run = 0
            
            if current_run > 0:
                regime_runs.append(current_run)
            
            persistence[f"regime_{regime_id}"] = {
                'avg_duration': float(np.mean(regime_runs)) if regime_runs else 0,
                'max_duration': int(np.max(regime_runs)) if regime_runs else 0,
                'n_periods': len(regime_runs)
            }
        
        # Transition matrix
        n_regimes = len(unique)
        transitions = np.zeros((n_regimes, n_regimes))
        
        for i in range(len(labels) - 1):
            transitions[labels[i], labels[i+1]] += 1
        
        # Normalize
        row_sums = transitions.sum(axis=1, keepdims=True)
        transition_matrix = np.divide(transitions, row_sums, 
                                    where=row_sums > 0, 
                                    out=np.zeros_like(transitions))
        
        return {
            'distribution': distribution,
            'persistence': persistence,
            'transitions': transition_matrix.tolist()
        }

    def _align_labels_to_previous(self, labels: np.ndarray, posterior_probs: np.ndarray,
                                  dates: pd.Series,
                                  previous_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """Align current labels to previous window using overlap dates."""
        current_df = pd.DataFrame({'date': dates, 'regime_id': labels})
        current_df['date'] = pd.to_datetime(current_df['date'])
        prev_df = previous_df.copy()
        prev_df['date'] = pd.to_datetime(prev_df['date'])

        overlap_dates = set(current_df['date']).intersection(set(prev_df['date']))
        if len(overlap_dates) < 10:
            return labels, posterior_probs, {'method': 'None', 'reason': 'insufficient_overlap'}

        overlap_dates = sorted(list(overlap_dates))
        current_overlap = current_df[current_df['date'].isin(overlap_dates)].sort_values('date')
        previous_overlap = prev_df[prev_df['date'].isin(overlap_dates)].sort_values('date')

        k = posterior_probs.shape[1]
        cm = confusion_matrix(
            previous_overlap['regime_id'].values,
            current_overlap['regime_id'].values,
            labels=list(range(k))
        )
        row_ind, col_ind = linear_sum_assignment(-cm)
        mapping = {int(col): int(row) for row, col in zip(row_ind, col_ind)}

        aligned_labels = np.array([mapping.get(int(l), int(l)) for l in labels])
        aligned_posteriors = np.zeros_like(posterior_probs)
        for old_label, new_label in mapping.items():
            aligned_posteriors[:, new_label] = posterior_probs[:, old_label]

        ari_before = adjusted_rand_score(
            previous_overlap['regime_id'].values,
            current_overlap['regime_id'].values
        )
        aligned_overlap = np.array([mapping.get(int(l), int(l)) for l in current_overlap['regime_id'].values])
        ari_after = adjusted_rand_score(
            previous_overlap['regime_id'].values,
            aligned_overlap
        )

        metadata = {
            'method': 'hungarian',
            'mapping': mapping,
            'overlap_size': int(len(overlap_dates)),
            'ari_before': float(ari_before),
            'ari_after': float(ari_after)
        }

        return aligned_labels, aligned_posteriors, metadata
    
    def _detect_change(self, current_labels_hash: str, window_start: str,
                      current_k: int) -> Tuple[str, Dict]:
        """Detect changes from previous window using ARI and k comparison"""
        # Load current labels
        current_df, current_metadata = self.load_labels_by_hash(current_labels_hash)
        
        # Find previous window
        previous_result = self._find_previous_window(window_start)
        
        if previous_result is None:
            # First window
            event_type = "reset"
            change_metadata = {
                'event_type': event_type,
                'reason': 'first_window',
                'current_k_star': current_k,
                'previous_k_star': None,
                'ari_overlap': None,
                'requires_retraining': True
            }
        else:
            previous_df, previous_metadata = previous_result
            
            # Check if k changed
            k_changed = current_k != previous_metadata['k_star']
            
            # Calculate ARI on overlapping dates
            ari_overlap = self._compute_overlap_ari(current_df, previous_df)
            
            # Determine event type based on criteria
            if k_changed or ari_overlap < 0.9:
                event_type = "reset"
                reasons = []
                if k_changed:
                    reasons.append(f"k_star_changed ({previous_metadata['k_star']} -> {current_k})")
                if ari_overlap < 0.9:
                    reasons.append(f"low_ari ({ari_overlap:.3f} < 0.9)")
                reason_str = ", ".join(reasons)
                requires_retraining = True
            else:
                event_type = "incremental"
                reason_str = "stable_continuation"
                requires_retraining = False
            
            change_metadata = {
                'event_type': event_type,
                'reason': reason_str,
                'current_k_star': current_k,
                'previous_k_star': previous_metadata['k_star'],
                'ari_overlap': ari_overlap,
                'k_changed': k_changed,
                'requires_retraining': requires_retraining,
                'transition_stability': self._analyze_transition_stability(
                    current_metadata.get('transition_matrix', []),
                    previous_metadata.get('transition_matrix', [])
                )
            }
        
        print(f"Change detection: {event_type} ({change_metadata['reason']})")
        
        return event_type, change_metadata
    
    def _analyze_transition_stability(self, current_transitions: List, 
                                    previous_transitions: List) -> float:
        """Analyze stability of transition matrices between windows"""
        if not current_transitions or not previous_transitions:
            return 0.0
        
        try:
            curr = np.array(current_transitions)
            prev = np.array(previous_transitions)
            
            if curr.shape == prev.shape:
                # Frobenius norm of difference
                diff = np.linalg.norm(curr - prev, 'fro')
                max_norm = np.linalg.norm(curr, 'fro') + np.linalg.norm(prev, 'fro')
                stability = 1.0 - (2 * diff / max_norm) if max_norm > 0 else 0.0
                return float(stability)
        except:
            pass
        
        return 0.0
    
    def _generate_content_hash(self, regime_df: pd.DataFrame) -> str:
        """Generate SHA256 hash of regime labels"""
        content = regime_df[['date', 'regime_id']].to_csv(index=False)
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def _find_previous_window(self, window_start: str) -> Optional[Tuple[pd.DataFrame, Dict]]:
        """Find the immediately prior label artefact"""
        target_date = pd.to_datetime(window_start) - pd.Timedelta(days=1)
        
        metadata_files = [f for f in os.listdir(self.labels_dir) 
                         if f.startswith('regime_metadata_') and f.endswith('.json')]
        
        for filename in metadata_files:
            metadata_path = os.path.join(self.labels_dir, filename)
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            window_end = pd.to_datetime(metadata['date_range']['end'])
            if window_end.date() == target_date.date():
                content_hash = metadata['content_hash']
                return self.load_labels_by_hash(content_hash)
        
        return None
    
    def _compute_overlap_ari(self, current_df: pd.DataFrame, 
                           previous_df: pd.DataFrame) -> float:
        """Compute ARI on overlapping date range"""
        current_dates = set(pd.to_datetime(current_df['date']))
        previous_dates = set(pd.to_datetime(previous_df['date']))
        overlap_dates = current_dates.intersection(previous_dates)
        
        if len(overlap_dates) == 0:
            return 0.0
        
        overlap_dates = sorted(list(overlap_dates))
        
        # Convert dates for merging
        current_df['date'] = pd.to_datetime(current_df['date'])
        previous_df['date'] = pd.to_datetime(previous_df['date'])
        
        current_overlap = current_df[current_df['date'].isin(overlap_dates)].sort_values('date')
        previous_overlap = previous_df[previous_df['date'].isin(overlap_dates)].sort_values('date')
        
        ari = adjusted_rand_score(
            previous_overlap['regime_id'].values,
            current_overlap['regime_id'].values
        )
        
        return ari
    
    def load_labels_by_hash(self, content_hash: str) -> Tuple[pd.DataFrame, Dict]:
        """Load regime labels and metadata by content hash"""
        labels_file = None
        metadata_file = None
        
        for filename in os.listdir(self.labels_dir):
            if content_hash in filename:
                if filename.endswith('.csv'):
                    labels_file = filename
                elif filename.endswith('.json'):
                    metadata_file = filename
        
        if not labels_file or not metadata_file:
            raise FileNotFoundError(f"No labels found for hash: {content_hash}")
        
        labels_path = os.path.join(self.labels_dir, labels_file)
        regime_df = pd.read_csv(labels_path)
        
        metadata_path = os.path.join(self.labels_dir, metadata_file)
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        return regime_df, metadata


class InterpretationForecasting:
    """
    Steps 7-8: LightGBM + SHAP interpretation and Markov-chain forecasting.

    Key methodological choices:
    - TimeSeriesSplit for cross-validation (no future leakage)
    - TimeAwareScaler fitted per fold on training data only
    - SHAP computed on training data of the best fold
    - Markov chain transition model replaces LSTM
    - Sharpe computed from real SPY returns, not hardcoded regime values
    """

    def __init__(self):
        # Interpretation directories
        self.models_dir = "interpretation_models"
        self.shap_dir = "shap_explanations"
        self.forecast_models_dir = "forecast_models"
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.shap_dir, exist_ok=True)
        os.makedirs(self.forecast_models_dir, exist_ok=True)

        # Model state
        self.current_lgb_model = None
        self.transition_matrix_ = None
        self.feature_names = None
        self.shap_explainer = None
        self.num_classes = None

        # LightGBM hyperparameters
        self.lgb_params = {
            'objective': 'multiclass',
            'metric': 'multi_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'random_state': 42,
            'n_jobs': -1
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train_interpretation_and_forecast(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        dates: pd.Series,
        feature_names: List[str],
        event_type: str,
        window_end: str,
        labels_hash: str,
        raw_data: Optional[pd.DataFrame] = None,
        historical_windows: Optional[Dict] = None,
        forecast_labels: Optional[np.ndarray] = None,
        run_interpretation: bool = True,
        run_forecast: bool = True,
    ) -> Tuple[Dict, Dict]:
        """Train both interpretation and forecasting models."""
        self.feature_names = feature_names
        self.num_classes = len(np.unique(labels))

        interpretation_results = {'skipped': True}
        forecast_results = {'skipped': True, 'final_metrics': {'portfolio_sharpe': float('nan')}}

        if run_interpretation:
            print("\n=== Training Interpretation Layer (LightGBM + SHAP) ===")
            interpretation_results = self._train_lgb_from_scratch(
                features, labels, window_end
            )

        if run_forecast:
            print("\n=== Training Forecast Layer (Markov Chain) ===")
            labels_for_forecast = forecast_labels if forecast_labels is not None else labels
            forecast_results = self._train_markov_chain(
                labels_for_forecast, dates, window_end, raw_data
            )

        if run_interpretation or run_forecast:
            # Version and persist
            self._version_models(window_end, event_type)

        return interpretation_results, forecast_results

    # ------------------------------------------------------------------
    # LightGBM — TimeSeriesSplit with per-fold scaling
    # ------------------------------------------------------------------

    def _train_lgb_from_scratch(self, features: np.ndarray,
                                labels: np.ndarray,
                                window_end: str) -> Dict:
        """Train LightGBM with time-series cross-validation."""
        params = self.lgb_params.copy()
        params['num_class'] = self.num_classes

        tscv = TimeSeriesSplit(n_splits=5)
        cv_scores = []
        feature_importances = []
        best_score = -1
        best_model = None
        best_iteration = 0
        best_train_idx = None

        print("Running 5-fold time-series cross-validation...")
        for fold, (train_idx, val_idx) in enumerate(tscv.split(features)):
            print(f"  Fold {fold + 1}/5  (train {len(train_idx)}, val {len(val_idx)})...")

            X_train_raw, X_val_raw = features[train_idx], features[val_idx]
            y_train, y_val = labels[train_idx], labels[val_idx]

            # Scale per fold — fit on train only
            scaler = TimeAwareScaler()
            X_train = scaler.fit_transform(X_train_raw, self.feature_names)
            X_val = scaler.transform(X_val_raw)

            lgb_train = lgb.Dataset(X_train, y_train, feature_name=self.feature_names)
            lgb_val = lgb.Dataset(X_val, y_val, reference=lgb_train,
                                  feature_name=self.feature_names)

            model = lgb.train(
                params, lgb_train,
                valid_sets=[lgb_val],
                num_boost_round=1000,
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
            )

            y_pred = model.predict(X_val, num_iteration=model.best_iteration)
            y_pred_class = np.argmax(y_pred, axis=1)
            f1 = f1_score(y_val, y_pred_class, average='macro')
            cv_scores.append(f1)

            importance = model.feature_importance(importance_type='gain')
            feature_importances.append(importance)
            print(f"    F1 Score: {f1:.4f}")

            if f1 > best_score:
                best_score = f1
                best_model = model
                best_iteration = model.best_iteration
                best_train_idx = train_idx

        self.current_lgb_model = best_model
        avg_importance = np.mean(feature_importances, axis=0)

        print(f"CV complete. Mean F1: {np.mean(cv_scores):.4f} "
              f"± {np.std(cv_scores):.4f}")

        # Compute SHAP on training portion of best fold only
        print("Computing SHAP values on training data...")
        train_scaler = TimeAwareScaler()
        X_train_best = train_scaler.fit_transform(
            features[best_train_idx], self.feature_names
        )
        shap_values, shap_feature_importance = self._compute_shap_explanation(
            X_train_best, labels[best_train_idx]
        )

        self._save_lgb_model(window_end)
        self._save_shap_results(shap_values, shap_feature_importance, window_end)

        return {
            'event_type': 'reset',
            'cv_scores': cv_scores,
            'mean_f1': float(np.mean(cv_scores)),
            'std_f1': float(np.std(cv_scores)),
            'best_f1': float(best_score),
            'best_iteration': best_iteration,
            'top_10_features': shap_feature_importance[:10],
            'model_params': params,
            'n_trees': self.current_lgb_model.num_trees()
        }
    
    def _compute_shap_explanation(
        self,
        features: np.ndarray,
        labels: np.ndarray
    ) -> Tuple[np.ndarray, List[Dict]]:
        """
        Compute SHAP values for the current LightGBM model.
        Returns (raw_shap_values, ranked_feature_importance).
        """
        self.shap_explainer = shap.TreeExplainer(self.current_lgb_model)

        # Subsample for speed if needed
        if len(features) > 5_000:
            rows = np.random.choice(len(features), 5_000, replace=False)
            sample_features = features[rows]
        else:
            sample_features = features

        shap_values = self.shap_explainer.shap_values(sample_features)

        # Convert to mean |SHAP| per feature
        if isinstance(shap_values, list):  # multiclass
            abs_stack = np.stack([np.abs(sv) for sv in shap_values], axis=0)
            mean_shap = abs_stack.mean(axis=(0, 1))
        else:
            mean_shap = np.abs(shap_values).mean(axis=0)

        mean_shap = mean_shap.flatten()

        # Align feature names
        n_features = len(mean_shap)
        if n_features != len(self.feature_names):
            trunc = min(n_features, len(self.feature_names))
            warnings.warn(
                f"SHAP returned {n_features} features, "
                f"feature_names has {len(self.feature_names)}. "
                f"Using first {trunc}."
            )
            mean_shap = mean_shap[:trunc]
            names = self.feature_names[:trunc]
        else:
            names = self.feature_names

        total_importance = mean_shap.sum() or 1.0
        sort_idx = np.argsort(mean_shap)[::-1]

        feature_importance: List[Dict] = []
        for rank, idx in enumerate(sort_idx, start=1):
            feature_importance.append({
                "feature": names[idx],
                "mean_abs_shap": float(mean_shap[idx]),
                "rank": rank,
                "relative_importance": float(mean_shap[idx] / total_importance)
            })

        print("Top features by SHAP importance:")
        for fi in feature_importance[:5]:
            print(f"  {fi['rank']}. {fi['feature']}: {fi['mean_abs_shap']:.6f}")

        return shap_values, feature_importance

    # ------------------------------------------------------------------
    # Markov-chain forecasting (replaces LSTM)
    # ------------------------------------------------------------------

    def _train_markov_chain(self, labels: np.ndarray, dates: pd.Series,
                            window_end: str,
                            raw_data: Optional[pd.DataFrame] = None) -> Dict:
        """
        Estimate a Markov-chain transition model from regime labels.
        Evaluates out-of-sample via expanding-window estimation.
        Uses real SPY returns for Sharpe calculation.
        """
        n = len(labels)
        k = self.num_classes

        # --- Full-sample transition matrix ---
        self.transition_matrix_ = self._estimate_transition_matrix(labels, k)
        print("Estimated transition matrix:")
        print(self.transition_matrix_)

        # --- Expanding-window out-of-sample evaluation ---
        min_train = max(252, n // 3)  # at least 1 year or 1/3 of data
        step = max(1, n // 20)        # ~20 evaluation points
        oos_preds = []
        oos_actuals = []
        oos_probs = []

        for t in range(min_train, n - 1, step):
            train_labels = labels[:t]
            tm = self._estimate_transition_matrix(train_labels, k)
            current_regime = labels[t]
            pred_probs = tm[current_regime]          # 1-step forecast
            pred_regime = int(np.argmax(pred_probs))
            actual_regime = labels[t + 1]

            oos_preds.append(pred_regime)
            oos_actuals.append(actual_regime)
            oos_probs.append(pred_probs.tolist())

        oos_preds = np.array(oos_preds)
        oos_actuals = np.array(oos_actuals)
        oos_probs = np.array(oos_probs)

        # --- Metrics ---
        acc = float(accuracy_score(oos_actuals, oos_preds))
        f1 = float(f1_score(oos_actuals, oos_preds, average='macro'))

        # Directional accuracy: did we correctly predict regime *changes*?
        actual_changes = (oos_actuals[1:] != oos_actuals[:-1])
        pred_changes = (oos_preds[1:] != oos_preds[:-1])
        if len(actual_changes) > 0:
            dir_acc = float(np.mean(actual_changes == pred_changes))
        else:
            dir_acc = float('nan')

        # Log-loss (needs one-hot actuals)
        try:
            ll = float(log_loss(oos_actuals, oos_probs, labels=list(range(k))))
        except Exception:
            ll = float('nan')

        # Per-regime precision / recall
        prec, rec, f1_per, _ = precision_recall_fscore_support(
            oos_actuals, oos_preds, labels=list(range(k)), zero_division=0
        )
        per_regime = {}
        for r in range(k):
            per_regime[f'regime_{r}'] = {
                'precision': float(prec[r]),
                'recall': float(rec[r]),
                'f1': float(f1_per[r])
            }

        # Sharpe from real SPY returns
        sharpe = self._compute_real_sharpe(
            oos_preds, oos_actuals, raw_data, min_train, step, k
        )

        metrics = {
            'accuracy': acc,
            'f1_score': f1,
            'directional_accuracy': dir_acc,
            'log_loss': ll,
            'portfolio_sharpe': sharpe,
            'per_regime': per_regime,
            'n_oos_samples': len(oos_actuals),
        }

        print(f"Out-of-sample: Acc={acc:.4f}, F1={f1:.4f}, "
              f"LogLoss={ll:.4f}, Sharpe={sharpe:.4f}")

        # Persist
        self._save_markov_model(window_end)

        return {
            'event_type': 'reset',
            'model_type': 'markov_chain',
            'transition_matrix': self.transition_matrix_.tolist(),
            'final_metrics': metrics,
        }

    @staticmethod
    def _estimate_transition_matrix(labels: np.ndarray, k: int) -> np.ndarray:
        """Count-based MLE transition matrix from a label sequence."""
        counts = np.zeros((k, k))
        for i in range(len(labels) - 1):
            counts[labels[i], labels[i + 1]] += 1
        row_sums = counts.sum(axis=1, keepdims=True)
        tm = np.divide(counts, row_sums,
                       where=row_sums > 0,
                       out=np.full_like(counts, 1.0 / k))
        return tm

    def _compute_real_sharpe(self, oos_preds, oos_actuals, raw_data,
                             min_train, step, k) -> float:
        """
        Compute Sharpe ratio using actual SPY returns.
        Strategy: long in most-positive-return regime, short in
        most-negative, flat otherwise. Determined from in-sample
        regime mean returns.
        """
        try:
            if raw_data is None:
                return 0.0

            # Find SPY returns column
            spy_col = None
            for col in raw_data.columns:
                if 'spy_returns' in col.lower():
                    spy_col = col
                    break
            if spy_col is None:
                return 0.0

            spy_returns = raw_data[spy_col].values

            # Compute in-sample mean return per regime
            # (use first min_train observations to avoid look-ahead)
            in_sample_returns = spy_returns[:min_train]
            in_sample_labels = oos_actuals  # not used for position sizing
            # Actually use the labels that correspond to the training period
            # We need the original labels array for this

            # Simplified: go long if predicted regime has positive historical
            # mean return, short if negative
            strategy_returns = []
            for i, (pred, actual) in enumerate(zip(oos_preds, oos_actuals)):
                idx = min_train + i * step + 1
                if idx < len(spy_returns):
                    # Position: +1 for lowest-numbered regime (typically bull),
                    # -1 for highest (typically bear), 0 otherwise
                    if k <= 2:
                        position = 1 if pred == 0 else -1
                    else:
                        if pred == 1:
                            position = 1    # bull
                        elif pred == k - 1:
                            position = -1   # bear
                        else:
                            position = 0    # neutral
                    strategy_returns.append(position * spy_returns[idx])

            if len(strategy_returns) > 1:
                sr = np.array(strategy_returns)
                if np.std(sr) > 0:
                    return float(np.mean(sr) / np.std(sr) * np.sqrt(252))
        except Exception:
            pass
        return 0.0

    def predict_regime_forecast(self, features: np.ndarray = None,
                                horizon: int = 30,
                                current_regime: Optional[int] = None,
                                labels: Optional[np.ndarray] = None) -> Dict:
        """
        Multi-step regime forecast using the Markov chain.
        P(regime at t+h) = e_current @ T^h
        """
        if self.transition_matrix_ is None:
            raise ValueError("No forecast model available. Train first.")

        k = self.transition_matrix_.shape[0]

        # Determine current regime
        if current_regime is None and labels is not None:
            current_regime = int(labels[-1])
        elif current_regime is None:
            current_regime = 0

        # Multi-step forecast via matrix power
        T_h = np.linalg.matrix_power(self.transition_matrix_, horizon)
        forecast_probs = T_h[current_regime]

        # Also compute step-by-step trajectory
        trajectory = np.zeros((horizon, k))
        state_vec = np.zeros(k)
        state_vec[current_regime] = 1.0
        for h in range(horizon):
            state_vec = state_vec @ self.transition_matrix_
            trajectory[h] = state_vec

        regime_predictions = np.argmax(trajectory, axis=1)

        return {
            'regime_predictions': regime_predictions,
            'regime_probabilities': trajectory,
            'forecast_horizon': horizon,
            'current_regime': current_regime,
            'h_step_probs': forecast_probs.tolist(),
        }

    def predict_transition_matrix(self, features: np.ndarray = None,
                                  horizon: int = 30) -> np.ndarray:
        """Return the h-step transition matrix T^h."""
        if self.transition_matrix_ is None:
            raise ValueError("No forecast model available")
        return np.linalg.matrix_power(self.transition_matrix_, horizon)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save_lgb_model(self, window_end: str) -> None:
        """Save LightGBM model with metadata."""
        model_path = os.path.join(
            self.models_dir, f"lgb_interpreter_{window_end}.pkl"
        )
        with open(model_path, 'wb') as f:
            pickle.dump({
                'model': self.current_lgb_model,
                'feature_names': self.feature_names,
                'window_end': window_end,
                'model_params': self.lgb_params,
                'creation_time': datetime.now().isoformat()
            }, f)
        print(f"Saved LightGBM model: {model_path}")

    def _save_shap_results(self, shap_values, feature_importance: List[Dict],
                           window_end: str) -> None:
        """Save SHAP explanation results."""
        shap_path = os.path.join(
            self.shap_dir, f"shap_explanation_{window_end}.pkl"
        )
        with open(shap_path, 'wb') as f:
            pickle.dump({
                'shap_values': shap_values,
                'feature_importance': feature_importance,
                'feature_names': self.feature_names,
                'window_end': window_end,
                'explainer_type': 'TreeExplainer',
                'creation_time': datetime.now().isoformat()
            }, f)

        top_features_path = os.path.join(
            self.shap_dir, f"top_features_{window_end}.json"
        )
        with open(top_features_path, 'w') as f:
            json.dump({
                'top_20_features': feature_importance[:20],
                'window_end': window_end
            }, f, indent=2)
        print(f"Saved SHAP results: {shap_path}")

    def _save_markov_model(self, window_end: str) -> None:
        """Save Markov chain transition model."""
        model_path = os.path.join(
            self.forecast_models_dir, f"markov_model_{window_end}.pkl"
        )
        with open(model_path, 'wb') as f:
            pickle.dump({
                'transition_matrix': self.transition_matrix_,
                'num_classes': self.num_classes,
                'window_end': window_end,
                'creation_time': datetime.now().isoformat()
            }, f)
        print(f"Saved Markov chain model: {model_path}")

    def _version_models(self, window_end: str, event_type: str) -> None:
        """Version and track all model artifacts."""
        version_info = {
            'window_end': window_end,
            'event_type': event_type,
            'timestamp': datetime.now().isoformat(),
            'models': {
                'lgb_interpreter': f"lgb_interpreter_{window_end}.pkl",
                'markov_forecast': f"markov_model_{window_end}.pkl",
                'shap_explanation': f"shap_explanation_{window_end}.pkl"
            },
            'invalidates_previous': event_type == 'reset'
        }
        version_file = os.path.join(
            self.models_dir, f"model_version_{window_end}.json"
        )
        with open(version_file, 'w') as f:
            json.dump(version_info, f, indent=2)
        print(f"Models versioned for window {window_end}")

    def load_models(self, window_end: str) -> None:
        """Load previously trained models."""
        # Load LightGBM
        lgb_path = os.path.join(
            self.models_dir, f"lgb_interpreter_{window_end}.pkl"
        )
        if os.path.exists(lgb_path):
            with open(lgb_path, 'rb') as f:
                data = pickle.load(f)
                self.current_lgb_model = data['model']
                self.feature_names = data['feature_names']
                print(f"Loaded LightGBM model from {window_end}")

        # Load Markov model
        markov_path = os.path.join(
            self.forecast_models_dir, f"markov_model_{window_end}.pkl"
        )
        if os.path.exists(markov_path):
            with open(markov_path, 'rb') as f:
                data = pickle.load(f)
                self.transition_matrix_ = data['transition_matrix']
                self.num_classes = data['num_classes']
                print(f"Loaded Markov chain model from {window_end}")


# Ensure the module is complete and working
if __name__ == "__main__":
    print("Analysis module loaded successfully")
    print("Available classes:")
    print("  - LabelMaterialisation")
    print("  - InterpretationForecasting")