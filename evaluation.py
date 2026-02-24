# evaluation.py
"""
Walk-forward backtesting framework for the macro regime pipeline.
Provides expanding-window evaluation and baseline comparisons.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    accuracy_score, f1_score, log_loss,
    precision_recall_fscore_support, adjusted_rand_score
)
from core import TimeAwareScaler


class WalkForwardBacktest:
    """
    Expanding-window backtest for the GMM + Markov chain pipeline.

    For each evaluation window:
    1. Fit GMM on data up to time t (scaled with TimeAwareScaler)
    2. Estimate transition matrix from regime sequence up to t
    3. Forecast regime at t+1 using the transition matrix
    4. Compare against the actual regime label at t+1

    Also computes a naive baseline (always predict most-common regime).
    """

    def __init__(self, k: int, min_train_frac: float = 0.5,
                 n_eval_points: int = 20, random_seed: int = 42):
        self.k = k
        self.min_train_frac = min_train_frac
        self.n_eval_points = n_eval_points
        self.random_seed = random_seed

    def run(self, tensor: np.ndarray,
            feature_names: Optional[List[str]] = None) -> Dict:
        """
        Run the expanding-window backtest.

        Parameters
        ----------
        tensor : (n_samples, n_features) winsorized feature matrix
        feature_names : optional list of feature names

        Returns
        -------
        Dict with 'model' and 'baseline' metric dicts, plus per-window details.
        """
        n = tensor.shape[0]
        min_train = max(252, int(n * self.min_train_frac))
        step = max(1, (n - min_train - 1) // self.n_eval_points)

        model_preds, model_probs = [], []
        baseline_preds = []
        actuals = []
        window_details = []

        for t in range(min_train, n - 1, step):
            train_data = tensor[:t]

            # Scale training data
            scaler = TimeAwareScaler()
            scaled_train = scaler.fit_transform(train_data, feature_names)

            # Fit GMM on training data
            gmm = GaussianMixture(
                n_components=self.k,
                covariance_type='full',
                n_init=10,
                random_state=self.random_seed,
                max_iter=500,
                reg_covar=1e-6
            )
            gmm.fit(scaled_train)
            train_labels = gmm.predict(scaled_train)

            # Estimate transition matrix
            tm = self._estimate_transition_matrix(train_labels, self.k)

            # Predict next regime
            current_regime = train_labels[-1]
            pred_probs = tm[current_regime]
            pred_regime = int(np.argmax(pred_probs))

            # Get actual regime by applying the SAME GMM to the next point
            next_point = scaler.transform(tensor[t:t + 1])
            actual_regime = int(gmm.predict(next_point)[0])

            # Baseline: most common regime in training
            most_common = int(np.bincount(train_labels).argmax())

            model_preds.append(pred_regime)
            model_probs.append(pred_probs.tolist())
            baseline_preds.append(most_common)
            actuals.append(actual_regime)

            window_details.append({
                'train_end': t,
                'predicted': pred_regime,
                'actual': actual_regime,
                'baseline': most_common,
                'pred_probs': pred_probs.tolist()
            })

        # Compute metrics
        model_metrics = self._compute_metrics(
            np.array(actuals), np.array(model_preds),
            np.array(model_probs), self.k
        )
        baseline_metrics = self._compute_metrics(
            np.array(actuals), np.array(baseline_preds),
            None, self.k
        )

        return {
            'model': model_metrics,
            'baseline': baseline_metrics,
            'n_eval_points': len(actuals),
            'windows': window_details
        }

    @staticmethod
    def _estimate_transition_matrix(labels: np.ndarray, k: int) -> np.ndarray:
        counts = np.zeros((k, k))
        for i in range(len(labels) - 1):
            counts[labels[i], labels[i + 1]] += 1
        row_sums = counts.sum(axis=1, keepdims=True)
        return np.divide(counts, row_sums,
                         where=row_sums > 0,
                         out=np.full_like(counts, 1.0 / k))

    @staticmethod
    def _compute_metrics(actuals, preds, probs, k) -> Dict:
        acc = float(accuracy_score(actuals, preds))
        f1 = float(f1_score(actuals, preds, average='macro', zero_division=0))

        if probs is not None:
            try:
                ll = float(log_loss(actuals, probs, labels=list(range(k))))
            except Exception:
                ll = float('nan')
        else:
            ll = float('nan')

        prec, rec, f1_per, _ = precision_recall_fscore_support(
            actuals, preds, labels=list(range(k)), zero_division=0
        )
        per_regime = {}
        for r in range(k):
            per_regime[f'regime_{r}'] = {
                'precision': float(prec[r]),
                'recall': float(rec[r]),
                'f1': float(f1_per[r])
            }

        return {
            'accuracy': acc,
            'f1_score': f1,
            'log_loss': ll,
            'per_regime': per_regime,
            'n_samples': len(actuals)
        }
