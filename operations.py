# operations.py
"""
Reproducibility utilities: seed control, execution manifests, and window
calculation.  Enterprise operations scaffolding (PagerDuty, SRE webhooks,
publication freeze, scheduling loop) has been removed — those concerns
belong in a deployment layer, not in the research pipeline.
"""

import json
import numpy as np
from typing import Dict, Optional, Any, Tuple
from datetime import datetime
from dateutil.relativedelta import relativedelta
import os
import hashlib
import random
try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
from dotenv import load_dotenv
import pandas as pd


class SchedulingReproducibility:
    """Seed control, execution manifests, and window calculation."""

    def __init__(self, pipeline_executor=None):
        self.pipeline_executor = pipeline_executor
        self.window_length_years = 10
        self.advance_months = 6
        self.state_file = "scheduler_state.json"

        load_dotenv()
        self.numpy_seed = int(os.getenv('NUMPY_SEED', '42'))
        self.random_seed = int(os.getenv('RANDOM_SEED', '42'))
        self.torch_seed = int(os.getenv('TORCH_SEED', '42'))

        self.manifest_dir = "execution_manifests"
        os.makedirs(self.manifest_dir, exist_ok=True)

        self._set_global_seeds()

    def _set_global_seeds(self) -> None:
        """Set all random seeds for reproducibility."""
        np.random.seed(self.numpy_seed)
        random.seed(self.random_seed)

        if _HAS_TORCH:
            torch.manual_seed(self.torch_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(self.torch_seed)
                torch.cuda.manual_seed_all(self.torch_seed)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False

    def calculate_window_dates(self, reference_date: Optional[datetime] = None) -> Tuple[str, str]:
        """Calculate window start and end dates."""
        if reference_date is None:
            reference_date = datetime.now()

        state = self._load_state()

        if state is None:
            window_end = reference_date.date()
            window_start = window_end - relativedelta(years=self.window_length_years)
        else:
            prev_start = datetime.fromisoformat(state['window_start']).date()
            prev_end = datetime.fromisoformat(state['window_end']).date()
            window_start = prev_start + relativedelta(months=self.advance_months)
            window_end = prev_end + relativedelta(months=self.advance_months)

        return window_start.isoformat(), window_end.isoformat()

    def emit_manifest(self, step_name: str, inputs: Dict[str, Any],
                      outputs: Dict[str, Any], window_end: str) -> str:
        """Emit execution manifest for reproducibility."""
        input_hash = self._calculate_hash(inputs)
        output_hash = self._calculate_hash(outputs)

        manifest = {
            'step_name': step_name,
            'window_end': window_end,
            'execution_timestamp': datetime.utcnow().isoformat(),
            'inputs': {
                'hash': input_hash,
                'details': self._serialize_for_manifest(inputs)
            },
            'outputs': {
                'hash': output_hash,
                'details': self._serialize_for_manifest(outputs)
            },
            'environment': {
                'numpy_seed': self.numpy_seed,
                'random_seed': self.random_seed,
                'torch_seed': self.torch_seed,
                'numpy_version': np.__version__,
                'torch_version': torch.__version__ if _HAS_TORCH else 'N/A'
            }
        }

        filename = f"manifest_{step_name}_{window_end}_{output_hash[:8]}.json"
        filepath = os.path.join(self.manifest_dir, filename)

        with open(filepath, 'w') as f:
            json.dump(manifest, f, indent=2)

        return filepath

    def save_execution_state(self, window_start: str, window_end: str,
                             result: Dict) -> None:
        """Save scheduler state after execution."""
        state = {
            'window_start': window_start,
            'window_end': window_end,
            'last_execution': datetime.now().isoformat(),
            'execution_result': result,
            'window_length_years': self.window_length_years,
            'advance_months': self.advance_months
        }
        with open(self.state_file, 'w') as f:
            json.dump(state, f, indent=2)

    def create_synthetic_test_data(self, n_samples: int = 1000,
                                   n_features: int = 10,
                                   n_regimes: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """Create synthetic Gaussian data for testing."""
        rng = np.random.RandomState(self.numpy_seed)
        regime_centers = rng.randn(n_regimes, n_features) * 3

        features = []
        labels = []
        samples_per_regime = n_samples // n_regimes

        for regime in range(n_regimes):
            regime_data = rng.randn(samples_per_regime, n_features)
            regime_data += regime_centers[regime]
            features.append(regime_data)
            labels.extend([regime] * samples_per_regime)

        features = np.vstack(features)
        labels = np.array(labels)

        shuffle_idx = rng.permutation(len(labels))
        return features[shuffle_idx], labels[shuffle_idx]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_state(self) -> Optional[Dict]:
        if os.path.exists(self.state_file):
            with open(self.state_file, 'r') as f:
                return json.load(f)
        return None

    def _calculate_hash(self, data: Any) -> str:
        if isinstance(data, dict):
            stable_str = json.dumps(data, sort_keys=True, default=str)
        elif isinstance(data, (list, tuple)):
            stable_str = json.dumps(list(data), default=str)
        elif isinstance(data, np.ndarray):
            stable_str = np.array2string(data, separator=',')
        elif isinstance(data, (pd.DataFrame, pd.Series)):
            stable_str = data.to_csv(index=False)
        else:
            stable_str = str(data)
        return hashlib.sha256(stable_str.encode()).hexdigest()

    def _serialize_for_manifest(self, data: Any) -> Any:
        if isinstance(data, np.ndarray):
            return {
                'type': 'numpy_array',
                'shape': data.shape,
                'dtype': str(data.dtype),
                'sample': data.flat[:5].tolist() if data.size > 0 else []
            }
        elif isinstance(data, (pd.DataFrame, pd.Series)):
            return {
                'type': type(data).__name__,
                'shape': data.shape,
                'columns': list(data.columns) if hasattr(data, 'columns') else None
            }
        elif isinstance(data, dict):
            return {k: self._serialize_for_manifest(v) for k, v in data.items()}
        elif isinstance(data, (list, tuple)):
            return [self._serialize_for_manifest(item) for item in data[:5]]
        else:
            return str(data)
