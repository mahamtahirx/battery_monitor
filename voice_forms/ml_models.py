"""
ML Model loader for anomaly detection.
Supports ALGAN, GAN, and BERT models.

Based on the training notebooks:
- BERT: Uses transformer encoder for sequence reconstruction
- Features: terminal_voltage, terminal_current, temperature, charge_current, 
            charge_voltage, time, capacity, SOH
- Sequence length: 50
"""
import os
import numpy as np
from pathlib import Path

# Lazy load tensorflow to avoid startup overhead
_tf = None
_models_cache = {}

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / 'models'

# Feature columns expected by the models
FEATURE_COLS = [
    'terminal_voltage',
    'terminal_current', 
    'temperature',
    'charge_current',
    'charge_voltage',
    'time',
    'capacity',
    'soh'
]
SEQ_LEN = 50
NUM_FEATURES = 8


def get_tf():
    """Lazy load TensorFlow"""
    global _tf
    if _tf is None:
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        import tensorflow as tf
        tf.get_logger().setLevel('ERROR')
        _tf = tf
    return _tf


def get_joblib():
    """Lazy load joblib"""
    import joblib
    return joblib


class BERTModel:
    """
    BERT-based anomaly detector using transformer encoder.
    Uses reconstruction error for anomaly detection.
    """
    
    def __init__(self):
        self.model = None
        self.threshold = None
        self._loaded = False
    
    def load(self):
        if self._loaded:
            return
        
        tf = get_tf()
        model_path = MODELS_DIR / 'bert'
        
        # Load model without compiling (we only need predict)
        self.model = tf.keras.models.load_model(
            str(model_path / 'bert_anomaly_battery.h5'),
            compile=False
        )
        
        # Load threshold
        self.threshold = float(np.load(str(model_path / 'anomaly_threshold.npy')))
        self._loaded = True
        print(f"BERT model loaded. Threshold: {self.threshold}")
    
    def predict(self, data: np.ndarray) -> tuple:
        """
        Predict anomalies using BERT reconstruction error.
        
        Args:
            data: numpy array of shape (n_samples, n_features) or (n_sequences, seq_len, n_features)
        
        Returns:
            (is_anomaly_array, anomaly_scores)
        """
        self.load()
        
        # If flat data, create sequences
        if len(data.shape) == 2:
            sequences = self._create_sequences(data)
        else:
            sequences = data
        
        if len(sequences) == 0:
            return np.array([]), np.array([])
        
        # Predict reconstruction
        reconstructed = self.model.predict(sequences, verbose=0)
        
        # Calculate reconstruction error (MSE per sequence)
        reconstruction_error = np.mean(np.square(sequences - reconstructed), axis=(1, 2))
        
        # Determine anomalies
        is_anomaly = reconstruction_error > self.threshold
        
        # Normalize scores to 0-1 range for display
        max_err = max(reconstruction_error.max(), self.threshold * 2)
        anomaly_scores = reconstruction_error / max_err
        
        return is_anomaly, anomaly_scores
    
    def _create_sequences(self, data: np.ndarray) -> np.ndarray:
        """Create sequences from flat data."""
        if len(data) < SEQ_LEN:
            # Pad with zeros if not enough data
            padded = np.zeros((SEQ_LEN, data.shape[1]))
            padded[:len(data)] = data
            return np.array([padded], dtype=np.float32)
        
        sequences = []
        for i in range(len(data) - SEQ_LEN + 1):
            sequences.append(data[i:i + SEQ_LEN])
        return np.array(sequences, dtype=np.float32)


class ALGANModel:
    """
    ALGAN (Adversarial Learned GAN) anomaly detector.
    Uses discriminator score for anomaly detection.
    """
    
    def __init__(self):
        self.discriminator = None
        self.generator = None
        self.scaler = None
        self.threshold = None
        self._loaded = False
    
    def load(self):
        if self._loaded:
            return
        
        tf = get_tf()
        joblib = get_joblib()
        model_path = MODELS_DIR / 'algan'
        
        self.discriminator = tf.keras.models.load_model(
            str(model_path / 'battery_algan_discriminator.h5'),
            compile=False
        )
        self.generator = tf.keras.models.load_model(
            str(model_path / 'battery_algan_generator.h5'),
            compile=False
        )
        self.scaler = joblib.load(str(model_path / 'minmax_scaler.joblib'))
        self.threshold = joblib.load(str(model_path / 'anomaly_threshold.joblib'))
        self._loaded = True
        print(f"ALGAN model loaded. Threshold: {self.threshold}")
    
    def predict(self, data: np.ndarray) -> tuple:
        """
        Predict anomalies using ALGAN discriminator.
        
        Args:
            data: numpy array of shape (n_samples, n_features)
        
        Returns:
            (is_anomaly_array, anomaly_scores)
        """
        self.load()
        
        # Ensure 2D
        if len(data.shape) == 3:
            # Flatten sequences to 2D
            data = data.reshape(-1, data.shape[-1])
        
        # Scale data
        try:
            scaled_data = self.scaler.transform(data)
        except Exception:
            # If scaler fails, normalize manually
            scaled_data = (data - data.min(axis=0)) / (data.max(axis=0) - data.min(axis=0) + 1e-10)
        
        # Get discriminator scores (higher = more real/normal)
        scores = self.discriminator.predict(scaled_data, verbose=0).flatten()
        
        # Convert to anomaly scores (lower discriminator score = more anomalous)
        anomaly_scores = 1 - scores
        
        # Determine anomalies
        is_anomaly = anomaly_scores > self.threshold
        
        return is_anomaly, anomaly_scores


class GANModel:
    """
    Standard GAN anomaly detector.
    Uses discriminator score for anomaly detection.
    """
    
    def __init__(self):
        self.discriminator = None
        self.scaler = None
        self.threshold = None
        self._loaded = False
    
    def load(self):
        if self._loaded:
            return
        
        tf = get_tf()
        joblib = get_joblib()
        model_path = MODELS_DIR / 'gan'
        
        self.discriminator = tf.keras.models.load_model(
            str(model_path / 'battery_gan_discriminator.h5'),
            compile=False
        )
        self.scaler = joblib.load(str(model_path / 'min_max_scaler.joblib'))
        self.threshold = joblib.load(str(model_path / 'simple_mean_threshold.joblib'))
        self._loaded = True
        print(f"GAN model loaded. Threshold: {self.threshold}")
    
    def predict(self, data: np.ndarray) -> tuple:
        """
        Predict anomalies using GAN discriminator.
        
        Args:
            data: numpy array of shape (n_samples, n_features)
        
        Returns:
            (is_anomaly_array, anomaly_scores)
        """
        self.load()
        
        # Ensure 2D
        if len(data.shape) == 3:
            data = data.reshape(-1, data.shape[-1])
        
        # Scale data
        try:
            scaled_data = self.scaler.transform(data)
        except Exception:
            scaled_data = (data - data.min(axis=0)) / (data.max(axis=0) - data.min(axis=0) + 1e-10)
        
        # Get discriminator scores
        scores = self.discriminator.predict(scaled_data, verbose=0).flatten()
        
        # Convert to anomaly scores
        anomaly_scores = 1 - scores
        
        # Determine anomalies
        is_anomaly = anomaly_scores > self.threshold
        
        return is_anomaly, anomaly_scores


def get_model(model_type: str):
    """
    Get or create a cached model instance.
    
    Args:
        model_type: One of 'algan', 'gan', 'bert'
    
    Returns:
        Model instance
    """
    global _models_cache
    
    model_type = model_type.lower()
    
    if model_type not in _models_cache:
        if model_type == 'algan':
            _models_cache[model_type] = ALGANModel()
        elif model_type == 'gan':
            _models_cache[model_type] = GANModel()
        elif model_type == 'bert':
            _models_cache[model_type] = BERTModel()
        else:
            raise ValueError(f"Unknown model type: {model_type}. Use 'algan', 'gan', or 'bert'")
    
    return _models_cache[model_type]


def detect_anomalies(data: np.ndarray, model_type: str = 'bert') -> tuple:
    """
    Detect anomalies in battery data using specified model.
    
    Args:
        data: numpy array of shape (n_samples, n_features)
        model_type: 'algan', 'gan', or 'bert'
    
    Returns:
        (is_anomaly_array, anomaly_scores)
    """
    model = get_model(model_type)
    return model.predict(data)


def prepare_data_for_model(records: list) -> np.ndarray:
    """
    Prepare data records for model input.
    
    Args:
        records: List of dicts with battery data fields
    
    Returns:
        numpy array ready for model input
    """
    data = []
    for record in records:
        row = [
            float(record.get('terminal_voltage', 0) or 0),
            float(record.get('terminal_current', 0) or 0),
            float(record.get('temperature', 0) or 0),
            float(record.get('charge_current', 0) or 0),
            float(record.get('charge_voltage', 0) or 0),
            float(record.get('time', 0) or 0),
            float(record.get('capacity', 0) or 0),
            float(record.get('soh', 0) or 0),
        ]
        data.append(row)
    
    return np.array(data, dtype=np.float32)
