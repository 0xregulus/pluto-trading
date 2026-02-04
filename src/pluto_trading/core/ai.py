from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

from .models import Trade


@dataclass
class PredictionResult:
    predicted_return: float
    last_price: float


@dataclass(frozen=True)
class IndicatorFeatureSnapshot:
    """Latest indicator context fed into the predictor."""

    rsi: Optional[float] = None
    macd_histogram: Optional[float] = None
    fear_greed: Optional[float] = None

    def as_vector(self) -> np.ndarray:
        rsi_norm = 0.0 if self.rsi is None else (self.rsi - 50.0) / 50.0
        macd_hist = 0.0 if self.macd_histogram is None else self.macd_histogram
        fg_norm = 0.0 if self.fear_greed is None else (self.fear_greed - 50.0) / 50.0
        return np.array([rsi_norm, macd_hist, fg_norm], dtype=float)


class FeatureEngineer:
    """Transforms trades into feature matrices suitable for online learning."""

    def __init__(self, *, lookback: int, horizon: int, max_buffer: int = 512) -> None:
        self.lookback = lookback
        self.horizon = horizon
        self.max_buffer = max_buffer
        self._buffer: deque[Trade] = deque()
        self._context_buffer: deque[IndicatorFeatureSnapshot] = deque()
        self._seen_ids: set[str] = set()

    def ingest(
        self,
        trades: Iterable[Trade],
        *,
        context: Optional[IndicatorFeatureSnapshot] = None,
    ) -> int:
        """Add new trades to the rolling buffer."""
        new = 0
        snapshot = context or (self._context_buffer[-1] if self._context_buffer else IndicatorFeatureSnapshot())
        for trade in sorted(trades, key=lambda t: t.timestamp):
            if trade.id in self._seen_ids:
                continue
            self._buffer.append(trade)
            self._context_buffer.append(snapshot)
            self._seen_ids.add(trade.id)
            new += 1
            if len(self._buffer) > self.max_buffer:
                old = self._buffer.popleft()
                self._seen_ids.discard(old.id)
                if self._context_buffer:
                    self._context_buffer.popleft()
        return new

    def training_batch(self) -> Tuple[np.ndarray, np.ndarray]:
        trades = list(self._buffer)
        contexts = list(self._context_buffer)
        min_size = self.lookback + self.horizon + 1
        if len(trades) < min_size:
            return np.empty((0, 0)), np.empty((0,))

        prices = np.array([float(t.price) for t in trades], dtype=float)
        volumes = np.array([float(t.amount) for t in trades], dtype=float)
        order_flow = np.array(
            [1.0 if (t.taker_side or "").lower() == "buy" else -1.0 for t in trades], dtype=float
        )

        features = []
        targets = []
        for idx in range(self.lookback, len(trades) - self.horizon):
            window_prices = prices[idx - self.lookback : idx]
            window_volumes = volumes[idx - self.lookback : idx]
            window_flow = order_flow[idx - self.lookback : idx]
            target_prices = prices[idx : idx + self.horizon]
            context = contexts[idx - 1] if idx - 1 < len(contexts) else None
            feature_vec = self._build_features(window_prices, window_volumes, window_flow, context)
            if feature_vec is None:
                continue
            future_return = float(np.log(target_prices[-1] / window_prices[-1]))
            features.append(feature_vec)
            targets.append(future_return)

        if not features:
            return np.empty((0, 0)), np.empty((0,))

        return np.vstack(features), np.array(targets, dtype=float)

    def latest_features(self) -> Optional[np.ndarray]:
        if len(self._buffer) < self.lookback:
            return None
        trades = list(self._buffer)[-self.lookback :]
        prices = np.array([float(t.price) for t in trades], dtype=float)
        volumes = np.array([float(t.amount) for t in trades], dtype=float)
        order_flow = np.array(
            [1.0 if (t.taker_side or "").lower() == "buy" else -1.0 for t in trades], dtype=float
        )
        context = self._context_buffer[-1] if self._context_buffer else None
        return self._build_features(prices, volumes, order_flow, context)

    def last_price(self) -> Optional[float]:
        if not self._buffer:
            return None
        return float(self._buffer[-1].price)

    def _build_features(
        self,
        prices: np.ndarray,
        volumes: np.ndarray,
        flow: np.ndarray,
        context: Optional[IndicatorFeatureSnapshot],
    ) -> Optional[np.ndarray]:
        if len(prices) < 3:
            return None
        log_returns = np.diff(np.log(prices))
        last_return = log_returns[-1]
        mean_return_short = log_returns[-min(3, len(log_returns)) :].mean()
        mean_return_long = log_returns.mean()
        volatility = log_returns.std() if len(log_returns) > 1 else 0.0
        momentum_short = (prices[-1] - prices[-3]) / prices[-3]
        momentum_long = (prices[-1] - prices[0]) / prices[0]
        avg_volume = volumes.mean()
        last_volume_ratio = volumes[-1] / (avg_volume + 1e-8)
        signed_volume = (flow * volumes)
        order_flow_ratio = signed_volume.sum() / (volumes.sum() + 1e-8)
        price_range = (prices.max() - prices.min()) / prices[-1]
        poly = np.polyfit(np.arange(len(prices)), prices, 1)
        slope = poly[0]
        vwap = np.average(prices, weights=volumes)
        vwap_ratio = (prices[-1] - vwap) / (vwap + 1e-8)
        volume_slope = np.polyfit(np.arange(len(volumes)), volumes, 1)[0] / (avg_volume + 1e-8)
        flow_std = signed_volume.std() if signed_volume.size else 0.0
        drawdown = (prices.max() - prices[-1]) / (prices.max() + 1e-8)
        runup = (prices[-1] - prices.min()) / (prices[-1] + 1e-8)
        centered = log_returns - log_returns.mean()
        skew = (
            (centered**3).mean() / ((centered.std() + 1e-6) ** 3)
            if len(centered) > 2
            else 0.0
        )

        feature_core = [
            last_return,
            mean_return_short,
            mean_return_long,
            volatility,
            momentum_short,
            momentum_long,
            last_volume_ratio,
            order_flow_ratio,
            price_range,
            slope / (prices[-1] + 1e-8),
            vwap_ratio,
            volume_slope,
            flow_std,
            drawdown,
            runup,
            skew,
        ]
        context_vec = context.as_vector() if context is not None else np.zeros(3, dtype=float)
        return np.concatenate([np.array(feature_core, dtype=float), context_vec])


class FeatureScaler:
    """Simple online feature scaler (mean/std)."""

    def __init__(self) -> None:
        self.count = 0
        self.mean: Optional[np.ndarray] = None
        self.var: Optional[np.ndarray] = None

    def partial_fit(self, data: np.ndarray) -> None:
        if data.ndim == 1:
            data = data[None, :]
        if self.mean is None:
            self.mean = data.mean(axis=0)
            self.var = data.var(axis=0) + 1e-6
            self.count = data.shape[0]
            return

        new_count = data.shape[0]
        new_mean = data.mean(axis=0)
        new_var = data.var(axis=0) + 1e-6
        total = self.count + new_count
        delta = new_mean - self.mean
        self.mean = (self.mean * self.count + new_mean * new_count) / total
        self.var = (
            (self.var * self.count + new_var * new_count + (delta**2) * self.count * new_count / total)
            / total
        )
        self.count = total

    def transform(self, data: np.ndarray) -> np.ndarray:
        if self.mean is None or self.var is None:
            return data
        return (data - self.mean) / np.sqrt(self.var)

    def partial_fit_transform(self, data: np.ndarray) -> np.ndarray:
        self.partial_fit(data)
        return self.transform(data)


class OnlineLinearRegressor:
    """A lightweight online linear regressor using gradient descent."""

    def __init__(self, *, learning_rate: float = 0.05, l2: float = 1e-4) -> None:
        self.learning_rate = learning_rate
        self.l2 = l2
        self.weights: Optional[np.ndarray] = None
        self.bias: float = 0.0

    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.size == 0:
            return
        if X.ndim == 1:
            X = X[None, :]
        if y.ndim == 1:
            y = y[:, None]
        if self.weights is None:
            self.weights = np.zeros(X.shape[1], dtype=float)
        preds = (X @ self.weights + self.bias).reshape(-1, 1)
        errors = preds - y
        grad_w = (X.T @ errors).reshape(-1) / len(X) + self.l2 * self.weights
        grad_b = float(errors.mean())
        self.weights -= self.learning_rate * grad_w
        self.bias -= self.learning_rate * grad_b

    def predict(self, X: np.ndarray) -> float:
        if self.weights is None:
            return 0.0
        if X.ndim > 1:
            X = X.flatten()
        return float(X @ self.weights + self.bias)

    @property
    def ready(self) -> bool:
        return self.weights is not None


class OnlineLogisticRegressor:
    """Online logistic regression that emits probabilistic signals."""

    def __init__(self, *, learning_rate: float = 0.05, l2: float = 1e-4) -> None:
        self.learning_rate = learning_rate
        self.l2 = l2
        self.weights: Optional[np.ndarray] = None
        self.bias: float = 0.0

    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.size == 0:
            return
        if X.ndim == 1:
            X = X[None, :]
        targets = (y.reshape(-1) > 0).astype(float)
        if self.weights is None:
            self.weights = np.zeros(X.shape[1], dtype=float)
        logits = X @ self.weights + self.bias
        preds = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
        errors = preds - targets
        grad_w = (X.T @ errors) / len(X) + self.l2 * self.weights
        grad_b = float(errors.mean())
        self.weights -= self.learning_rate * grad_w
        self.bias -= self.learning_rate * grad_b

    def predict(self, X: np.ndarray) -> float:
        if self.weights is None:
            return 0.0
        if X.ndim > 1:
            X = X.flatten()
        logit = float(X @ self.weights + self.bias)
        prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -20, 20)))
        return prob - 0.5

    @property
    def ready(self) -> bool:
        return self.weights is not None


class OnlineNeuralRegressor:
    """Single hidden-layer neural network trained via SGD."""

    def __init__(
        self,
        *,
        hidden_size: int = 32,
        learning_rate: float = 5e-3,
        l2: float = 1e-5,
        clip_value: float = 1.0,
        seed: Optional[int] = None,
    ) -> None:
        self.hidden_size = max(4, hidden_size)
        self.learning_rate = learning_rate
        self.l2 = l2
        self.clip_value = clip_value
        self._rng = np.random.default_rng(seed)
        self.W1: Optional[np.ndarray] = None
        self.b1: Optional[np.ndarray] = None
        self.W2: Optional[np.ndarray] = None
        self.b2: float = 0.0
        self._input_dim: Optional[int] = None

    def _ensure_initialized(self, input_dim: int) -> None:
        if self.W1 is not None and self.W2 is not None:
            return
        self._input_dim = input_dim
        limit = np.sqrt(6 / (input_dim + self.hidden_size))
        self.W1 = self._rng.uniform(-limit, limit, size=(input_dim, self.hidden_size))
        self.b1 = np.zeros(self.hidden_size, dtype=float)
        self.W2 = self._rng.uniform(-limit, limit, size=(self.hidden_size,))
        self.b2 = 0.0

    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.size == 0:
            return
        if X.ndim == 1:
            X = X[None, :]
        targets = y.reshape(-1)
        self._ensure_initialized(X.shape[1])
        assert self.W1 is not None and self.W2 is not None and self.b1 is not None
        for row, target in zip(X, targets):
            z1 = row @ self.W1 + self.b1
            hidden = np.maximum(0.0, z1)
            output = float(hidden @ self.W2 + self.b2)
            error = output - float(target)
            grad_out = np.clip(error, -self.clip_value, self.clip_value)
            grad_W2 = hidden * grad_out + self.l2 * self.W2
            grad_b2 = grad_out
            grad_hidden = grad_out * self.W2
            grad_z1 = grad_hidden * (z1 > 0)
            grad_W1 = np.outer(row, grad_z1) + self.l2 * self.W1
            grad_b1 = grad_z1
            self.W2 -= self.learning_rate * grad_W2
            self.b2 -= self.learning_rate * grad_b2
            self.W1 -= self.learning_rate * grad_W1
            self.b1 -= self.learning_rate * grad_b1

    def predict(self, X: np.ndarray) -> float:
        if self.W1 is None or self.W2 is None or self.b1 is None:
            return 0.0
        if X.ndim > 1:
            X = X.flatten()
        z1 = X @ self.W1 + self.b1
        hidden = np.maximum(0.0, z1)
        return float(hidden @ self.W2 + self.b2)

    @property
    def ready(self) -> bool:
        return self.W1 is not None and self.W2 is not None


class EchoStateNetworkRegressor:
    """Reservoir-computing regressor for richer temporal representation."""

    def __init__(
        self,
        *,
        reservoir_size: int = 256,
        spectral_radius: float = 0.9,
        leak_rate: float = 0.3,
        input_scale: float = 0.5,
        learning_rate: float = 5e-3,
        l2: float = 1e-5,
        seed: Optional[int] = None,
    ) -> None:
        self.reservoir_size = max(8, reservoir_size)
        self.spectral_radius = max(1e-4, spectral_radius)
        self.leak_rate = min(1.0, max(1e-4, leak_rate))
        self.input_scale = max(1e-4, input_scale)
        self.learning_rate = learning_rate
        self.l2 = l2
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._Win: Optional[np.ndarray] = None
        self._W: Optional[np.ndarray] = None
        self._state: Optional[np.ndarray] = None
        self.weights: Optional[np.ndarray] = None
        self.bias: float = 0.0
        self._input_dim: Optional[int] = None

    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.size == 0:
            return
        if X.ndim == 1:
            X = X[None, :]
        y_flat = y.reshape(-1)
        self._ensure_initialized(X.shape[1])
        assert self.weights is not None
        for row, target in zip(X, y_flat):
            features = self._forward(row, update_state=True)
            prediction = float(features @ self.weights + self.bias)
            error = prediction - float(target)
            grad_w = features * error + self.l2 * self.weights
            self.weights -= self.learning_rate * grad_w
            self.bias -= self.learning_rate * error

    def predict(self, X: np.ndarray) -> float:
        if not self.ready:
            return 0.0
        if X.ndim > 1:
            X = X.flatten()
        features = self._forward(X, update_state=False)
        return float(features @ self.weights + self.bias)

    def _ensure_initialized(self, input_dim: int) -> None:
        if self._Win is not None and self._W is not None and self._state is not None:
            return
        self._input_dim = input_dim
        self._Win = self._rng.normal(scale=self.input_scale, size=(self.reservoir_size, input_dim))
        raw_W = self._rng.normal(size=(self.reservoir_size, self.reservoir_size))
        eigenvalues = np.linalg.eigvals(raw_W)
        spectral = np.max(np.abs(eigenvalues))
        if spectral == 0:
            spectral = 1.0
        self._W = (raw_W / spectral) * self.spectral_radius
        self._state = np.zeros(self.reservoir_size, dtype=float)
        self.weights = np.zeros(self.reservoir_size + input_dim, dtype=float)

    def _forward(self, inputs: np.ndarray, *, update_state: bool) -> np.ndarray:
        if self._Win is None or self._W is None or self._state is None:
            raise RuntimeError("ESN regressor not initialized")
        reservoir_input = self._Win @ inputs
        reservoir_feedback = self._W @ self._state
        new_state = (1.0 - self.leak_rate) * self._state + self.leak_rate * np.tanh(
            reservoir_input + reservoir_feedback
        )
        if update_state:
            self._state = new_state
        return np.concatenate([inputs, new_state])

    @property
    def ready(self) -> bool:
        return self.weights is not None


class PricePredictor:
    """Wraps the feature engineer and online model to deliver price predictions."""

    def __init__(
        self,
        *,
        lookback: int,
        horizon: int,
        model_type: str = "linear",
        model_params: Optional[Dict[str, float]] = None,
        state_path: Optional[str | Path] = None,
    ) -> None:
        self.engineer = FeatureEngineer(lookback=lookback, horizon=horizon, max_buffer=lookback * 20)
        self.scaler = FeatureScaler()
        self.model_type = (model_type or "linear").lower()
        self.model_params = model_params or {}
        self.model = self._build_model()
        self.state_path = Path(state_path) if state_path else None
        self._last_prediction: Optional[PredictionResult] = None
        if self.state_path:
            self._load_state()

    def _build_model(self):
        if self.model_type == "esn":
            return EchoStateNetworkRegressor(
                reservoir_size=int(self.model_params.get("reservoir_size", 256)),
                spectral_radius=float(self.model_params.get("spectral_radius", 0.9)),
                leak_rate=float(self.model_params.get("leak_rate", 0.3)),
                input_scale=float(self.model_params.get("input_scale", 0.5)),
                learning_rate=float(self.model_params.get("learning_rate", 5e-3)),
                l2=float(self.model_params.get("l2", 1e-5)),
            )
        if self.model_type == "logistic":
            return OnlineLogisticRegressor(
                learning_rate=float(self.model_params.get("learning_rate", 0.05)),
                l2=float(self.model_params.get("l2", 1e-4)),
            )
        if self.model_type == "nn":
            return OnlineNeuralRegressor(
                hidden_size=int(self.model_params.get("hidden_size", 32)),
                learning_rate=float(self.model_params.get("learning_rate", 5e-3)),
                l2=float(self.model_params.get("l2", 1e-5)),
                clip_value=float(self.model_params.get("clip", 1.0)),
            )
        learning_rate = float(self.model_params.get("learning_rate", 0.05))
        l2 = float(self.model_params.get("l2", 1e-4))
        return OnlineLinearRegressor(learning_rate=learning_rate, l2=l2)

    def ingest(
        self,
        trades: Iterable[Trade],
        *,
        context: Optional[IndicatorFeatureSnapshot] = None,
    ) -> None:
        new = self.engineer.ingest(trades, context=context)
        if new == 0:
            return
        X, y = self.engineer.training_batch()
        if X.size and y.size:
            scaled = self.scaler.partial_fit_transform(X)
            self.model.partial_fit(scaled, y)
        features = self.engineer.latest_features()
        last_price = self.engineer.last_price()
        if features is None or last_price is None or not self.model.ready:
            self._last_prediction = None
            return
        normalized = self.scaler.transform(features)
        predicted_return = self.model.predict(normalized)
        self._last_prediction = PredictionResult(
            predicted_return=predicted_return,
            last_price=last_price,
        )
        self._persist_state()

    @property
    def last_prediction(self) -> Optional[PredictionResult]:
        return self._last_prediction

    def _persist_state(self) -> None:
        if not self.state_path or not self.model.ready:
            return
        payload = self._serialize_state()
        if payload is None:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.state_path, **payload)
        except Exception:
            pass

    def _serialize_state(self) -> Optional[dict[str, np.ndarray]]:
        state: dict[str, np.ndarray] = {"model_type": np.array(self.model_type)}
        if self.scaler.mean is not None:
            state["scaler_mean"] = self.scaler.mean
        if self.scaler.var is not None:
            state["scaler_var"] = self.scaler.var
        state["scaler_count"] = np.array([self.scaler.count], dtype=float)
        if isinstance(self.model, OnlineLinearRegressor):
            if self.model.weights is None:
                return None
            state["model_weights"] = self.model.weights
            state["model_bias"] = np.array([self.model.bias], dtype=float)
        elif isinstance(self.model, OnlineLogisticRegressor):
            if self.model.weights is None:
                return None
            state["model_weights"] = self.model.weights
            state["model_bias"] = np.array([self.model.bias], dtype=float)
        elif isinstance(self.model, OnlineNeuralRegressor):
            if self.model.W1 is None or self.model.W2 is None or self.model.b1 is None:
                return None
            state["nn_w1"] = self.model.W1
            state["nn_b1"] = self.model.b1
            state["nn_w2"] = self.model.W2
            state["nn_b2"] = np.array([self.model.b2], dtype=float)
            if self.model._input_dim is not None:
                state["nn_input_dim"] = np.array([self.model._input_dim], dtype=int)
        elif isinstance(self.model, EchoStateNetworkRegressor):
            if (
                self.model.weights is None
                or self.model._Win is None
                or self.model._W is None
                or self.model._state is None
            ):
                return None
            state["esn_weights"] = self.model.weights
            state["esn_bias"] = np.array([self.model.bias], dtype=float)
            state["esn_win"] = self.model._Win
            state["esn_w"] = self.model._W
            state["esn_state"] = self.model._state
        else:
            return None
        return state

    def _load_state(self) -> None:
        if not self.state_path or not self.state_path.exists():
            return
        try:
            data = np.load(self.state_path, allow_pickle=True)
        except Exception:
            return
        files = set(data.files)
        stored_model_type = ""
        if "model_type" in files:
            stored_model_type = str(data["model_type"].reshape(-1)[0])
        if stored_model_type and stored_model_type != self.model_type:
            return
        if "scaler_mean" in files:
            self.scaler.mean = data["scaler_mean"]
        if "scaler_var" in files:
            self.scaler.var = data["scaler_var"]
        if "scaler_count" in files:
            self.scaler.count = int(data["scaler_count"].reshape(-1)[0])
        if isinstance(self.model, OnlineLinearRegressor):
            if "model_weights" in files and "model_bias" in files:
                self.model.weights = data["model_weights"]
                self.model.bias = float(data["model_bias"].reshape(-1)[0])
        elif isinstance(self.model, OnlineLogisticRegressor):
            if "model_weights" in files and "model_bias" in files:
                self.model.weights = data["model_weights"]
                self.model.bias = float(data["model_bias"].reshape(-1)[0])
        elif isinstance(self.model, OnlineNeuralRegressor):
            if {"nn_w1", "nn_w2", "nn_b1", "nn_b2"} <= files:
                self.model.W1 = data["nn_w1"]
                self.model.W2 = data["nn_w2"]
                self.model.b1 = data["nn_b1"]
                self.model.b2 = float(data["nn_b2"].reshape(-1)[0])
                if "nn_input_dim" in files:
                    self.model._input_dim = int(data["nn_input_dim"].reshape(-1)[0])
        elif isinstance(self.model, EchoStateNetworkRegressor):
            required = {"esn_weights", "esn_bias", "esn_win", "esn_w", "esn_state"}
            if required <= files:
                self.model.weights = data["esn_weights"]
                self.model.bias = float(data["esn_bias"].reshape(-1)[0])
                self.model._Win = data["esn_win"]
                self.model._W = data["esn_w"]
                self.model._state = data["esn_state"]
