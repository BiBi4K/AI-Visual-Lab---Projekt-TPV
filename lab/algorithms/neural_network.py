"""Pure-NumPy Multi-Layer Perceptron (MLP) designer and trainer for 2D datasets."""
import numpy as np

DATASETS = ("xor", "circle", "moons", "spiral")
FEATURES = ("x1", "x2", "x1_sq", "x2_sq", "x1_x2", "sin_x1", "sin_x2")
ACTIVATIONS = ("tanh", "relu", "leaky_relu", "sigmoid")
OPTIMIZERS = ("adam", "momentum", "sgd")


def _integer(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name}: wymagana liczba całkowita od {low} do {high}.")
    return value


def _real(value, name, low, high):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not np.isfinite(value) or not low <= value <= high):
        raise ValueError(f"{name}: wymagana liczba od {low} do {high}.")
    return float(value)


def generate_nn_dataset(dataset="xor", n_samples=200, noise=0.12, seed=42):
    """Generate a reproducible 2D binary classification dataset in roughly [-1, 1]^2."""
    if not isinstance(dataset, str) or dataset not in DATASETS:
        raise ValueError(f"Wybierz zbiór danych z: {', '.join(DATASETS)}.")
    n = _integer(n_samples, "Liczba punktów", 20, 600)
    noise = _real(noise, "Szum", 0.0, 0.5)
    seed = _integer(seed, "Seed", 0, 2**32 - 1)

    rng = np.random.default_rng(seed)
    half = n // 2
    other = n - half

    if dataset == "xor":
        x = rng.uniform(-0.9, 0.9, (n, 2))
        x += np.where(x >= 0, 0.08, -0.08)
        y = ((x[:, 0] * x[:, 1]) > 0).astype(int)
        x = x + rng.normal(0, noise, x.shape)
    elif dataset == "circle":
        r0 = rng.uniform(0.0, 0.45, half)
        a0 = rng.uniform(0, 2 * np.pi, half)
        c0 = np.column_stack((r0 * np.cos(a0), r0 * np.sin(a0)))

        r1 = rng.uniform(0.68, 0.95, other)
        a1 = rng.uniform(0, 2 * np.pi, other)
        c1 = np.column_stack((r1 * np.cos(a1), r1 * np.sin(a1)))

        x = np.vstack((c0, c1)) + rng.normal(0, noise, (n, 2))
        y = np.concatenate((np.ones(half, dtype=int), np.zeros(other, dtype=int)))
    elif dataset == "moons":
        t0 = rng.uniform(0, np.pi, half)
        c0 = np.column_stack((np.cos(t0) - 0.5, np.sin(t0) - 0.25)) * 0.65
        t1 = rng.uniform(0, np.pi, other)
        c1 = np.column_stack((0.5 - np.cos(t1), 0.25 - np.sin(t1) - 0.35)) * 0.65
        x = np.vstack((c0, c1)) + rng.normal(0, noise, (n, 2))
        y = np.concatenate((np.zeros(half, dtype=int), np.ones(other, dtype=int)))
    else:  # spiral
        t0 = np.linspace(0.08, 1.0, half)
        ang0 = 2.8 * np.pi * t0
        c0 = np.column_stack((t0 * np.cos(ang0), t0 * np.sin(ang0))) * 0.9

        t1 = np.linspace(0.08, 1.0, other)
        ang1 = 2.8 * np.pi * t1 + np.pi
        c1 = np.column_stack((t1 * np.cos(ang1), t1 * np.sin(ang1))) * 0.9

        x = np.vstack((c0, c1)) + rng.normal(0, noise * 0.5, (n, 2))
        y = np.concatenate((np.zeros(half, dtype=int), np.ones(other, dtype=int)))

    x = np.clip(x, -1.2, 1.2)
    order = rng.permutation(n)
    return {
        "points": np.round(x[order], 4).tolist(),
        "labels": y[order].tolist(),
        "dataset": dataset,
        "seed": seed,
    }


def _extract_features(points, feature_names):
    x1 = points[:, 0]
    x2 = points[:, 1]
    mapping = {
        "x1": x1,
        "x2": x2,
        "x1_sq": x1 * x1,
        "x2_sq": x2 * x2,
        "x1_x2": x1 * x2,
        "sin_x1": np.sin(np.pi * x1),
        "sin_x2": np.sin(np.pi * x2),
    }
    return np.column_stack([mapping[name] for name in feature_names])


def _activate(z, name):
    if name == "tanh":
        return np.tanh(z)
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "leaky_relu":
        return np.where(z > 0.0, z, 0.1 * z)
    clipped = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _activate_grad(z, a, name):
    if name == "tanh":
        return 1.0 - a * a
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "leaky_relu":
        return np.where(z > 0.0, 1.0, 0.1)
    return a * (1.0 - a)


def _sigmoid(z):
    clipped = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _validate_points_and_labels(points, labels):
    try:
        X = np.asarray(points, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError("Punkty muszą być parami liczb [x, y].") from exc
    if X.ndim != 2 or X.shape[1] != 2 or not 4 <= len(X) <= 600:
        raise ValueError("Podaj od 4 do 600 punktów treningowych.")
    if not np.isfinite(X).all() or (np.abs(X) > 2.0).any():
        raise ValueError("Współrzędne punktów muszą być skończone i należeć do [-2, 2].")

    try:
        y = np.asarray(labels, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError("Etykiety muszą być liczbami 0 lub 1.") from exc
    if y.ndim != 1 or len(y) != len(X) or not np.all((y == 0) | (y == 1)):
        raise ValueError("Etykiety muszą mieć tę samą długość co punkty i przyjmować wartości 0 lub 1.")
    return X, y.reshape(-1, 1)


def _forward(X_feat, weights, biases, activation):
    activations = [X_feat]
    pre_activations = []
    a = X_feat
    last_idx = len(weights) - 1
    for i, (W, b) in enumerate(zip(weights, biases)):
        z = a @ W + b
        pre_activations.append(z)
        a = _sigmoid(z) if i == last_idx else _activate(z, activation)
        activations.append(a)
    return activations, pre_activations


def _predict_grid(grid_feat, weights, biases, activation, resolution):
    a = grid_feat
    last_idx = len(weights) - 1
    for i, (W, b) in enumerate(zip(weights, biases)):
        z = a @ W + b
        a = _sigmoid(z) if i == last_idx else _activate(z, activation)
    quantized = np.rint(np.clip(a, 0.0, 1.0) * 100.0).astype(int)
    return quantized.reshape(resolution, resolution).tolist()


def train_network(body):
    """Validate architecture and train an MLP, returning full curves and animation snapshots."""
    X_raw, y = _validate_points_and_labels(body.get("points"), body.get("labels"))

    features = body.get("features", ["x1", "x2"])
    if (not isinstance(features, list) or not 1 <= len(features) <= len(FEATURES)
            or any(f not in FEATURES for f in features)):
        raise ValueError("Wybierz co najmniej jedną poprawną cechę wejściową.")
    features = [f for f in FEATURES if f in features]

    hidden = body.get("hidden_layers", [4, 4])
    if not isinstance(hidden, list) or len(hidden) > 4:
        raise ValueError("Sieć może mieć od 0 do 4 warstw ukrytych.")
    hidden_layers = [_integer(units, f"Neurony w warstwie {i + 1}", 1, 8)
                     for i, units in enumerate(hidden)]

    activation = body.get("activation", "tanh")
    if not isinstance(activation, str) or activation not in ACTIVATIONS:
        raise ValueError("Wybierz funkcję aktywacji: tanh, relu, leaky_relu lub sigmoid.")

    optimizer = body.get("optimizer", "adam")
    if not isinstance(optimizer, str) or optimizer not in OPTIMIZERS:
        raise ValueError("Wybierz optymalizator: adam, momentum lub sgd.")

    lr = _real(body.get("learning_rate", 0.05), "Learning rate", 0.001, 2.0)
    l2 = _real(body.get("l2", 0.0), "Regularyzacja L2", 0.0, 0.1)
    epochs = _integer(body.get("epochs", 150), "Liczba epok", 10, 400)
    seed = _integer(body.get("seed", 42), "Seed", 0, 2**32 - 1)
    resolution = _integer(body.get("resolution", 32), "Rozdzielczość siatki", 16, 48)

    X_feat = _extract_features(X_raw, features)
    layer_sizes = [len(features)] + hidden_layers + [1]

    rng = np.random.default_rng(seed)
    weights = []
    biases = []
    for i in range(len(layer_sizes) - 1):
        fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
        if i < len(layer_sizes) - 2 and activation in ("relu", "leaky_relu"):
            scale = np.sqrt(2.0 / fan_in)
        else:
            scale = np.sqrt(2.0 / (fan_in + fan_out))
        weights.append(rng.normal(0.0, scale, (fan_in, fan_out)))
        biases.append(np.zeros((1, fan_out)))

    axis = np.linspace(-1.25, 1.25, resolution)
    gx, gy = np.meshgrid(axis, axis)
    grid_points = np.column_stack((gx.ravel(), gy.ravel()))
    grid_feat = _extract_features(grid_points, features)

    max_frames = min(epochs + 1, 31)
    snapshot_set = set(np.unique(np.rint(np.linspace(0, epochs, max_frames)).astype(int)).tolist())

    m_w = [np.zeros_like(W) for W in weights]
    v_w = [np.zeros_like(W) for W in weights]
    m_b = [np.zeros_like(b) for b in biases]
    v_b = [np.zeros_like(b) for b in biases]

    n_samples = len(X_raw)
    loss_curve = []
    acc_curve = []
    snapshots = []
    diverged = False
    eps = 1e-12

    def evaluate():
        acts, _ = _forward(X_feat, weights, biases, activation)
        probs = np.clip(acts[-1], eps, 1.0 - eps)
        bce = -np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs))
        reg = 0.5 * l2 * sum(float(np.sum(W * W)) for W in weights) / n_samples
        loss = float(bce + reg)
        acc = float(np.mean((probs >= 0.5) == (y >= 0.5)))
        return acts, loss, acc

    def make_snapshot(epoch_idx, loss, acc):
        return {
            "epoch": int(epoch_idx),
            "loss": round(loss, 5),
            "accuracy": round(acc, 4),
            "weights": [np.round(W, 4).tolist() for W in weights],
            "biases": [np.round(b.ravel(), 4).tolist() for b in biases],
            "grid": _predict_grid(grid_feat, weights, biases, activation, resolution),
        }

    _, init_loss, init_acc = evaluate()
    loss_curve.append(round(init_loss, 5))
    acc_curve.append(round(init_acc, 4))
    snapshots.append(make_snapshot(0, init_loss, init_acc))

    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8

    for epoch in range(1, epochs + 1):
        with np.errstate(over="ignore", invalid="ignore"):
            acts, pre_acts = _forward(X_feat, weights, biases, activation)
            dz = (acts[-1] - y) / n_samples
            grad_w = [np.empty_like(W) for W in weights]
            grad_b = [np.empty_like(b) for b in biases]

            for i in range(len(weights) - 1, -1, -1):
                grad_w[i] = acts[i].T @ dz + (l2 / n_samples) * weights[i]
                grad_b[i] = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    da = dz @ weights[i].T
                    dz = da * _activate_grad(pre_acts[i - 1], acts[i], activation)

            for i in range(len(weights)):
                if optimizer == "adam":
                    m_w[i] = beta1 * m_w[i] + (1.0 - beta1) * grad_w[i]
                    v_w[i] = beta2 * v_w[i] + (1.0 - beta2) * (grad_w[i] ** 2)
                    m_b[i] = beta1 * m_b[i] + (1.0 - beta1) * grad_b[i]
                    v_b[i] = beta2 * v_b[i] + (1.0 - beta2) * (grad_b[i] ** 2)
                    mw_hat = m_w[i] / (1.0 - beta1 ** epoch)
                    vw_hat = v_w[i] / (1.0 - beta2 ** epoch)
                    mb_hat = m_b[i] / (1.0 - beta1 ** epoch)
                    vb_hat = v_b[i] / (1.0 - beta2 ** epoch)
                    weights[i] -= lr * mw_hat / (np.sqrt(vw_hat) + adam_eps)
                    biases[i] -= lr * mb_hat / (np.sqrt(vb_hat) + adam_eps)
                elif optimizer == "momentum":
                    m_w[i] = 0.9 * m_w[i] + lr * grad_w[i]
                    m_b[i] = 0.9 * m_b[i] + lr * grad_b[i]
                    weights[i] -= m_w[i]
                    biases[i] -= m_b[i]
                else:
                    weights[i] -= lr * grad_w[i]
                    biases[i] -= lr * grad_b[i]

            _, loss, acc = evaluate()

        if not np.isfinite(loss) or loss > 1e6:
            diverged = True
            break

        loss_curve.append(round(loss, 5))
        acc_curve.append(round(acc, 4))
        if epoch in snapshot_set:
            snapshots.append(make_snapshot(epoch, loss, acc))

    if snapshots[-1]["epoch"] != len(loss_curve) - 1 and not diverged:
        snapshots.append(make_snapshot(len(loss_curve) - 1, loss_curve[-1], acc_curve[-1]))

    param_count = sum(W.size + b.size for W, b in zip(weights, biases))
    return {
        "layer_sizes": layer_sizes,
        "features": features,
        "activation": activation,
        "optimizer": optimizer,
        "resolution": resolution,
        "bounds": [-1.25, 1.25],
        "param_count": int(param_count),
        "diverged": diverged,
        "loss_curve": loss_curve,
        "acc_curve": acc_curve,
        "snapshots": snapshots,
    }
