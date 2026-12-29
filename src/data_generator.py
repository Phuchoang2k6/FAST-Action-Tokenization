import numpy as np

def make_smooth_action_chunks(n=200, horizon=50, action_dim=7, seed=42):
    """Synthetic smooth trajectories for pipeline validation, not robot data."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, horizon)
    chunks = []
    for _ in range(n):
        chunk = []
        for d in range(action_dim):
            amp = rng.uniform(0.2, 1.0)
            freq = rng.uniform(0.5, 2.0)
            phase = rng.uniform(-np.pi, np.pi)
            trend = rng.uniform(-0.2, 0.2) * t
            signal = amp * np.sin(2 * np.pi * freq * t + phase) + trend
            signal += rng.normal(0, 0.015, size=horizon)
            chunk.append(signal)
        chunks.append(np.stack(chunk, axis=1))
    return np.stack(chunks)
