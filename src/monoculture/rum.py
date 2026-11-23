# Gaussian random utility model. Accuracy θ >= 0, same direction as Mallows:
# larger θ is closer to the true order. θ = 0 is a uniform permutation.
# θ = inf is the true order of the latent skills.
#
# Candidate i has latent skill v_i. A ranking with accuracy θ observes
# y_i = θ * v_i / s + ε_i, ε_i ~ N(0, 1), and ranks by y (higher is better).
# s is the scale of one skill draw (distribution_scale). Equivalently, the
# noise on the raw skill is Gaussian with standard deviation s/θ, infinite at
# θ = 0. The same standard normals are reused at a new θ, as Mallows reuses
# its uniforms.
# noise has shape (T, n). latent is (n,) or (T, n), higher skill better.
# pos[t, i] is the rank of candidate i (0 = first).

import numpy as np


def sample_rum(theta, noise, latent, scale):
    theta = float(theta)
    if theta < 0:
        raise ValueError(f"theta must be nonnegative, got {theta}")
    noise = np.asarray(noise, dtype=float)
    trials, n = noise.shape
    latent = np.asarray(latent, dtype=float)
    if latent.ndim == 1:
        latent = np.broadcast_to(latent, (trials, n))
    elif latent.shape != noise.shape:
        raise ValueError(f"latent shape {latent.shape} does not match noise {noise.shape}")
    if np.isinf(theta):
        scores = np.array(latent, dtype=float, copy=True)
    else:
        scale = float(scale)
        if not scale > 0:
            raise ValueError(f"skill scale must be positive, got {scale}")
        scores = theta * latent / scale + noise
    order = np.argsort(-scores, axis=1, kind="mergesort")
    pos = np.empty(order.shape, dtype=np.int64)
    pos[np.arange(trials)[:, None], order] = np.arange(n)
    return pos
