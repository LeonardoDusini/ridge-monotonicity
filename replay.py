"""Recompute risks by design SVD, then retune on the same draws (Appendix D)."""

import math
import numpy as np

from study import METHODS, designs, log_grid, refine, symmetric_power


def risk_function(model, method, z):
    """Cache the right singular basis of each whitened design times Q^(-1/2)."""
    root = symmetric_power(model.sigma, .5)
    theta = root @ model.beta
    if method == "dropout":
        inv = symmetric_power(model.sigma, -.5)
        diagonal = np.mean((z @ root) ** 2, axis=1)
        q = inv @ (np.eye(len(theta)) * diagonal[:, None, :]) @ inv
    else:
        q = model.geometry(method)

    ev, vec = np.linalg.eigh(q)
    if ev.min() <= 0:
        raise ArithmeticError("Nonpositive penalty matrix")
    qt = vec.swapaxes(-2, -1)
    half = (vec * np.sqrt(ev)[..., None, :]) @ qt
    inverse = (vec / np.sqrt(ev)[..., None, :]) @ qt
    _, n, d = z.shape
    _, s, vt = np.linalg.svd(z @ inverse, full_matrices=n < d)
    if np.any(s[:, -1] <= np.finfo(float).eps * max(n, d) * s[:, 0]):
        raise ArithmeticError("Unexpected loss of numerical rank")

    basis = inverse @ vt.swapaxes(1, 2)
    columns = basis * ((vt @ half) @ theta)[:, None, :]
    weights = np.sum(basis * basis, axis=1)

    def risk(penalty):
        if math.isinf(penalty):
            return np.full(len(z), theta @ theta)
        # Null directions retain the full bias even at the zero-penalty limit.
        h = np.ones((len(z), d))
        h[:, :s.shape[1]] = 0. if penalty == 0 else 1 / (1 + s * s / penalty)
        noise = np.zeros_like(h)
        noise[:, :s.shape[1]] = s / (s * s + penalty)
        bias = (columns @ h[..., None])[..., 0]
        squared = (bias[:, None, :] @ bias[..., None])[:, 0, 0]
        return squared + model.sigma2 * np.sum(weights * noise * noise, axis=1)

    return risk


def search(objective, center):
    """Compare both endpoints and refine every local minimum detected on three grids."""
    cache = {}

    def evaluate(lam):
        if lam not in cache:
            cache[lam] = float(objective(lam))
        return cache[lam]

    evaluate(0.)
    evaluate(math.inf)
    counts = []
    for count, widening in ((65, 0.), (129, 0.), (129, math.log(100))):
        grid = log_grid(center, count, widening)
        values = [evaluate(math.exp(x)) for x in grid]
        basins = [j for j in range(1, count - 1)
                  if values[j] <= min(values[j - 1], values[j + 1])
                  and values[j] < max(values[j - 1], values[j + 1])]
        for j in basins:
            evaluate(refine(evaluate, float(grid[j - 1]), float(grid[j + 1]), 48))
        counts.append(len(basins))
    return min(cache, key=lambda x: (cache[x], x)), counts


def replay(index, model, n, estimates):
    selected = {}
    for k in (n, n + 1):
        z = np.concatenate(list(designs(index, model, k)))
        for method in METHODS:
            risk = risk_function(model, method, z)
            q = model.geometry(method)
            theta = symmetric_power(model.sigma, .5) @ model.beta
            center = model.sigma2 * np.trace(q) / np.linalg.norm(q @ theta)**2
            new, counts = search(lambda lam: risk(lam).mean(), float(center))
            old = estimates[model.name, method, k]["penalty"]
            selected[method, k] = (old, new)
            print(f"{model.name} {method} n={k}: {counts} minima, {old:.12g} -> {new:.12g}", flush=True)

    # Generate full paths before extracting prefixes to preserve the random streams.
    batches = {method: [] for method in METHODS}
    for z in designs(index, model):
        for method in METHODS:
            pairs = []
            for k in (n, n + 1):
                risk = risk_function(model, method, z[:, :k])
                pairs.append([risk(lam) for lam in selected[method, k]])
            batches[method].append(np.array(pairs))
    for method in METHODS:
        left, right = np.concatenate(batches[method], axis=2)
        original, retuned = left - right
        yield (model.name, method, n, left[0].mean(), right[0].mean(),
               original.mean(), (retuned - original).mean())
