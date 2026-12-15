"""Gaussian designs, penalty selection and paired risk estimates (Section 5)."""

import math
from dataclasses import dataclass

import numpy as np

TUNE, EVALUATE, BATCH = 5000, 50000, 500
METHODS = ("ordinary_ridge", "covariance_aware", "population_diagonal", "dropout")


@dataclass(frozen=True)
class Model:
    name: str
    sigma: np.ndarray
    beta: np.ndarray
    sigma2: float
    first: int
    last: int
    isolated: tuple[int, ...]

    @property
    def sizes(self):
        return (*range(self.first, self.last + 1), *self.isolated)

    @property
    def scale(self):
        return self.sigma2 * len(self.beta)

    def penalty(self, method):
        if method == "ordinary_ridge":
            return np.eye(len(self.beta))
        if method == "covariance_aware":
            return self.sigma
        # Population limit for dropout, not its sample penalty.
        return np.diag(np.diag(self.sigma))

    def geometry(self, method):
        root = symmetric_power(self.sigma, -0.5)
        return root @ self.penalty(method) @ root

    def limit(self, method):
        q = self.geometry(method)
        v = q @ (symmetric_power(self.sigma, 0.5) @ self.beta)
        return self.sigma2 * float(np.trace(q)) / float(v @ v)


def models():
    """Table 1 order also determines each model's random streams."""
    def normalized(sigma, direction, energy=1.0):
        return direction * math.sqrt(energy / float(direction @ sigma @ direction))

    eye = np.eye(8)
    signs = (-1.0) ** np.arange(8)
    moderate = np.array([[2, .3, .2], [.3, 1, .1], [.2, .1, .5]])
    beta = np.array([1., -.5, .8])
    q, r = np.linalg.qr(np.random.default_rng(20260731).normal(size=(5, 5)))
    q *= np.sign(np.diag(r))
    ill = q @ np.diag([.02, .1, 1., 10., 50.]) @ q.T
    _, vectors = np.linalg.eigh(ill)
    toeplitz = .9 ** np.abs(np.subtract.outer(np.arange(8), np.arange(8)))
    return (
        Model("isotropic", eye, normalized(eye, signs), 1., 3, 100, (125, 160, 220, 320, 500, 800)),
        Model("moderate", moderate, beta, 1.2, 2, 80, (100, 140, 200, 300, 500, 800)),
        Model("ill-low", ill, normalized(ill, vectors[:, 0]), 1., 11, 140, (180, 250, 400, 650, 1000)),
        Model("ill-high", ill, normalized(ill, vectors[:, 4]), 1., 2, 140, (180, 250, 400, 650, 1000)),
        Model("toeplitz", toeplitz, normalized(toeplitz, signs), 1., 3, 160, (220, 320, 500, 800, 1200)),
        Model("weak", moderate, normalized(moderate, beta, .05), 1.2, 2, 160, (220, 320, 500, 800, 1200)),
    )


def designs(index, model, n=None):
    """A separate tuning stream for each n; one full-length evaluation path per draw."""
    if n is None:
        seed, count, length = 202607270 + 1000003 * index, EVALUATE, max(model.sizes)
    else:
        seed, count, length = 202607260 + 1000003 * index + 1009 * n, TUNE, n
    rng = np.random.default_rng(seed)
    for i in range(0, count, BATCH):
        yield rng.normal(size=(min(count - i, BATCH), length, len(model.beta)))


def symmetric_power(matrix: np.ndarray, power: float) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    if np.min(values) <= 0:
        raise ValueError("matrix must be positive definite")
    return (vectors * values**power) @ vectors.T


def positive_semidefinite_factor(grams: np.ndarray) -> np.ndarray:
    """Return L with L L^T equal to the PSD Gram matrix, up to roundoff."""
    values, vectors = np.linalg.eigh(grams)
    scale = np.maximum(np.max(np.abs(values), axis=1), 1.0)
    tolerance = 1e-12 * scale[:, None]
    if np.any(values < -tolerance):
        raise ValueError("a simulated Gram matrix is not positive semidefinite")
    return vectors * np.sqrt(np.maximum(values, 0.0))[:, None, :]


def conditional_risks(
    grams: np.ndarray,
    q: np.ndarray,
    theta: np.ndarray,
    sigma2: float,
    penalty: float,
    gram_factor: np.ndarray,
) -> np.ndarray:
    if math.isinf(penalty):
        return np.full(grams.shape[0], float(theta @ theta))
    if penalty <= 0:
        raise ValueError("the numerical optimizer uses strictly positive penalties")
    q_array = np.broadcast_to(q, grams.shape) if q.ndim == 2 else q
    matrices = grams + penalty * q_array
    inverse = np.linalg.inv(matrices)
    inverse = 0.5 * (inverse + np.swapaxes(inverse, 1, 2))
    q_theta = np.einsum("rij,j->ri", q_array, theta)
    bias_vector = np.einsum("rij,rj->ri", inverse, q_theta)
    bias = penalty**2 * np.einsum("ri,ri->r", bias_vector, bias_vector)
    # If W=L L^T, then tr(A W A^T)=||A L||_F^2.  This keeps the variance nonnegative.
    noise_map = np.einsum("rij,rjk->rik", inverse, gram_factor)
    variance = sigma2 * np.einsum("rij,rij->r", noise_map, noise_map)
    return bias + variance


def log_grid(center, count, widen=0.):
    lower = math.log(max(center * 1e-8, 1e-14))
    upper = math.log(max(center * 1e8, 1e6))
    return np.linspace(lower - widen, upper + widen, count)


def refine(objective, lower, upper, iterations):
    """Golden-section refinement on the log scale."""
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = upper - ratio * (upper - lower)
    x2 = lower + ratio * (upper - lower)
    f1 = objective(math.exp(x1))
    f2 = objective(math.exp(x2))
    for _ in range(iterations):
        if f1 <= f2:
            upper, x2, f2 = x2, x1, f1
            x1 = upper - ratio * (upper - lower)
            f1 = objective(math.exp(x1))
        else:
            lower, x1, f1 = x1, x2, f2
            x2 = lower + ratio * (upper - lower)
            f2 = objective(math.exp(x2))
    return math.exp((lower + upper) / 2)


def select(objective, center, infinity_value):
    grid = log_grid(center, 17)
    values = [objective(math.exp(x)) for x in grid]
    best = int(np.argmin(values))
    if infinity_value <= values[best]:
        return math.inf
    if best in (0, len(grid) - 1):
        return math.exp(grid[best])
    lam = refine(objective, float(grid[best - 1]), float(grid[best + 1]), 32)
    return math.inf if infinity_value <= objective(lam) else lam


def tune(index, model, n):
    """Minimize the mean conditional risk, not the risk of each draw separately."""
    root = symmetric_power(model.sigma, .5)
    inv = symmetric_power(model.sigma, -.5)
    theta = root @ model.beta
    grams, diagonals = [], []
    for z in designs(index, model, n):
        grams.append(np.einsum("rni,rnj->rij", z, z))
        x = z @ root
        diagonals.append(np.mean(x * x, axis=1))
    grams = np.concatenate(grams)
    dropout = np.einsum("ij,rj,kj->rik", inv, np.concatenate(diagonals), inv)
    factor = positive_semidefinite_factor(grams)
    penalties = {}
    for method in METHODS:
        q = dropout if method == "dropout" else model.geometry(method)

        def objective(value):
            return float(conditional_risks(grams, q, theta, model.sigma2, value, factor).mean())

        penalties[method] = select(objective, model.limit(method), float(theta @ theta))
    return penalties


def simulate(index, model):
    penalties = {n: tune(index, model, n) for n in model.sizes}
    root = symmetric_power(model.sigma, .5)
    inv = symmetric_power(model.sigma, -.5)
    theta = root @ model.beta
    fixed = {m: model.geometry(m) for m in METHODS if m != "dropout"}
    # Track the first two moments of risk and the paired difference.
    sums = {(m, n): np.zeros(4) for m in METHODS for n in model.sizes}
    d = len(theta)
    for z in designs(index, model):
        gram = np.zeros((len(z), d, d))
        diagonal = np.zeros((len(z), d))
        previous = {}
        for n, row in enumerate(z.transpose(1, 0, 2), start=1):
            gram += np.einsum("ri,rj->rij", row, row)
            x = row @ root
            diagonal += x * x
            if n not in penalties:
                continue
            dropout = np.einsum("ij,rj,kj->rik", inv, diagonal / n, inv)
            factor = positive_semidefinite_factor(gram)
            for method in METHODS:
                q = dropout if method == "dropout" else fixed[method]
                risk = conditional_risks(gram, q, theta, model.sigma2, penalties[n][method], factor)
                sums[method, n][:2] += (risk.sum(), risk @ risk)
                if n - 1 in penalties:
                    diff = previous[method] - risk
                    sums[method, n - 1][2:] += (diff.sum(), diff @ diff)
                previous[method] = risk

    def summarize(total, squares):
        mean = total / EVALUATE
        return mean, math.sqrt(max(squares / EVALUATE - mean * mean, 0.) / EVALUATE)

    for (method, n), stats in sums.items():
        risk, se = summarize(*stats[:2])
        gap, gap_se = summarize(*stats[2:]) if n + 1 in penalties else ("", "")
        yield (model.name, method, n, penalties[n][method], risk, se, gap, gap_se)
