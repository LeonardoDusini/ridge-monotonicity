"""Floating-point evaluation of the sample size checks in Appendix B.4."""

import math
import numpy as np


def threshold(model, method, cap=10**9):
    """Find the first passing integer for a fixed penalty matrix (Table 2)."""
    if method == "dropout":
        raise ValueError("The checks require a fixed penalty matrix")
    d, sigma2 = len(model.beta), model.sigma2
    theta = np.linalg.solve(model.sigma, model.penalty(method) @ model.beta)
    a = float(model.beta @ model.penalty(method) @ theta)
    b = float(np.trace(np.linalg.solve(model.sigma, model.penalty(method))))
    q = float(np.linalg.eigvalsh(model.geometry(method))[-1])
    lam = sigma2 * b / a

    def passes(n):
        t = n - d - 1
        c = (n - 1) / ((t + 1) * t * (t - 2))
        mu = d * (n - 1) * (n + d - 1) / ((t - 4) * (t - 2) * t * (t + 1) * (t + 2))
        kappa = (1 + math.sqrt(d / n))**2 + 1 / n
        cutoff = a / (q * (kappa + 1))**2
        if cutoff <= max(2 * sigma2 * b * n * c / q, sigma2 * d / t):
            return False

        # Smaller root of a*x = 2*sigma2*b*c*(n*kappa+q*x)^2.
        h = 2 * sigma2 * b * c * (n * kappa)**2
        u = q / (n * kappa)
        disc = a * (a - 4 * h * u)
        if disc <= 0:
            return False
        ell = 2 * h / (a - 2 * h * u + math.sqrt(disc))
        if not 2 * lam < ell < n / q:
            return False

        # Check the cubic at both endpoints and all interior critical points.
        r = mu / c
        points = [2 * lam, ell]
        disc = 1 - 12 * q * r * lam
        if disc >= 0:
            root = math.sqrt(disc)
            for x in (2 * lam / (1 + root), (1 + root) / (6 * q * r)):
                if 2 * lam < x < ell:
                    points.append(x)
        e = 3 * sigma2 * q**2 * lam**2 + 2 * q * a * lam**3
        if any(a * (x - lam)**2 <= r * (2 * q * a * x**3 + e) for x in points):
            return False

        decrement = (2*t*t + 3*d*t - 2*d) / ((t+1)*t*(t-2)*(t+2)*(t-1))
        gap = sigma2 * d / (t * (t + 1))
        remainder = (18 * q * a * lam**3 + 3 * sigma2 * q**2 * lam**2) * mu
        return sigma2**2 * b**2 / a * decrement <= gap / 2 and remainder <= gap / 4

    lo, hi = d + 6, cap
    if not passes(hi):
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if passes(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo
