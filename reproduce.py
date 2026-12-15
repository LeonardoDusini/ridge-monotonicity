"""Reproduce Figures 1–5, Tables 1–2, the Section 5 comparisons and the Appendix D.4 replay summary."""

import argparse
import csv
import subprocess
from pathlib import Path
from statistics import NormalDist

import numpy as np

from replay import replay
from study import METHODS, models, simulate
from thresholds import threshold

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "output"
CHECKS = (("isotropic", 5), ("moderate", 5), ("ill-low", 11))


def write(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return {(r["model"], r["method"], int(r["n"])):
                {k: float(v) for k, v in r.items() if k not in ("model", "method", "n") and v}
                for r in csv.DictReader(f)}


def estimates_from_scratch(study):
    for index, model in enumerate(study):
        print(f"Simulating {model.name}", flush=True)
        yield from simulate(index, model)


def tables(study, estimates, checks):
    design, bounds = [], []
    for model in study:
        start = max(5, model.first)
        design.append([model.name, len(model.beta), model.sigma2,
                       f"{model.beta @ model.sigma @ model.beta:.3g}",
                       f"{model.first}-{model.last}", ", ".join(map(str, model.isolated)),
                       f"{start}-{model.last - 1}"])
        bounds.append([model.name] + [threshold(model, m) or "--"
                                      for m in ("ordinary_ridge", "population_diagonal", "covariance_aware")])
    write(OUT / "table1.csv", "model d sigma2 energy dense isolated pair_starts", design)
    write(OUT / "table2.csv", "model ordinary population_diagonal covariance_aware", bounds)

    rows, risks, gaps, changes = [], [], [], []
    for method in METHODS:
        row = [method]
        for model, n in CHECKS:
            saved = estimates[model, method, n]
            check = checks[model, method, n]
            row.extend([f"{check['gap']:.6f}", f"{check['change'] * 1e10:+.2f}"])
            risks.extend([abs(check["risk_n"] - saved["risk"]),
                          abs(check["risk_next"] - estimates[model, method, n + 1]["risk"])])
            gaps.append(abs(check["gap"] - saved["gap"]))
            changes.append(abs(check["change"]))
        rows.append(row)
    write(OUT / "replay_summary.csv", "method isotropic_gap isotropic_change "
          "moderate_gap moderate_change ill_low_gap ill_low_change", rows)
    print(f"Max absolute SVD discrepancies: risk {max(risks):.4g}, gain {max(gaps):.4g}")
    print(f"Max absolute change in gain after retuning: {max(changes):.4g}")


def comparisons(study, estimates):
    rows = []
    for model in study:
        # Use the full within-model family for the critical value, then restrict
        # the four-method comparison to n >= 5. Below five, the paired dropout
        # difference has no finite second moment (Proposition D.1).
        family = len(METHODS) * (model.last - model.first)
        critical = NormalDist().inv_cdf(1 - .05 / family)
        for method in METHODS:
            for n in range(model.first, model.last):
                r = estimates[model.name, method, n]
                r["lower"] = r["gap"] - critical * r["gap_se"]
                if n >= 5:
                    rows.append([model.name, method, n, r["gap"], r["gap_se"], family, r["lower"]])
    write(OUT / "comparisons.csv", "model method n gap gap_se family_size lower", rows)
    print(f"Positive lower bounds: {sum(row[-1] > 0 for row in rows)} of {len(rows)}")


def plot_data(study, estimates):
    folder = OUT / "data"
    folder.mkdir(exist_ok=True)
    by_name = {m.name: m for m in study}
    selections = [("generalized-" + method, "moderate", method) for method in METHODS[:3]]
    for name in ("isotropic", "moderate", "toeplitz"):
        selections.append(("ordinary-" + name, name, "ordinary_ridge"))
        selections.append(("dropout-" + name, name, "dropout"))
    for label, name, method in selections:
        m = by_name[name]
        g = m.penalty(method)
        a = float(m.beta @ g @ np.linalg.solve(m.sigma, g @ m.beta))
        limit = m.sigma2 * float(np.trace(np.linalg.solve(m.sigma, g))) / a
        curve, gaps = [], []
        for n in m.sizes:
            r = estimates[name, method, n]
            lam = r["penalty"]
            drop = n * (lam / (n + lam)) / limit if method == "dropout" else 0.
            curve.append([n, r["risk"] / m.scale, r["risk_se"] / m.scale, lam / limit, drop])
            if "gap" in r:
                gaps.append([n, r["gap"] / m.scale, r["gap_se"] / m.scale, r["lower"] / m.scale])
        write(folder / f"story-{label}-curve.csv", "n risk risk_se penalty drop", curve)
        write(folder / f"story-{label}-gap.csv", "n gap gap_se lower", gaps)

    for name in ("ill-high", "weak"):
        m = by_name[name]
        limits = [m.limit(method) for method in METHODS]
        tuning, gains = [], []
        for n in m.sizes:
            cells = [estimates[name, method, n] for method in METHODS]
            tuning.append([n] + [f"{r['penalty'] / lim:.12g}" for r, lim in zip(cells, limits)])
            if n < m.last:
                gains.append([n] + [f"{n*n*r['gap'] / m.scale:.12g}" for r in cells])
        header = "n ordinary covariance population_diagonal dropout"
        write(folder / f"tuning-{name}.csv", header, tuning)
        write(folder / f"gap-{name}.csv", header, gains)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--simulate", action="store_true", help="rerun the entire study including the checks")
    options.add_argument("--replay", action="store_true", help="rerun only the three sensitivity checks")
    args = parser.parse_args()
    study = models()
    OUT.mkdir(exist_ok=True)
    source = DATA / "estimates.csv"
    if args.simulate:
        source = OUT / "estimates.csv"
        write(source, "model method n penalty risk risk_se gap gap_se", estimates_from_scratch(study))
    estimates = read(source)
    checks = DATA / "replays.csv"
    if args.simulate or args.replay:
        checks = OUT / "replays.csv"
        cases = dict(CHECKS)
        write(checks, "model method n risk_n risk_next gap change",
              (row for i, m in enumerate(study) if m.name in cases
               for row in replay(i, m, cases[m.name], estimates)))
    tables(study, estimates, read(checks))
    comparisons(study, estimates)
    plot_data(study, estimates)
    subprocess.run(["pdflatex", "-halt-on-error", "-interaction=batchmode",
                    str(ROOT / "figures.tex")], cwd=OUT, check=True)


if __name__ == "__main__":
    main()
