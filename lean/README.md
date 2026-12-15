# RidgeMonotonicity: a Lean 4 formalization of the appendix

This is a Lean 4 / Mathlib formalization of the supplementary material of
*Eventual Samplewise Monotonicity of Optimal Ridge Regression*.

```
lake exe cache get   # prebuilt Mathlib
lake build
```

Toolchain: `leanprover/lean4:v4.36.0`, Mathlib tag `v4.36.0`.
The development has no `sorry` and no `axiom`.

## Scope

The appendix combines two kinds of argument:

1. **Random-matrix inputs**: Wishart and inverse-Wishart moments, Gaussian
   concentration, Mourtada's small-ball inverse-moment bound, CLTs.
   Mathlib does not have Wishart matrices, so formalizing these would be a separate
   project.
2. **The deterministic argument built on them**: algebra, scalar inequalities,
   localization and optimization logic, persistence of the certificate, and
   asymptotic bookkeeping.

All of (2) is formalized. Each input from (1) appears as an explicit, named
hypothesis in the theorem that uses it, never as an axiom. Every theorem therefore
states exactly which probabilistic fact it depends on.

The variable named `λ` in the paper is written `ℓ` in Lean, because `λ` is a
reserved keyword.

## Coverage

| Paper | Lean | Status |
|---|---|---|
| (A.11) `Δf(0) = -δ_{n,d}`, `δ > 0` | `AppendixA.A11`, `delta_pos` | proved |
| Lemma A.2 scalar facts, remainder constant `C_m(λ)` | `s_div_sq_le`, `one_sub_inv_sq_bounds`, `A2_remainder_const` | proved |
| (A.15) | `A15`, `A15_rhs_eq` | proved |
| Corollary A.3, (A.14) and (A.19) | `A14`, `A14_neg`, `A19` | proved from Lemma A.2 and (A.18) as hypotheses |
| Finite certificate (A.20)–(A.21), `λ_suff = 25π/2048 > 1/32` (via Γ) | `finite_counterexample`, `lambdaSuff_val`, `lambdaSuff_gt`, `A21_value` | proved |
| Remark A.4 suboptimality | `remark_A4` | proved |
| Lemma B.1 / B.2 (solving the Stein systems; `μ_n`, `c_n`) | `AppendixB.degree_two`, `degree_three`, `third_moment_eq_μ`, `second_moment_eq_c` | proved from the systems (B.4) as hypotheses |
| (B.9) | `B9`, `B9_coarse` | proved |
| Quadratic proxy (B.2), `m*_n` | `mproxy_eq`, `mstar_le_mproxy` | proved |
| Lemma B.7 (rational monotonicity: `n c_n`, `μ_n/c_n`) | `ncn_step`, `μc_step` | proved |
| Lemma B.8 | `rD_step`, `rμ_step`, `rD_antitone`, `rμ_antitone`, `μ_succ_le` | proved |
| **Theorem B.6** (one-shot certificate, all `n ≥ N`) | `AppendixB.certificate` | proved from Prop. B.3 and localization as hypotheses |
| Theorem C.1 / 3.1 (tuning limit, 2nd-order risk, `σ²d/n²` law) | `Asymptotic.theorem_C1`, `oracle_laws`, `eventual_monotonicity` | proved from Lemma B.4 and Lemma B.5 as hypotheses |
| Corollary B.10: admissibility (B.28)–(B.30), `C⋆` | `Uniform.Admissible`, `Cstar` | defined |
| `C⋆ = 336` for the unit family | `Uniform.Cstar_unit` | proved, and **exact** (335 fails) |
| (4.7) dropout representation | `AppendixC.dropout_single` | proved (any probability space, first two mask moments) |
| (4.12) drop-probability law | `drop_probability_law`, `retention_reparam` | proved |
| Lemma E.12 identity | `AppendixE.neumann_three(_matrix)` | proved |
| Lemma E.13 scalar inequality | `E13_scalar` | proved |
| **Proposition E.15** (1-D all-sample monotonicity) | `E15_oracle`, `E42`, `E15_strict` | proved in full |
| Proposition E.16 (Cauchy–Schwarz, efficiency) | `frobenius_cs`, `J_le`, `efficiency_mem` | proved |
| Theorem E.9 final step | `Asymptotic.oracle_laws` with `b₀ = σ²κ_z` | proved from Lemmas E.13 and E.14 as hypotheses |
| (E.10) → (E.11) | `Asymptotic.adjacent_of_expansion` | proved |

### Not formalized

These rely on probability theory that Mathlib does not yet have:

- Wishart Stein identities (B.4)–(B.5); inverse-χ² moments (A.10), (A.17).
- Gaussian spectral bound (B.13) and Jensen step (B.14).
- Lemma C.3 (Rosenthal), Lemma E.11 (Mourtada 2022), Proposition D.1.
- All of the GCV analysis E.1 (Theorem E.2), apart from its final adjacent-difference
  step.
- Appendix D numerics, which are not mathematical statements.

## Checks against the paper

- The paper's polynomials P₁ and P₂ (Lemmas B.7, B.8) are positive multiples of the
  true decrement numerators: P₁ = (k+6)·(d+k+6)(3dk+13d+k²+12k+35) and
  P₂ = (k+4)·2(3dk²+33dk+92d+k³+18k²+113k+244). The Lean proofs use the reduced
  forms. P₃ matches exactly.
- The worked-certificate inputs of B.4.1 (`A_G = 9612/4535`, `B_G = 3360/907`, …)
  were recomputed exactly and agree with the paper.
- `C = 336` is the least admissible multiplier for the unit family, not just an
  admissible one: condition (B.30c) reads `84/C ≤ 1/4`.

## Blueprint and dependency graph

`blueprint/src/content.tex` lists every paper result with its Lean name(s)
(`\lean{...}`) and dependencies (`\uses{...}`). Unformalized probabilistic inputs
are marked `\notready`. A dependency inside a statement means the Lean theorem
takes that result as a hypothesis (dashed edge); a dependency inside a proof
means the Lean proof calls it (solid edge).

The rendered blueprint is not committed; `blueprint/dep_graph.{pdf,png,svg}` shows
the dependency graph. To build the blueprint website, run these from this
directory (`lean/`):

```
pip install leanblueprint                              # needs Graphviz (brew install graphviz)
lake build
(cd blueprint/src && plastex -c plastex.cfg web.tex)   # writes blueprint/web/
lake exe checkdecls blueprint/lean_decls               # every \lean{...} name must exist
python3 -m http.server -d blueprint/web 8000           # http://localhost:8000/dep_graph_document.html
```

These are the commands that `leanblueprint web`, `checkdecls` and `serve` run
internally. The `leanblueprint` command itself cannot be used here, because it
expects the Lean project at the root of the git repository.

The macro files sit directly in `blueprint/src/` (`macros_common.tex` and so on)
rather than in `macros/`, so that plasTeX finds them even without a TeX installation.
