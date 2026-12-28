# diffqcp productionization — status

Living document tracking the multi-wave effort to take `diffqcp` from research
software to production-quality library. Updated at the end of each wave.

**Open items now live in [`docs/ROADMAP.md`](docs/ROADMAP.md)** (math review,
open questions, the PR plan for landing this branch on `main`, and a task
backlog). This file is the history: what was done and why.

## Overnight run summary (2026-10-07) — start here

Branch `claude/compassionate-gauss-87v0j0` = `productionization` + 11 commits.
Tests: 19 -> 123 (all passing at HEAD); ruff and pyright clean (pyright now covers everything but
`qcp.py`).

**Correctness bugs found and fixed** (all have regression tests that fail on
the old code; items 1-8 are also present on `main`):
1. PSD projection Jacobian wrong whenever >= 2 eigenvalues are positive.
2. Power cone: dual projection sign error (the path diffqcp always uses),
   two alpha/(1 - alpha) mix-ups in the Jacobian, and a wrong polar test.
   Power-cone derivatives were wrong essentially everywhere.
3. Exponential cone Jacobian NaN on a positive-measure region (s = 0 face).
4. CPU VJP gradient for off-diagonal entries of P was half what it should be.
5. `DeviceQCP.vjp` defaulted to dense LU on a singular matrix; cvxpylayers'
   CuClarabel backend relies on that default (likely its exploding gradients).
6. F is structurally singular (F z = 0): the root cause of exploding gradients
   from direct solvers. Fixed by gauge-fixing (Wave 5).
7. Default LSMR tolerance (1e-8) gave 1e-4..1e-3 error; now 1e-12.
8. README recipe (Clarabel data) gives wrong SDP derivatives: PSD rows are in
   Clarabel's order. Added `clarabel_to_scs_permutation` + README note.
9. Test-fixture bugs: SDP fixtures were unbounded; all QP fixtures had a
   diagonal P; two flaky FD tests.

**New:** diffcp oracle tests, QP and power-cone finite-difference oracles,
`diffqcp.solvers` (LSMR / dense direct, `solver=` argument),
`differentiable_solution` / `make_differentiable` (`jax.grad` through a
solve, `jit`/`vmap` ok), per-cone modules + `as_matrix`, `CONVENTIONS.md`,
batching contract + tests.

**Needs your decision:**
- Wave 4 CPU/GPU class merge (API change; proposal under Wave 4).
- Remove the `ndim` dispatch inside cone operators (Wave 6 note).
- Report upstream? diffcp 1.1.6's Clarabel path gives wrong PSD solutions;
  cvxpylayers' CuClarabel interface passes no `solve_method` (fixed on our
  side by the default) and may need the PSD permutation if CuClarabel ever
  passes PSD cones through.
- Release: the PSD, power-cone and `vjp`-default fixes affect cvxpylayers
  users, so a patch release of `diffqcp` may be worth it soon.

**GPU:** verified on a rented A100 on 2026-12-28, including the nvmath/cuDSS
path (now factors the augmented system); results in `docs/ROADMAP.md`, Q10.

## Goal

Make `diffqcp` a high-quality, production-grade JAX library that
1. Continues to back the paper (Healey, Nobel, Boyd 2025).
2. Serves as a clean (CuClarabel-decoupled) backend for `cvxpylayers`.
3. Eventually exports its cones submodule as the standalone `cvxcp` library
   (separate repo under `healeyq3`).

## Wave plan

Each wave is one PR-shaped chunk landing on `main`. Tooling and tests come
before refactors so subsequent waves have a safety net.

All work lives on the long-running `productionization` branch as wave-shaped
commits. One PR off it merges into `main` at the end. (The user is sole
maintainer; this avoids per-wave PR ceremony while preserving wave-shaped
commits for bisection and inspection.)

| #  | Wave                                | Status      |
|----|-------------------------------------|-------------|
| 0  | Branch hygiene                      | done        |
| 1  | Tooling floor (lint/type/CI)        | done        |
| 2  | Test foundation (FD + AD checks)    | done        |
| 2.5| Existing-test cleanup               | done        |
| 2.6| diffcp oracle + correctness fixes   | done        |
| 3  | Cones cleanup                       | done (partial; see below) |
| 4  | Unify CPU/GPU problem data          | bug fixes done; merge needs your call |
| 5  | Solver dispatch as typed strategy   | done (ahead of 3, 4) |
| 6  | Batching over problem data          | contract done; internal cleanup deferred |
| 7  | Sparse F + direct-solve diagnosis   | pending     |
| 8  | `cvxpylayers` interface             | pending     |
| 9  | `cvxcp` extraction                  | pending     |

### Wave details

**Wave 1 — Tooling floor (done).** Landed:
- `lineax>=0.1.0` pinned (release pulled from git pin); Python floor stays at
  `>=3.11` because JAX 0.7.2 requires it.
- `ruff` configured with E/F/W/I/N/B/UP/SIM/RUF; targeted ignores for
  canonical math notation (N802/N803/N806/N815) and jaxtyping shape strings
  (F722, UP037). All 19 PEP 695 `type X = …` aliases rewritten to
  `X: TypeAlias = …` for 3.11 compat. Per-file ignores for files slated
  for refactor in later waves; STATUS tracks paydown.
- `pyright` in `basic` mode, included subset is everything that passes
  cleanly today: `diffqcp/__init__.py`, `_helpers.py`, `linops.py`,
  `qcp_derivs.py`, `cones/__init__.py`, `cones/abstract_projector.py`.
  Files with type debt are explicitly excluded with the wave they get
  added back in.
- `.pre-commit-config.yaml` with ruff (lint+format), pyright, hygiene hooks.
- `.github/workflows/ci.yml`: lint, typecheck, test (ubuntu+macos × 3.11/12/13;
  3.13 informational via `continue-on-error`). Coverage emitted as artifact.
- Old `test.yml` removed.
- `pytest` configured with `--strict-markers`; coverage configured.

**Deferred from Wave 1 (tracked here):**
- `ruff format` not enforced in CI yet — would churn 23 files. Lands in
  Wave 2 alongside test reorg.
- Identifier rename away from canonical math notation (P, A, q, b, x, y, s,
  dP, dA, …) so `N802/N803/N806/N815` can be re-enabled. Big touch; defer
  to a dedicated rename PR (likely after Wave 4).

**Wave 2 — Test foundation (done).** Landed:
- `tests/problems.py` consolidates the prior `experiments/cvx_problem_generator.py`
  and the `QCPProbData` dataclass that lived in `tests/helpers.py`.
  Generators take an `Rng | int | None` and are deterministic.
- `tests/helpers.py` slimmed to converters + `tree_allclose` + `get_zeros_like_*`.
- `experiments/cvx_problem_generator.py` deleted; experiments import from
  `tests.problems` instead.
- `tests/test_qcp_adjoint.py`: JVP/VJP duality identity
  `<v, J(u)> = <J*(v), u>` for least-squares CQPs (12×6 and 20×10).
  Tolerance is `1e-3` relative because `qcp.py` hard-codes LSMR at `1e-8`;
  Wave 5's typed solver dispatch will let us tighten this.
- `tests/test_cones_autodiff.py`: 8 tests cross-checking analytical
  `dproj.mv(dx)` against `jax.jvp` for zero/nonneg/SOC/PSD/product cones.
  Sampling avoids cone boundaries (kinks). EXP and POW deferred to Wave 3
  due to NaN-producing branches under autodiff.

**Caveats discovered in Wave 2 (paid down later):**
- `eqxi.GetKey()` keys are session-scoped, so test ordering can change which
  RNG sequence each test sees. `test_proj_exp_scs` and `test_product_projector`
  pass in isolation and pass in the full suite once trivially-redundant
  `jax.config.update("jax_platform_name", "cpu")` calls are removed from new
  test modules. Wave 3 will fix the underlying NaN-in-unused-branch issue
  in `cones/exp.py` so this becomes a non-issue.

**Deferred from Wave 2:**
- `test_jvp_fd.py` (FD cross-check of QCP solution map). The well-defined
  Jacobian only exists in active-set-stable regions; FD step too large
  crosses kinks, too small loses precision. Cleanest implementation is in
  Wave 7's solver-quality harness, where we already need this kind of test.

**Wave 2.5 — Existing-test cleanup (done).** Bug fixes + simplification on
the pre-existing test files Wave 2 didn't touch:
- `test_problem_data.py:_make_upper_tri_bcoo` was sampling `rng.standard_normal(n)`
  (1-D) instead of `(n, n)`; the test was passing only because comparisons
  coincided trivially on a vector. Fixed to actually exercise an n×n matrix.
- `test_qcp_cpu_analytical.py` and `test_qcp_gpu_analytical.py` had
  `np.random.seed(0)` *inside* the `for _ in range(10):` loop, making every
  iteration test the same problem. Now use `np.random.default_rng(0)` outside
  the loop so the 10 iterations actually exercise distinct problems.
- Same files: dropped the `eqx.partition`/`eqx.combine` ceremony (was
  working around a `P_diag_mask` boolean-indexing issue in `QCPStructureCPU.form_obj`
  that Wave 4 fixes via `eqx.field(static=True)`); call `qcp.jvp` directly.
- Same files: replaced inline `cvx.Problem` construction with a small
  `_ls_problem(A, b)` helper. Use of the shared `tests.problems` API is
  explicitly *not* possible here because the test needs the raw `(A, b)`
  matrices to compute the closed-form Jacobian.
- `test_qcp_cpu_analytical.py:6` redundant `jax.config.update("jax_platform_name", "cpu")`
  removed — same root cause as the test-isolation flakiness we hit in Wave 2.
- Tolerance: with bug-1 fixed, distinct problems revealed that main's
  `atol=1e-8` only passed because of bug-1; the LSMR-bottleneck floor with
  `db = 1e-6·N(0,1)` is ~1e-8 absolute, so we use `atol=1e-7` (5× headroom).
  Wave 5 (configurable solver tolerance) lets us tighten this back down.

Test count: 19 → 29 in Wave 2 → 29 in Wave 2.5 (no new tests; same coverage,
honest tolerances, real bugs fixed).

**Wave 2.6 — diffcp oracle + correctness fixes (done).** `diffcp` is now
an independent oracle for cone programs (`P = 0`), and pointing it at the
code immediately found real bugs:
- **PSD Jacobian bug (since PSD support landed, `f911bd1`; also on `main`).**
  `_PSDConeProjector`'s analytical Jacobian put an *identity* on the
  positive-eigenvalue block of `B` where the formula needs a block of *ones*.
  Correct only when exactly one eigenvalue is positive, so every SDP
  derivative with >= 2 positive eigenvalues at `y - s` was wrong (40-800%
  error vs. diffcp and finite differences). Existing tests only sampled
  definite points, where the Jacobian is trivially I or 0. Fixed, with a
  mixed-eigenvalue regression test in `test_cones_autodiff.py`.
- **PSD row order (Clarabel vs. SCS).** `diffqcp` vectorizes PSD blocks in
  SCS order (lower triangle, column-major); Clarabel uses the upper triangle
  column-major. The README tells users to canonicalize with `cvx.CLARABEL`,
  whose data is in Clarabel order, so SDP derivatives from that recipe are
  wrong. Added `diffqcp.clarabel_to_scs_permutation(cone_dims)` and
  `QCPProbData.scs_ordered()`. README/API decision deferred to Wave 4.
- **`DeviceQCP.vjp` defaulted to `solve_method="jax-lu"`** (dense LU of the
  singular F) while `jvp` defaulted to LSMR. cvxpylayers' CuClarabel
  interface calls `vjp` without `solve_method`, so its GPU backward pass used
  the exploding path. Default is now `"jax-lsmr"`.
- **SDP fixtures were unbounded.** `generate_feasible_sdp` used a random
  indefinite `C`, so Clarabel returned an unboundedness certificate rather
  than a solution. Now constructs a strictly dual-feasible `C`.
- **Flaky `test_nonnegative_projector`** (~1 in 8 runs): FD step crossed the
  kink at 0. Samples are now kept >= 1e-3 from zero.
- `tests/test_diffcp_oracle.py`: JVP and VJP vs. diffcp (`dense` mode, SCS at
  eps=1e-10) on LP, SOCPs, two SDPs and an exp-cone problem, plus an
  optimality guard. Exp and portfolio are xfail: an *exact* solve of
  diffqcp's system matches diffcp/FD to ~1e-8, but LSMR at the hard-coded
  1e-8 tolerances stops 1e-4..1e-3 short. Wave 5 removes the xfails.

**Fix — CPU VJP `dP` off-diagonals (done).** `HostQCP.vjp` returned, for
each stored upper-triangular entry of `P`, the gradient with respect to a
single entry of the symmetric matrix; the stored value u_ij (i != j) stands
for both P_ij and P_ji, so its gradient is twice that. Every QP fixture had a
diagonal P (CVXPY canonicalizes `sum_squares` with auxiliary variables), so
the adjoint test never saw it; on a dense-P QP the identity was off by 4e-3
and holds to 5e-12 after the fix. Added `generate_dense_qp` and a
`DeviceQCP` adjoint test (full symmetric P, symmetric perturbations; that
path was already correct).

**QP finite-difference oracle (done).** `tests/test_qp_finite_differences.py`
covers what diffcp cannot (P != 0): JVPs on a dense-P QP and the portfolio
QP vs. central differences of tightly solved Clarabel re-solves, under both
solvers, at 1e-6 relative. This pays down Wave 2's deferred `test_jvp_fd.py`
for QPs.

**`jax.grad` entry point (done).** `diffqcp/autodiff.py`:
- `differentiable_solution(data, solution, structure, solver=None)`: an
  `eqx.filter_custom_vjp` that returns `(x, y, s)` unchanged and applies
  `vjp` on the backward pass. `data = (P_values, A_values, q, b)` in the
  structure's sparsity order, so gradients come back as values too.
- `make_differentiable(solve, structure)`: wraps any JAX-callable solver
  (e.g. Clarabel via `jax.pure_callback`), applying `stop_gradient` to its
  inputs (JAX otherwise tries to differentiate the callback and fails).
- Works under `jit` for both `QCPStructureCPU` and `QCPStructureGPU`. That
  required replacing `QCPStructureCPU.form_obj`'s boolean-mask indexing
  (`P_diag_mask`, a tracer under `jit`) with precomputed integer positions:
  the `eqx.partition` workaround Wave 2.5 noted, fixed ahead of Wave 4.
- `tests/test_autodiff.py`: grad == vjp; end-to-end jit(grad) through a
  real Clarabel solve vs. central differences of the loss; GPU structure on
  CPU agrees with the CPU path.
- Note: Clarabel at ~1e-13 tolerances can end in `InsufficientProgress` at a
  poor point (complementarity 4e-3 on a dense QP); default tolerances are
  more reliable for fixtures.

**Fix — exponential and power cones (done).** Checking every cone Jacobian
against central finite differences (with SOC/PSD as controls, ~1e-10) found:
- **Power cone, four bugs** (power-cone derivatives were wrong essentially
  everywhere; on an end-to-end power-cone problem the JVP was 77-98% off):
  - dual projection sign: `PowerConeProjector` returned -v + Pi_K(-v) instead
    of v + Pi_K(-v). This is the path diffqcp always takes (Pi_{K*}(y - s)
    with CVXPY's positive alphas). Projection error ~3x the input.
  - `_proj_dproj`: `gy` used alpha instead of 1 - alpha, and `J[0, 1]` used
    (1 - alpha)^2 instead of alpha (1 - alpha). Both invisible at alpha = 0.5.
  - `_in_polar_cone` added the (1 - a)^(1 - a) factor instead of multiplying;
    ~10% of points in the polar cone fell through to the root-finding branch,
    whose Jacobian was garbage (errors ~1e10).
- **Exponential cone:** points whose projection is (0, 0, t) (a
  positive-measure region with small r > 0 next to a large negative s) made
  the general Jacobian formula divide 0/0: NaN for ~0.5-3% of random points.
  Now handled as the s = 0 face. Remaining disagreements (~0.1%) are genuine
  kinks or FD noise from the projection's 1e-8 internal tolerance.
- Tests: FD Jacobian checks for exp (both duals, plus the face) and pow
  (5 alpha sets x both duals), a dual power projection test (the previous
  one was commented out), and an end-to-end power-cone JVP vs. SCS finite
  differences (Clarabel's exp/pow solutions are only ~1e-6 accurate, too
  coarse for this). All fail on the old code.

**Wave 3 — Cones cleanup (done, minus the batching redesign).**
- Per-cone modules: `zero.py`, `nonneg.py`, `soc.py`, `psd.py` (alongside
  `exp.py`, `pow.py`), plus `_grouping.py`. `canonical.py` keeps the cone
  keys and `ProductConeProjector` and re-exports everything, so existing
  imports (`diffqcp.cones.canonical as cone_lib`) keep working.
- `as_matrix` implemented for every cone Jacobian and `_BlockLinearOperator`
  via `linops._dense_from_mv` (unbatched operators only); tested for
  agreement with `mv` and symmetry.
- `cones/CONVENTIONS.md` written (ordering, PSD vectorization and Jacobian,
  exp/pow regions and dual conventions, how to test a projector).
- All of `diffqcp/cones/` is now type-checked by pyright (was excluded):
  typed the cone-dict branches in `ProductConeProjector`,
  `jax.config.jax_enable_x64` -> `jax.config.read(...)`, `bool` -> JAX bool
  returns.
- Fixed `_SecondOrderConeProjector.__check_init__` (`self.dims` typo).
- The correctness fixes (PSD, exp, pow) landed separately, above.
- **Deferred to Wave 6:** replacing the `jnp.ndim` dispatch in operator
  `mv` with 1D implementations + `vmap` at the boundary. It changes how
  batched operators are applied (callers would `vmap` over `mv` instead of
  passing 2D inputs), so it belongs with the batching contract.

**Wave 4 — Unify CPU/GPU problem data (bug fixes done; merge is a proposal).**
Done:
- `ObjMatrixCPU/GPU.in_structure` returned `None` (`pass`); now returns the
  stored structure (marked static). Both now have `as_matrix`, as do `_DuQ` /
  `_DuQAdjoint`.
- `ObjMatrixCPU.diag` annotated as the dense array it is (was `BCOO`).
- Removed the `QCPStructureLayers` stub and its export: its `__init__` never
  set `n`/`m`/`N`, so it could not be constructed. (cvxpylayers imports only
  `DeviceQCP` and `QCPStructureGPU`.)
- `problem_data.py` is now type-checked; `qcp.py` stays excluded (25 errors,
  mostly the optional GPU imports and BCOO/BCSR unions the merge would remove).
- The `P_diag_mask` jit issue was already fixed with the autodiff entry point.

**Proposal: the merge (not done; it changes the public API).** One
`QCPStructure` built from (P, A, cones) in either BCOO or BCSR, storing both
the COO (row, col) indices and the CSR (indices, indptr) once at
construction, plus a `P_storage: "upper" | "full"` flag; one `QCP` class whose
`jvp`/`vjp` pick the BCOO or BCSR adjoint by that flag. `HostQCP`,
`DeviceQCP`, `QCPStructureCPU` and `QCPStructureGPU` would remain as thin
constructors for compatibility (cvxpylayers' CuClarabel interface uses
`DeviceQCP(P, A, q, b, x, y, s, QCPStructureGPU(P, A, cones))` and
`.vjp(dx, dy, ds)`). `differentiable_solution` already shows the shape this
takes. Decide: (a) whether to keep both storage conventions for P or
standardize on one, (b) whether the old names stay as aliases or are
deprecated.

**Wave 5 — Solver strategy + gauge fixing (done; landed before Waves 3/4).**
- `diffqcp/solvers.py`: `AbstractDerivativeSolver` with `LSMRSolver`
  (default) and `DenseDirectSolver`; `jvp`/`vjp` take `solver=`. Legacy
  `solve_method` strings still work (`"jax-lsmr"`, `"jax-lu"`, and
  `"nvmath-direct"` on `DeviceQCP`).
- **Gauge fixing.** Every solve is on `F' = F E` (fix `dz_N = 0`) instead of
  the singular F. JVP: least-squares solve of `F' d = r`. VJP: minimum-norm
  solve of `F'^T w = g`, which is exactly the adjoint of the gauge-fixed JVP
  and also solves `F^T w = -dz` because `dz` is orthogonal to the null
  vector. Derivation in the module docstring.
- `LSMRSolver` tolerances default to 1e-12 (float64) / 1e-6 (float32), with
  `conlim=inf`. 1e-8 left 1e-4..1e-3 error; 1e-12 costs ~5-10% more
  iterations. (lineax's `conlim=1e8` was ruled out as the cause.)
- `DenseDirectSolver` LU-factors the symmetric augmented matrix
  `[[I, F'], [F'^T, 0]]` (one factorization serves JVP and VJP). Degenerate
  points (F' rank deficient) are detected by an ~epsilon LU pivot or a large
  residual and fall back to SVD least squares. A residual check alone is not
  enough: LU on a singular but consistent system returns a valid but
  non-minimum-norm solution.
- nvmath path (since verified on a GPU, `docs/ROADMAP.md` Q10) now factors the dense augmented
  system instead of F; also fixed its all-zero shortcut, which returned a
  bare vector instead of the output tuple.
- Zero-RHS shortcut is now an exact `== 0` test (was `allclose(., 0)`,
  which zeroed small but legitimate perturbations).
- Tolerances tightened: diffcp oracle 1e-4 -> 1e-6 with no xfails, under
  both solvers; adjoint identity 1e-3 -> 1e-8; closed-form LS tests atol
  1e-7 -> 1e-9 (tighter than main's 1e-8).
- `tests/test_solvers.py`: `F z = 0`, F' full rank, solvers on full-rank and
  rank-deficient systems, augmented symmetry, legacy-string mapping, and the
  `DeviceQCP.vjp` default.
- Deferred: sparse augmented system for cuDSS (Wave 7); exposing solver
  diagnostics (residual, degeneracy flag) to callers.

**Wave 6 — Batching (contract done; internal cleanup deferred).**
- The contract is `vmap` at the boundary: (a) many perturbations of one
  problem, `vmap` over `qcp.jvp` / `qcp.vjp` inputs; (b) many problems with
  one sparsity pattern, `vmap` over the `data` and `solution` arguments of
  `differentiable_solution` (structure shared, not batched). Both already
  worked; `tests/test_batching.py` now pins them (batched vs. looped, both
  solvers, QP and SDP; agreement ~1e-11). README documents it.
- Not done: deleting the `jnp.ndim` dispatch inside the cone Jacobian
  operators. With this contract nothing inside diffqcp needs it any more, but
  `test_cone_projectors.py` still exercises the old "call `mv` on 2D input
  outside `vmap`" behaviour, and external callers may rely on it. Removing it
  is a small, separate, API-visible change.
- Upstream note: equinox emits `jax.core.mapped_aval` deprecation warnings
  under `vmap` (harmless today; watch on the next JAX upgrade).

**Wave 7 — Sparse F + direct-solve.** `bench/` harness reporting condition
number / residual / gradient norm across solvers on fixed problems. Use it
to track down the LU exploding-gradient issue. Move cuDSS path to sparse F.

**Wave 8 — `cvxpylayers` interface.** Clean interface file using `diffqcp`
directly (no CuClarabel coupling). End-to-end test:
CVXPY → cvxpylayers → diffqcp → gradient.

**Wave 9 — `cvxcp` extraction.** Once cones are stable: new repo under
`healeyq3`; `diffqcp` depends on it.

## Layer learning curves: diffqcp vs. diffcp vs. Moreau (`experiments/layer_learning_curves.py`)

Gradient descent on CVXPYlayers parameters (JAX layer, CPU), 150 iterations, same step for every backend.
Figure: `experiments/results/layer_learning_curves.png`. diffcp is left out of the power-cone problem.

- `pow`, `ls_eq`: every backend's curve overlaps (within 1%).
- `logistic`: all converge (final loss ~1e-7). diffqcp and Moreau track each other; diffcp takes a different path.
  Its gradient at θ₀ has cosine 0.89 with the other two.
- Speed (median ms/iter, jitted where possible): pow 2 / 7 (diffqcp / Moreau); logistic 53 / 30 / 5
  (diffqcp / diffcp / Moreau); ls_eq 3 / 26 / 3.

Upstream issues found (cvxpylayers 1.2.0, cvxpy 1.9.3, diffcp 1.1.5, moreau 0.4.1), not yet reported:
1. cvxpylayers MOREAU silently drops Moreau "direct cones": constraints on bare variables such as `x >= 0`, a
   power cone on `x[0:3]`, or exp cones. cvxpy's MOREAU interface puts them in `data["dir_cones"]`, and
   `MOREAU_ctx` builds its cones from `dims` only. Workaround: canonicalize with `MOREAU.DIR_CONE_KINDS = frozenset()`.
2. A second CSR-based layer built from the same `cvx.Problem` object gets corrupted data. The likely cause is
   that `get_solver_ctx` permutes the cached `reduced_P/A.reduced_mat` in place. Workaround: a fresh Problem per layer.
3. The JAX layer cannot use a custom canonical-matrix `SolverInterface`: `_solve_with_custom_vjp` reads
   `ctx.solver_ctx`, which is `None`. The DIFFCP JAX forward pass without a gradient crashes in `solve_only_batch`
   (`Ps` is `None`).
4. The diffcp adjoint crashes on power cones: a shape mismatch in `adjoint_derivative` (35 vs 68).

## Findings that shape the remaining waves

- **F is structurally singular.** `F z = 0` for `z = (x, y - s, 1)` (the
  embedding is positively homogeneous), on every problem tested. The output
  map `dz -> (dx, dy, ds)` annihilates `z`, and the VJP right-hand side is
  orthogonal to `z`, so the systems are consistent; LSMR copes, but LU on F
  explodes. Gauge-fixing `dz_N = 0` (drop F's last column, F') removes the
  null direction: cond(F') was 35..4e4 vs. cond(F) ~1e17, and an exact
  solve of the symmetric augmented system `[[I, F'], [F'^T, 0]]` matched the
  truncated pseudo-inverse to 1e-15..1e-6. The same matrix serves the VJP
  with a different right-hand side. Implemented in Wave 5.
- **LSMR at rtol=atol=1e-8 is not accurate enough** on moderately
  conditioned problems (1e-4..1e-3 relative error on portfolio / exp).
- diffcp limitations as an oracle: its linear-solve modes reject `P`; it has
  no power cone; its Clarabel path (1.1.6) returns wrong PSD solutions; its
  default `lsqr` mode was 0.95 off on the exp problem. Use `mode="dense"`
  with SCS at tight tolerance.

## Decisions made overnight (review these)

- Kept SCS vectorization as `diffqcp`'s internal PSD convention (matches
  diffcp and `vec_symm`); converting Clarabel data is the caller's job, via
  the new public `clarabel_to_scs_permutation`.
- `QCPProbData` keeps its Clarabel-ordered fields (experiments re-solve with
  Clarabel from them) and gains `scs_ordered()`; tests build `diffqcp`
  objects from the SCS-ordered view.
- Fixed the PSD Jacobian in `canonical.py` now rather than waiting for the
  Wave 3 file split, since it is a correctness bug.
- Did Wave 5 before Waves 3 and 4: it carries the accuracy fixes (gauge
  fixing, tolerances) and does not depend on the refactors.
- Solver classes are named `LSMRSolver` / `DenseDirectSolver` (not `LSMR`)
  to avoid clashing with `lineax.LSMR`.
- Kept `throw=True` (lineax default): LSMR failing to converge raises rather
  than returning a silently inaccurate derivative.
- Kept `solve_method` strings for backward compatibility (cvxpylayers and
  the experiments use them); `solver=` takes precedence when both are given.

## Items from the original brief not yet assigned to a wave

From `docs/original-brief.md`; fold into a wave or drop explicitly.

- Batched `jvp`/`vjp` over inputs for a single problem (test that this works
  today, independent of Wave 6's batching over problem data).
- `docs/` note on cone architecture patterns, split into: cones that reduce to
  one dimension, products of cones of differing dimension, and products of 3D
  cones (EXP/POW). Partially covered by Wave 3's `CONVENTIONS.md`.
- Consistent, complete docstrings across the package.
- Decide whether `experiments/` and `tests/` should both exist (Wave 2 made
  experiments import from `tests.problems`, which couples them).
- Keep a running learning log: architecture decisions, numerical linear
  algebra notes, DevOps how-tos (`docs/architecture/` is the intended home).

## Known issues to fix as we touch their files

Superseded by `docs/ROADMAP.md`. Status at the end of the session:
`in_structure`, the `QCPStructureLayers` stub and the `diag` annotation are
fixed (wave 4); the `ndim` dispatch and the nvmath path are roadmap items
E4 and E3.

- [fixed] `diffqcp/problem_data.py:295,298,324,326` — `ObjMatrixCPU/GPU.in_structure`
  returns `None` (`pass`). Real bug.
- Cone Jacobian operators' `mv` methods (`soc.py`, `psd.py`, `pow.py`,
  `exp.py`) dispatch on `jnp.ndim` to handle vmap — fragile; replace with
  single 1D impl + `vmap` at boundary (Wave 6).
- `_jvp_nvmath` / `_vjp_nvmath` in `qcp.py` are still a separate,
  non-jittable path (Wave 5 only switched them to the augmented system).
  Folding them into an `AbstractDerivativeSolver` needs a GPU to test.
- `QCPStructureLayers` (`problem_data.py:242-261`) and `ConstrMatrixCPU`
  are stubs — decide in Wave 4.
- `diffqcp/problem_data.py:129` — `ObjMatrixCPU.__init__(P, P.T, diag)` calls
  with `diag: Array` while `ObjMatrixCPU` declares `diag: Float[BCOO, " n"]`.
  Fix in Wave 4.

## Branches

- `main` — clean baseline.
- `feature/maintenance-and-hygiene` — parked. Holds an in-flight per-cone file
  split + cvxcp scaffold (mostly empty stubs; not runnable). Its planning notes
  now live in `docs/original-brief.md` and `docs/patterns.md`, so the branch
  can be archived once Wave 3 has used its file layout as a sketch.
- `productionization` — long-running integration branch carrying all wave
  commits. Single PR off this branch lands at the end.

## Conventions for this effort

- One PR per wave; small enough to review.
- Architecture decisions get a `docs/architecture/<name>.md` note before code.
- Abstract/final discipline (see Equinox pattern doc) is enforced; type
  checker catches violations where possible.
