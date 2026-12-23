# PolySeg-Sci Methods v6 implementation audit

The current `verl` tree contains a substantial executable implementation of the
v6 estimator path.  The scientific core is dependency-free and includes vector
endpoint schemas, causal segmentation, frozen Legendre prediction, grouped
OOF fitting, Bernoulli and hard-budget propensity designs, per-boundary branch
counts, IPW residual correction, covariance/risk mapping, score-gradient exact
and sketch paths, multi-objective directions, durable budget state, checkpoint
state, and an independent serialized-round verifier.

The following v6 contracts are now enforced in code:

- event/tool boundaries may carry trigger ID, timestamp, and boundary-state
  hash;
- serialized science batches preserve explicit endpoint masks, including
  inactive NaN cells, while rejecting non-finite active values;
- feature and LF/MF normalization maps can carry a training split hash;
- predictor checkpoints carry an OOF fold manifest and reject missing fold
  separation;
- verifier checks pair propensities, branch count/RNG/policy provenance,
  budget inheritance, restore evidence, predictor contracts, PSD gradient
  metrics, boundary interval overlap/shape coverage, and replayable ledger
  journals;
- boundary sidecars retain endpoint-pair joint propensities and effective
  selection/response propensities;
- boundary evidence sidecars carry a content hash that the verifier recomputes;
- configured JSON gradient metrics are loaded by the OpenAI4S provider and
  passed through to the round contract;
- `gradient_risk_from_covariance` applies a registered PSD metric to the
  coordinate-space covariance without discarding cross-boundary blocks;
- frozen feature contracts support an optional empirical-CDF quantile transform
  with midrank ties, epsilon clipping, split provenance, and round-trip hashes;
- `run_science_round` can clip only the frozen predictor baseline to registered
  endpoint ranges and records raw/safe predictions separately; corrected HF
  values remain unclipped;
- `ScoreGradientSketcher.admit` binds exact calibration metrics, thresholds,
  calibration hash, and actor checkpoint hash before a sketch can be required
  for research allocation; unadmitted sketches fail closed when that gate is on;
- synthetic padding and ragged science materialization fill inactive endpoint
  cells with NaN and false masks rather than copying finite terminal values;
- serialized AgentLoop transport preserves explicitly masked inactive endpoint
  cells (including NaN) while requiring finite active cells;
- boundary sensitivity is retained as a versioned score-gradient sidecar, and
  endpoint-schema/evaluator hashes are bound into boundary restore evidence;
- verification reports separate engineering, estimator, restore, and research
  eligibility levels;
- OpenAI4S research requests can require durable evidence and OOF residuals;
- `polyseg_sci.simulation.run_e0_validation` provides a deterministic finite
  synthetic Monte Carlo gate for value bias and covariance diagnostics.
- `run_e0_suite` and `run_e1_frozen_comparison` provide matched-budget,
  common-random-number controlled comparisons, including FOCUS-style,
  MLP+gradient-risk, and audited nonresponse naive/IPW ablations.  Zero-
  propensity oracle and polynomial-only arms are explicitly marked as not
  IPW-unbiased.
- `run_e3_restore_fault_matrix`, `run_e4_calibration_suite`,
  `run_e2_predictor_suite`, `run_e6_decoupling_suite`, and `run_e7_budget_grid` provide labeled
  synthetic diagnostics for the corresponding methods sections.  E2 reports
  basis condition/spectral/interval/gradient metrics, E4 includes held-out
  and domain-shift calibration, and E7 changes the synthetic execution
  horizon independently of verification budget.  They do not
  constitute live durable-restore evidence, full FOCUS reproduction, or
  end-to-end scientific-task results.
- adaptive PPO advantages now dispatch mixed async/TQ rows by their recorded
  `(q,m)` selector pair and restore original row order;
- `FrozenFeatureProjector` records a deterministic orthogonal projection,
  actor checkpoint hash, seed, and projection digest, and enforces a
  gradient-free hidden-state transform with checkpoint round-trip validation;
- `JointRiskAllocator` searches a finite serialized `(q,m,partition,p,n)` grid
  with conditioning/coverage constraints and rejects held-out-outcome choice.

The following items remain external or experimental and must not be claimed as
completed v6 scientific evidence: durable restore proof from a live OpenAI4S
session, a full FOCUS reproduction, matched-budget multi-seed experiment
records, and end-to-end independent scientific-task gains.  The E2--E7
functions above are executable synthetic diagnostics and protocol checks; they
are not substitutes for those records.  The code intentionally fails closed or
labels these paths as diagnostic until their harness/evaluator and experiment
records are supplied.

Historical validation records cite 317 focused PolySeg/provider/reward-loop
tests, including the v6 gate and selector/projector/joint-design tests. Those
records are not current checkout results; current verification must report the
actual dependency environment, test output, `py_compile` output, and
`git diff --check` status.  Historical experiment receipts whose recorded
source hashes no longer match the current checkout remain stale evidence and
are reported as such by their verifiers.

The historical 317-test regression selection is not a current verification result
for the present checkout. After the v6 transport, predictor-baseline, and metric
changes, the focused regression selection must be rerun in an environment with the
repository's complete test dependencies; missing local dependencies or absent live
OpenAI4S receipts must be reported rather than converted into a pass.
