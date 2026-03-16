# SPEC.md

# Hybrid Geometric–Koopman Training Framework for Normalized Transformer Systems

## 0. Document status

This specification defines a buildable, research-grade JAX-first framework for training and instrumenting normalized transformer-style models under a hybrid geometric regime that combines:

1. intrinsic Riemannian optimization on constrained parameter manifolds;
2. dual-flat / mirror-natural updates on probabilistic blocks;
3. pullback-Fisher metric approximations induced by model distributions;
4. Koopman-style observable dynamics for training diagnostics and reduced models.

This document is intended for code agents and senior ML engineers. It is normative unless explicitly marked as rationale, note, or optional extension.

---

## 1. Purpose

The framework exists to support a family of architectures in our setting where:

- some parameters or states live naturally on constrained manifolds such as spheres, oblique manifolds, Stiefel manifolds, or orthogonal groups;
- some blocks are inherently probabilistic and are better treated using dual coordinates, Bregman geometry, or Fisher geometry;
- training dynamics should be understood not only by scalar loss curves but also through operator-theoretic observables, mode structure, stiffness, entropy, subspace drift, and regime changes.

The framework must therefore provide a unified training law while preserving blockwise geometric differences.

The governing doctrine is:

\[
\text{statistical geometry} \Rightarrow \text{pullback Fisher},\qquad
\text{constraint geometry} \Rightarrow \text{intrinsic metric + retraction},
\]
\[
\text{objective shaping} \Rightarrow \Phi + R,\qquad
\text{learning law} \Rightarrow -\operatorname{grad}_{\mathcal G}\mathcal E,\qquad
\text{analysis} \Rightarrow \mathcal L_X\text{ on observables}.
\]

---

## 2. Scope

### 2.1 In scope

This specification covers:

- a JAX-first implementation;
- product-manifold parameter partitioning;
- blockwise geometric update rules;
- approximate pullback Fisher operators;
- hybrid metric solves;
- transformer-like model blocks with normalized and probabilistic components;
- observable collection for Koopman / EDMD analysis;
- minimal viable experiments and validation;
- extensibility toward larger normalized LLM research systems.

### 2.2 Out of scope for v1

The following are explicitly out of scope for the first implementation pass:

- exact full Fisher solves for large models;
- full-blown distributed multi-host production training;
- second-order trust-region manifold optimization beyond small optional prototypes;
- exact Koopman spectral recovery for full training state;
- hard coupling to any one production codebase such as MaxText in the initial prototype.

These may be added later once the core abstractions are stable.

---

## 3. Architectural thesis

We will not model the full training system as a single uniform manifold. Instead we define a stratified geometric stack.

### 3.1 Two-level manifold view

Let

\[
\mathcal M_{\mathrm{train}} = \mathcal M_{\mathrm{geom}} \times \mathcal M_{\mathrm{stat}}.
\]

Here:

- \(\mathcal M_{\mathrm{geom}}\) is the constrained parameter manifold for normalized blocks;
- \(\mathcal M_{\mathrm{stat}}\) is the statistical manifold of model-induced predictive or routing distributions.

This split is mandatory. It avoids the mistake of forcing hypersphere- or Stiefel-constrained parameters into a globally dual-flat story, while still allowing dual-flat structure where probability actually lives.

### 3.2 Model map

For each input \(x\), the model induces a smooth map

\[
\Psi_x : \mathcal M_{\mathrm{geom}} \to \mathcal M_{\mathrm{stat}},\qquad
\vartheta \mapsto p_\vartheta(\cdot\mid x).
\]

The statistical geometry of the output space is pulled back to the constrained parameter manifold through \(\Psi_x\).

### 3.3 Hybrid metric

Let \(F\) denote the Fisher metric on \(\mathcal M_{\mathrm{stat}}\). Let \(G^{\mathrm{int}}\) denote the intrinsic metric on \(\mathcal M_{\mathrm{geom}}\). Then define

\[
G^{\mathrm{pb}}_\vartheta
:=
\mathbb E_{x}\big[D\Psi_x(\vartheta)^*\,F_{\Psi_x(\vartheta)}\,D\Psi_x(\vartheta)\big],
\]

and the hybrid metric

\[
\mathcal G_\vartheta = G^{\mathrm{pb}}_\vartheta + \beta G^{\mathrm{int}}_\vartheta,
\qquad \beta \ge 0.
\]

This hybrid metric is the default geometric object driving learning.

---

## 4. Mathematical training law

### 4.1 Objective

The training objective is

\[
\mathcal E(\vartheta)
=
\mathcal L_{\mathrm{data}}(\vartheta)
+ \lambda\,\Phi(\vartheta)
+ \mu\,R(\vartheta).
\]

Where:

- \(\mathcal L_{\mathrm{data}}\) is typically NLL / cross-entropy, optionally plus auxiliary task losses;
- \(\Phi\) is a higher-order shaping potential, possibly encoding interaction tensors, bandgap shaping, alignment energies, or other structured inductive biases;
- \(R\) is a geometry-preserving regularizer such as orthogonality defect, hypersphere deviation, entropy shaping, mixer penalty, or subspace consistency term.

### 4.2 Continuous-time law

The canonical continuous-time learning law is

\[
\dot\vartheta = -\operatorname{grad}_{\mathcal G} \mathcal E(\vartheta).
\]

### 4.3 Discrete-time law

The actual implementation is blockwise. Constrained blocks use tangent projection plus retraction. Dual-flat probabilistic blocks use mirror-natural updates. Euclidean blocks may use standard preconditioned gradient steps.

### 4.4 Lyapunov property

The framework must preserve the interpretation that, in continuous time,

\[
\frac{d}{dt}\mathcal E(\vartheta_t)
= -\|\operatorname{grad}_{\mathcal G}\mathcal E(\vartheta_t)\|^2_{\mathcal G}
\le 0.
\]

The discrete implementation should aim to approximate this descent behavior modulo stochastic minibatch noise and approximation error.

---

## 5. Parameter partitioning

The parameter tree must be partitioned into three top-level classes:

\[
\vartheta = (\vartheta_{\mathrm{geom}},\,\vartheta_{\mathrm{dual}},\,\vartheta_{\mathrm{euc}}).
\]

### 5.1 Geometric blocks

These are parameters constrained to manifolds. Initial supported types:

- sphere-normalized vectors;
- oblique matrices;
- Stiefel matrices;
- orthogonal mixers;
- Householder/Givens-structured mixers.

### 5.2 Dual-flat probabilistic blocks

These are blocks naturally represented in dual statistical coordinates. Initial supported types:

- router logits / simplex gates;
- mixture weights;
- temperature-controlled categorical blocks;
- optional attention summary simplices.

### 5.3 Euclidean blocks

These remain unconstrained in v1. Initial supported types:

- biases;
- scalar gains;
- small adapter parameters;
- optional residual scaling factors.

### 5.4 Non-negotiable rule

Every trainable parameter leaf must declare its update geometry via registry metadata. No unlabeled trainable leaf is allowed in the final framework.

---

## 6. Blockwise geometry requirements

### 6.1 Sphere vectors

A vector constrained to the unit sphere must satisfy

\[
\|x\|_2 = 1.
\]

The tangent projection at \(x\) is

\[
\Pi_{T_x\mathbb S^{n-1}}(g) = g - \langle x,g\rangle x.
\]

The default retraction is normalization retraction:

\[
R_x(\delta)=\frac{x+\delta}{\|x+\delta\|_2}.
\]

### 6.2 Oblique matrices

An oblique matrix has unit-norm columns. Projection and retraction are applied columnwise.

### 6.3 Stiefel matrices

A Stiefel matrix \(W\in \mathrm{St}(n,p)\) satisfies

\[
W^\top W = I_p.
\]

Default tangent projection must support the standard projected form. Default retractions allowed in v1:

- QR retraction;
- polar retraction.

Both must be implemented behind a common interface.

### 6.4 Orthogonal mixers

Orthogonal mixer blocks may be represented either explicitly as orthogonal matrices or implicitly through structured parameterizations such as Householder chains or Givens products.

The representation must expose:

- forward apply;
- tangent update or parameter-space update;
- optional reconstruction to dense form for diagnostics.

### 6.5 Dual-flat simplex blocks

A probabilistic block with simplex output must expose both natural and expectation coordinates, and support mirror descent or an equivalent natural-gradient step in its dual geometry.

---

## 7. Dual-flat statistical calculus

### 7.1 Coordinate requirements

Each dual-flat block must define:

- natural coordinates \(\xi\);
- expectation coordinates \(\eta\);
- a forward transform \(\eta = \nabla\psi(\xi)\);
- an inverse transform \(\xi = \nabla\phi(\eta)\).

### 7.2 Update law

The default blockwise update law is

\[
\eta^{+} = \eta - \alpha \nabla_\xi \mathcal E,
\qquad
\xi^{+} = \nabla\phi(\eta^{+}).
\]

This operationally realizes mirror-natural descent for the block.

### 7.3 Validity requirements

After each update, the block must preserve domain validity. Examples:

- simplex probabilities sum to one and remain nonnegative;
- logit parameterizations remain finite within configured numerical bounds;
- temperature or entropic control parameters remain inside configured ranges.

### 7.4 Minimal initial implementation

The first dual-flat implementation may specialize to categorical/simplex models with softmax-linked natural coordinates, provided the abstraction does not preclude later exponential-family extensions.

---

## 8. Pullback Fisher layer

### 8.1 General form

The framework must provide a `MetricProvider` abstraction that can apply and approximately invert Fisher-like operators without forming dense global matrices by default.

### 8.2 Supported approximation classes

v1 must support at least:

- diagonal empirical Fisher;
- block-diagonal empirical Fisher;
- low-rank-plus-diagonal Fisher sketch;
- exact tiny-block Fisher for small dual blocks.

### 8.3 Required design rule

For any block larger than a configurable threshold, dense Fisher instantiation is forbidden unless an explicit override flag is set.

### 8.4 Empirical Fisher source

The empirical Fisher may be estimated from minibatch gradients of the log-likelihood or equivalent score-function approximations. The estimate source and averaging window must be configurable.

### 8.5 Numerical stabilization

All Fisher solves must support damping:

\[
F \mapsto F + \epsilon I.
\]

The damping schedule may be constant or adaptive. Every solve must log the effective damping used.

---

## 9. Hybrid metric operator

### 9.1 Required abstraction

The hybrid metric must be represented as an operator exposing:

- `apply(params, tangent)`;
- `solve(params, cotangent)`.

### 9.2 Solve strategy

The solver may be blockwise heterogeneous. Allowed strategies:

- direct analytic solve for tiny blocks;
- diagonal solve;
- Cholesky for small SPD blocks;
- conjugate gradient for implicit blocks;
- low-rank Woodbury-style solve where appropriate.

### 9.3 Solve contract

`solve` must return a pytree of the same structure as the projected gradient/cotangent input.

### 9.4 Logging requirements

For every step, the metric layer must log:

- solve strategy per block;
- damping per block;
- estimated condition proxy per block;
- solve residual norm where iterative methods are used.

---

## 10. Objective components

### 10.1 Data loss

Default data loss is tokenwise or samplewise cross-entropy / NLL. Support must exist for sequence masking and causal language modeling.

### 10.2 Potential \(\Phi\)

`potentials.py` must support pluggable higher-order shaping objectives. Initial required forms:

- orthogonality-aware interaction potential;
- subspace-alignment potential;
- entropy coupling potential for routers;
- optional spectral-gap shaping proxy.

The framework must permit \(\Phi\) to be evaluated either purely from parameters or from parameters plus auxiliary forward-pass statistics.

### 10.3 Regularizer \(R\)

Initial required regularizers:

- orthogonality defect penalty;
- hypersphere norm deviation penalty;
- router entropy target penalty;
- mixer energy penalty;
- optional collapse-control penalty based on cosine concentration or singular-value flattening.

### 10.4 Composition

All objective components must compose through a single `composed.py` layer that returns:

- total scalar loss;
- structured component dictionary;
- optional aux traces needed by diagnostics.

---

## 11. Model block requirements

### 11.1 Minimum supported model

v1 must support a small transformer-like model containing at least:

- embeddings;
- one or more self-attention blocks;
- one or more MLP blocks;
- output projection;
- optional router or head-mixer block.

### 11.2 Normalized linear maps

Normalized linear maps must support at least one of:

- column-normalized / oblique parameterization;
- sphere-normalized vectorized parameterization;
- Stiefel/orthogonal parameterization for selected blocks.

### 11.3 Attention block

A normalized attention block must expose:

- Q/K/V/O projections;
- optional head mixer;
- optional router/gating mechanism;
- auxiliary statistics for entropy, head coupling, and similarity diagnostics.

### 11.4 MLP block

A normalized MLP must expose auxiliary statistics for hidden-state similarity, collapse/recovery behavior, and spectrum proxies where feasible.

### 11.5 Output interfaces

The model API must support `return_aux=True` to expose per-block diagnostics without a separate recomputation pass whenever possible.

---

## 12. Update pipeline

### 12.1 Overall train-step sequence

Each training step must follow this sequence:

1. forward pass;
2. objective evaluation;
3. gradient computation;
4. tangent projection on geometric blocks;
5. hybrid metric solve;
6. blockwise update application;
7. retraction / mirror update / Euclidean step as appropriate;
8. observable evaluation;
9. state and logging update.

### 12.2 Tangent projection rule

Every gradient on a geometric block must be projected to the tangent space before metric inversion or retraction.

### 12.3 Dual update rule

Every dual-flat block must update in its declared dual geometry, not by naïve Euclidean stepping on probabilities.

### 12.4 Euclidean fallback rule

Euclidean blocks may use AdamW-style or SGD-style updates, but the exact optimizer must be made explicit in configuration and logged.

### 12.5 Mixed-block atomicity

The train step must update all blocks coherently from the same loss/gradient evaluation. No stale asynchronous sub-block updates are allowed in v1.

---

## 13. Koopman layer

### 13.1 Purpose

The Koopman layer exists to linearize the evolution of selected observables of training, not the full raw state directly.

### 13.2 Observable vector

At each step or configured interval, the framework must record an observable vector \(o_t\in\mathbb R^m\).

Initial required observables include:

- total loss;
- NLL;
- potential value \(\Phi\);
- regularizer value \(R\);
- hybrid gradient norm;
- parameter-space or tangent-space step norm;
- empirical Fisher trace;
- Fisher top-eigenvalue proxy;
- Fisher condition proxy;
- router entropy;
- attention entropy;
- orthogonality defect;
- hypersphere deviation;
- principal-angle drift;
- head-mixing energy;
- cosine-collapse metrics;
- optional singular-value or subspace summaries.

### 13.3 EDMD requirements

The framework must provide an EDMD implementation that constructs an approximate Koopman operator from observable pairs \((o_t,o_{t+1})\).

Minimum supported feature lifts:

- identity lift;
- affine lift;
- selected quadratic lift.

### 13.4 Spectral outputs

The Koopman layer must support extraction of:

- dominant eigenvalues;
- mode amplitudes;
- prediction residuals;
- windowed spectral drift;
- regime-change alerts when spectral structure changes abruptly.

### 13.5 Computational budget

Koopman analysis must operate on buffered observables, not on full activations or raw parameters by default.

---

## 14. Diagnostics

### 14.1 Geometry diagnostics

Required:

- tangent norm vs ambient norm;
- retraction displacement magnitude;
- manifold constraint violation after update;
- principal angles between selected learned subspaces;
- orthogonality defect metrics.

### 14.2 Information-geometric diagnostics

Required:

- Fisher trace;
- Fisher diagonal statistics;
- top eigenvalue proxy;
- log-condition proxy;
- router KL-to-uniform;
- entropy concentration metrics.

### 14.3 Representation diagnostics

Required:

- hidden-state cosine similarity statistics;
- post-MLP collapse / recovery metrics;
- inter-head coupling measures;
- output-mixer energy or correlation metrics.

### 14.4 Operator-dynamics diagnostics

Required:

- dominant Koopman eigenvalues over time;
- one-step observable prediction error;
- mode energy trend;
- detected phase-transition markers.

### 14.5 Logging backends

The framework must log to:

- console summary;
- structured JSONL or CSV;
- optional Weights & Biases integration.

W&B integration is optional in code organization but required in interface design.

---

## 15. Package layout

The codebase must be organized as follows or an extremely close equivalent:

```text
hybrid_geom_koopman/
  configs/
    model.py
    optimizer.py
    diagnostics.py
    experiment.py

  geometry/
    base.py
    sphere.py
    oblique.py
    stiefel.py
    orthogonal.py
    simplex.py
    dualflat.py
    registry.py
    retractions.py
    projections.py
    transports.py

  metrics/
    base.py
    intrinsic.py
    fisher.py
    pullback.py
    hybrid.py
    approximations.py

  objectives/
    nll.py
    potentials.py
    regularizers.py
    composed.py

  blocks/
    normalized_linear.py
    normalized_attention.py
    normalized_mlp.py
    router.py
    orthomixer.py
    householder_mixer.py

  optim/
    riemannian.py
    mirror.py
    hybrid_step.py
    schedules.py
    preconditioners.py

  koopman/
    observables.py
    streaming_stats.py
    edmd.py
    spectra.py
    reduced_model.py

  diagnostics/
    fisher.py
    curvature.py
    subspaces.py
    entropy.py
    orthogonality.py
    routing.py
    training_dynamics.py

  models/
    transformer.py
    interfaces.py

  train/
    state.py
    step.py
    loop.py
    eval.py

  tests/
    test_geometry.py
    test_retractions.py
    test_dualflat.py
    test_hybrid_metric.py
    test_koopman.py
    test_train_step.py
```

Minor deviations are acceptable only if the separation of concerns remains equivalent.

---

## 16. Core interfaces

### 16.1 Manifold block protocol

The system must define a protocol equivalent to:

```python
class ManifoldBlock(Protocol):
    def project_tangent(self, param, euclid_grad): ...
    def retract(self, param, tangent_step): ...
    def inner(self, param, u, v): ...
    def norm(self, param, u): ...
```

### 16.2 Dual-flat block protocol

```python
class DualFlatBlock(Protocol):
    def natural_to_expectation(self, xi): ...
    def expectation_to_natural(self, eta): ...
    def mirror_step(self, xi, grad_xi, step_size): ...
    def bregman_divergence(self, xi_new, xi_old): ...
```

### 16.3 Metric provider protocol

```python
class MetricProvider(Protocol):
    def apply(self, params, tangent_vec): ...
    def solve(self, params, cotangent_vec): ...
```

### 16.4 Observable protocol

```python
class Observable(Protocol):
    def __call__(self, train_state, batch, aux): ...
```

### 16.5 Registry requirements

The framework must maintain registries for:

- manifold block types;
- dual-flat block types;
- metric providers;
- observables;
- regularizers;
- potentials.

All registries must be configuration-driven.

---

## 17. JAX implementation constraints

### 17.1 Functional purity

The training code must be functionally pure at step level and compatible with `jax.jit`.

### 17.2 Pytrees

All model parameters, gradients, tangent vectors, and metric-solved directions must be pytrees with aligned structure.

### 17.3 RNG discipline

All stochasticity must flow through explicit PRNGKey management.

### 17.4 Shape stability

No data-dependent control flow may alter pytree structure or tensor ranks during a jitted train step.

### 17.5 Host-device transfers

Metrics and observables must minimize unnecessary host-device synchronization. Koopman buffer updates should support device-side accumulation where practical, with host-side summarization at configured intervals.

---

## 18. Configuration system

### 18.1 Required config groups

The framework must have configuration objects for:

- model architecture;
- geometry declarations;
- optimizer / metric settings;
- objective weights;
- diagnostics selection;
- Koopman buffer and EDMD settings;
- experiment control.

### 18.2 Required optimizer config fields

At minimum:

- learning rate(s);
- damping(s);
- beta weight for intrinsic metric;
- manifold retraction type per block class;
- Fisher approximation type per block class;
- CG iteration budget or solve tolerance;
- Euclidean optimizer choice for fallback blocks.

### 18.3 Required diagnostics config fields

At minimum:

- observable interval;
- Koopman window size;
- EDMD feature lift choice;
- logging frequency;
- W&B enable flag;
- spectral alarm thresholds.

---

## 19. Train-state schema

The train state must include at least:

- parameters;
- optimizer auxiliary state;
- RNG state;
- step index;
- metric statistics;
- observable buffer for Koopman analysis;
- scalar metric summary;
- optional EMA or checkpoint metadata.

The exact implementation may vary, but the schema must support checkpointing and deterministic restart.

---

## 20. Required train-step pseudocode

The implementation must be traceable to the following skeleton:

```python
def train_step(state, batch, rng):
    def loss_fn(params):
        logits, aux = model_apply(params, batch, rng, return_aux=True)
        total, components = composed_objective(params, logits, batch, aux, cfg)
        return total, (aux, components)

    (loss, (aux, components)), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)

    tangent_grads = project_all_tangent(state.params, grads, geometry_registry)
    search_dir = hybrid_metric.solve(state.params, tangent_grads)

    new_params = apply_hybrid_update(
        state.params,
        search_dir,
        geometry_registry,
        dualflat_registry,
        euclidean_optimizer_state=state.optimizer_aux,
        cfg=cfg,
    )

    obs = evaluate_observables(state, batch, aux, components, grads, tangent_grads, search_dir)
    new_state = update_train_state(state, new_params, obs, loss, components, rng)
    return new_state
```

Any implementation divergence must preserve the same semantics.

---

## 21. Minimal viable experiment plan

### 21.1 Objective

Demonstrate that the hybrid geometric regime is implementable and yields meaningful diagnostics relative to conventional baselines.

### 21.2 Minimum model

The minimum model must include:

- small token embedding;
- one or two self-attention blocks;
- one MLP block;
- one optional orthogonal or Householder head mixer;
- one optional simplex router block.

### 21.3 Baselines

v1 experiments must compare at least:

1. Euclidean Adam or AdamW baseline;
2. intrinsic-only geometric update;
3. dual-only natural/mirror update for probabilistic blocks;
4. full hybrid update.

### 21.4 Evaluation metrics

Required:

- training loss curves;
- validation loss or perplexity on toy task;
- constraint preservation;
- Fisher conditioning trends;
- entropy and routing trends;
- Koopman spectral summaries;
- representation-collapse diagnostics.

### 21.5 Toy tasks

Initial toy tasks may include:

- tiny language modeling;
- synthetic sequence classification;
- mixture-routing toy task;
- attention-heavy copy/induction-style toy task.

The chosen task must be simple enough to iterate quickly while still exercising all three parameter classes.

---

## 22. Testing requirements

### 22.1 Geometry tests

`test_geometry.py` and `test_retractions.py` must verify:

- tangent projections are tangent to tolerance;
- retractions land back on the intended manifold to tolerance;
- manifold norms / orthogonality constraints remain valid after repeated small updates.

### 22.2 Dual-flat tests

`test_dualflat.py` must verify:

- coordinate transforms are mutually consistent;
- mirror steps preserve simplex validity;
- simple known cases match closed-form exponentiated-gradient or softmax-linked behavior.

### 22.3 Metric tests

`test_hybrid_metric.py` must verify numerically:

- symmetry of the applied operator where expected;
- positive-definite action on sampled tangent vectors;
- solve residuals below tolerance on synthetic SPD cases.

### 22.4 Koopman tests

`test_koopman.py` must verify that EDMD recovers the dominant spectrum of a known linear or mildly nonlinear benchmark to acceptable approximation.

### 22.5 Train-step tests

`test_train_step.py` must verify:

- one step runs end-to-end under `jax.jit`;
- objective decreases on a deterministic toy problem for sufficiently small step size;
- observable vectors have stable shape and contain no NaNs.

---

## 23. Performance requirements

### 23.1 Prototype target

The v1 prototype must run on a single GPU or CPU for toy models without requiring distributed infrastructure.

### 23.2 Efficiency rule

The additional geometric machinery must be optional and blockwise configurable so that ablations can disable expensive features individually.

### 23.3 Profiling

The framework must log the step-time decomposition across:

- forward/backward;
- metric solve;
- retractions / mirror transforms;
- diagnostics;
- Koopman update.

---

## 24. Numerical stability requirements

The framework must include guardrails for:

- division by tiny norms in normalization retractions;
- QR / polar instability near rank deficiency;
- Fisher singularity and ill-conditioning;
- simplex underflow / overflow in logit transforms;
- NaN/Inf detection in observables and metric solves.

Every guardrail event must emit a structured warning counter.

---

## 25. Instrumentation doctrine for our setting

The framework is not merely an optimizer. It is an optimizer-plus-instrumentation system for normalized architectures.

Therefore the following are considered first-class outputs, not optional extras:

- hidden-state cosine collapse/recovery statistics;
- head-mixer or output-mixer energy tracking;
- subspace drift and principal-angle tracking;
- entropy concentration and routing sharpness;
- metric-preconditioned stiffness surrogates;
- Koopman slow-mode estimates.

This doctrine is mandatory because our research goals include diagnosing why normalized systems stabilize, collapse, recover, or phase-shift during training.

---

## 26. Extensions reserved for v2+

The architecture must be designed to admit later support for:

- distributed multi-device training;
- MaxText-compatible block wrappers;
- more exact natural-gradient approximations;
- trust-region or line-search manifold methods;
- structured Hessian or Hessian-vector diagnostics;
- controlled Koopman models with explicit minibatch/input channels;
- richer mixer parameterizations including block Householder or Lie-algebra flows.

No v1 design decision may preclude these extensions.

---

## 27. Deliverables

The implementation effort driven by this specification must produce:

1. a JAX codebase matching the package structure above or an equivalent;
2. at least one working toy experiment end-to-end;
3. a small test suite covering the critical abstractions;
4. configuration examples for the minimal experiment matrix;
5. logging outputs demonstrating geometry, statistics, and Koopman diagnostics.

Optional but desirable:

- notebook demo;
- WandB dashboard templates;
- concise design note explaining extension hooks.

---

## 28. Acceptance criteria

The SPEC is considered successfully implemented when all of the following are true:

- the framework trains a toy normalized transformer end-to-end;
- geometric blocks retain their constraints to configured tolerance;
- dual-flat blocks update valid probabilistic objects without numerical failure;
- hybrid metric solves run and log diagnostics;
- observable buffers are populated and EDMD runs on them;
- baseline comparisons can be launched from configuration without code edits;
- the test suite passes;
- the code is structured so additional manifolds, dual blocks, and observables can be added without rewriting the training core.

---

## 29. Final implementation priorities

The build order must be:

1. core geometry abstractions and registries;
2. sphere / oblique / orthogonal block support;
3. categorical/simplex dual-flat block;
4. hybrid metric operator with diagonal or block-diagonal Fisher approximation;
5. end-to-end train step;
6. observable collection;
7. EDMD / Koopman layer;
8. diagnostics expansion;
9. ablations and experiment matrix.

This ordering is mandatory unless a clear engineering reason is documented.

---

## 30. Closing note

This framework should be implemented with elegant pragmatism. The aim is not maximal mathematical ornamentation in code. The aim is a rigorous, extensible system in which:

- geometry is explicit;
- blockwise differences are respected;
- learning laws are interpretable;
- diagnostics are rich enough to reveal nontrivial training structure.

That is the standard for this build.
