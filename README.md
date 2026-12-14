# Bio-COMSOL

Ion transport on graphs: a Nernst-Planck-Poisson model for synthetic ion systems and biological tissue.

Validated against analytical solutions for Nernst equilibrium, 1D diffusion (first-order convergence), Boltzmann distribution, and 2D Poisson symmetry.

Russian version: README.ru.md

## CI

![Tests](https://img.shields.io/badge/tests-315%20passed-brightgreen)

## What it is

A modular system for simulating:

- Ion transport in electrolytes and biological tissue
- Membrane potentials via the Poisson equation
- Hodgkin-Huxley neurons with dynamic Nernst potentials
- Synapses and networks with STDP-based learning
- Self-consistent potential — phi depends on concentrations
- Transport via the Scharfetter-Gummel scheme (positivity at Pe > 2)
- EDL conductance of nanopores: strict Poisson-Boltzmann, GG0(r) factor,
  current rectification in a conical pore

## Structure

```
Bio_comsol/
  biological/
    diffusion.py        # NPP: Picard / sparse Newton, graph-based boundaries, SG
    iterative_solver.py # Iterative solver (CG + SSOR preconditioning)
    glia.py             # Glia 200x200: one solver for both problems
    units.py            # Units contract: SI inside, biology at the boundary
    neuron.py           # Hodgkin-Huxley, dynamic Nernst
    synapse.py          # Synapses, STDP, spike detection
    ai_backends.py      # manual / mock / API
    chip2d.py           # Ion chip: 2D pore cross-section, electrodes, reservoirs
    edl_core.py         # EDL: strict Poisson-Boltzmann, GG0(r)
    cone_graph.py       # Graph-based conical pore on a calibrated graph
    calibrate.py        # Physical calibration: lambda_D, e/nm^2 <-> C/m^2 bridge
    rectifier.py        # Conical pore + EDL conductance (v0.7.1)
  network/
    graph.py            # Graph with a spatial metric, GridGraph2D/3D
    sg_scheme.py        # Scharfetter-Gummel scheme (Bernoulli function)
  configs/
    config.yaml
  tests/                # all tests, including those moved from network/
  run_R_scan.py         # Stage 7.2b: R(c_M, sigma_s) scan with grid convergence
  run_R_physical.py     # 7.2b: R measurement at a calibrated point (N=1001, scan predecessor)
  run_IV_curve.py       # Stage 7.2c: I-V curve +/-40 kT/e, anchor I(0) ~ 1e-8
  validate_edl_link.py  # Stage 7.2d: graph <-> Donnan (median 0.001-0.009%)
  validate_gg0_bridge.py# Stage 7.2d: graph <-> strict PB via GG0 (<=5.6%, PASS)
  main.py
  config.yaml
  README.md
  LICENSE               # MIT
```

## Physics

### Ion transport (Nernst-Planck-Poisson)

Nernst-Planck flux:

    J_i = -D_i * grad(c_i) - (D_i * z_i * F / RT) * c_i * grad(phi)

Poisson equation:

    laplacian(phi) = -(F / eps) * sum(z_i * c_i)

Schemes:

- **Picard** — linear convergence, up to 20 iterations
- **Newton** — quadratic convergence, 1-2 iterations (analytical Jacobian)
- **SG (Scharfetter-Gummel)** — concentration positivity at any dt and Pe > 2

### Boundaries from graph attributes (v0.9.0+)

A Dirichlet boundary can be set at an arbitrary node via graph attributes
(`node_type`, `phi_boundary`, `c_boundary`); the solver is geometry-blind —
a 1D chain and a 2D grid run on the same core. Attribute reading is
protected (v0.9.3): non-string `node_type` values and non-dict `c_boundary`
specs do not crash the constructor; empty markup falls back gracefully to
legacy nodes.

### Sparse Newton (v0.9.2)

Jacobian assembly in CSR without tolil conversions in the hot loop:
`J_k = A_mats[k] + dt * (S_mask @ adv_jac)`. Benchmark on a 50x50 grid,
4 ions: Jacobian assembly is **27x faster** (177 -> 6.6 ms/step), a full step
takes **131 ms**. Benchmark for a ~40,000-node glia: 8-9 s/step on direct solvers — an iterative solver is needed beyond that. Also fixed: phi lagging
one iteration behind in self-consistent mode.

### Hodgkin-Huxley neuron

    C_m * dV/dt = I_ext - I_Na - I_K - I_L

With dynamic Nernst equilibrium potentials:

    E_i = (RT / z_i F) * ln(c_i_out / c_i_in)

Overflow protection: `np.clip(V, -100, 100)` before exponentials.

### Synapses and STDP

Conductance-based model with spike detection and learning:

- LTP — pre before post, weight grows
- LTD — post before pre, weight decreases
- Weight clipping, exponential decay

### Units contract (units.py)

All internal computations are strictly in SI (V, m, s, K); external inputs/outputs
are in biological units (mV, um, ms). The constants RT/F and F/RT are computed
from CODATA (not hard-coded); sanity locks: Nernst slope at 37 C =
26.7267 mV, E_K at 5/140 = -89.06 mV. The round trip mV -> V -> mV is not
bit-for-bit (~1e-14 mV on ~13% of values) — the caveat is locked by
`test_roundtrip_not_bitexact_documented`.

### EDL conductance and rectification (Stage 7.2, tag stage-7.2-complete)

**7.2a — EDL chip.** `biological/edl_core.py` — strict Poisson-Boltzmann with
hybrid branches: planar (kr < 1) and cylindrical (kr >= 1); Gauss charge
recovery as a self-check (cylinder 0.00%, planar <=7.1%). `biological/rectifier.py`
(v0.7.1) — a conical pore with sigma_eff(x) = sigma_bulk * GG0(r(x)); anchor: the
ohmic regime is linear, so for any geometry and any charge R = 1.0 exactly —
this is a proven limit of the ohmic model; true rectification R > 1 lives in
BiologicalDiffusion.

**7.2b — graph pore.** `biological/cone_graph.py` + `biological/calibrate.py`
— physical graph calibration (lambda_D, dx, units bridge e/nm^2 <-> C/m^2).
R(c_M, sigma_s) scan with grid convergence: `run_R_scan.py` (N=2001);
the non-monotonic dependence of R on charge is reproduced.

**7.2c — I-V curve.** `run_IV_curve.py`: +/-40 kT/e, anchor I(0) ~ 1e-8,
rectification up to R ~ 1.5. Reference files: `IV_c0_01_s-0_05.csv`,
`IV_c0_145_s-0_05.csv`.

**7.2d — validation bridge.** `validate_edl_link.py` (v3): graph <-> Donnan,
medians 0.001% (0.145 M) / 0.009% (0.01 M) in the equivalence zone.
`validate_gg0_bridge.py` (v2): graph <-> strict PB via GG0, maximum 5.60%
(0.01 M, r=20 nm) < the 6% threshold -> PASS. Known idealization: the
cross-section-averaged potential of the pure cylindrical branch deviates from
Donnan by up to 8.74% (coarse-grained model, not a bug).

## Validation

| Test | Analytical solution | Tolerance |
|---|---|---|
| Nernst | E = (RT/zF) * ln(c_out/c_in) | rtol < 1e-3 |
| 1D diffusion | c0/2 * [1 - erf(x / 2*sqrt(Dt))] | max err < 1e-2 |
| Convergence order | error ~ dt | ratio 1.7..2.3 |
| Boltzmann | c ~ exp(-z*phi/kT) | R2 > 0.99 |
| Poisson symmetry (2D) | field symmetric on the grid | ~1e-15 |
| Linear field (2D) | laplacian(phi) = 0 on the grid | err < 3.9e-16 |
| SG positivity | c >= 0 at Pe > 2, any dt | strict |
| Sparse == legacy | sparse Newton vs tolil Newton | diff < 1e-12 |
| Gauss anchor (cylinder) | charge recovery from the field (edl_core) | 0.00% |
| Gauss anchor (planar) | same | <=7.1% |
| Graph <-> Donnan (median) | cross-section average, equivalence zone | 0.001-0.009% |
| GG0 bridge (graph <-> strict PB) | GG0 conductance | <=5.6% (6% threshold) |
| I-V anchor | I(0) at zero voltage | ~1e-8 |

## Running

```
pip install numpy scipy pyyaml pytest
```

Full simulation from the config:

```
python main.py
```

With CLI parameters:

```
python main.py --steps 1000 --dt 1e-4
```

Tests:

```
python -m pytest tests/ -v
```

Validation only:

```
python -m pytest tests/test_validation.py -v
```

Stage 7.2 (scans and bridges, from the repo root):

```
python run_R_scan.py
python run_IV_curve.py
python validate_gg0_bridge.py
```

## Configuration

Everything lives in `config.yaml`:

```yaml
graph:
  N: 50
  topology: chain
  conductivity: 1.0
  cross_section: 1e-8

ions:
  - {name: Na,  D: 0.01,  z: 1,  c0: 10.0}
  - {name: K,   D: 0.02,  z: 1,  c0: 100.0}
  - {name: Cl,  D: 0.015, z: -1, c0: 110.0}
  - {name: Ca,  D: 0.008, z: 2,  c0: 1.0}

solver:
  method: newton
  self_consistent: true
  dt: 1e-4

neuron:
  enabled: true
  indices: [20, 25, 30]

synapse:
  enabled: true
  stdp: true
```

## AI backends

Three modes:

- `manual` — no AI, pure computation
- `mock` — test backend for CI
- `api` — external API (DeepSeek, YandexGPT, a local model)

## Project status

**v1.0** — boundaries in the graph, 2D grid, sparse Newton, units contract.
**v1.1** — iterative solver, glia 200x200, ion chip (Stage 7),
EDL conductance and conical-pore rectification (Stage 7.2).

| Component | Status |
|---|---|
| Nernst-Planck-Poisson | done |
| Quasi-neutrality | done |
| Self-consistent potential | done |
| Newton method (sparse, 27x) | done |
| SG scheme (Pe > 2) | done |
| Boundaries from graph attributes | done |
| 2D grid (GridGraph2D) | done |
| Units contract (SI) | done |
| Hodgkin-Huxley | done |
| Dynamic Nernst | done |
| Synapses + STDP | done |
| Analytical validation | done |
| AI backends | done |
| Iterative solver (CG+SSOR) | done |
| Glia 200x200 | done |
| Ion chip (2D pore cross-section, electrodes, reservoirs) | done |
| EDL conductance, strict PB (edl_core) | done |
| Graph pore + calibration (cone_graph, calibrate) | done |
| I-V curve and cone rectification (rectifier, run_IV_curve) | done |
| Graph <-> Donnan/GG0 validation bridges | done |

## Roadmap (v1.2)

- **EDL rectification in BiologicalDiffusion**: true R > 1 in nanopores
  (7.2a proved the limit of the ohmic model — R = 1.0 exactly);
- **Metamorph**: a separate assistant project with a bridge to the engine
  (hypothesis generation with testable predictions, Lexi/Gemma soul pool);
- Integration of neurotransmitter modules.

## Applied potential: from biophysics to iontronics

A single mathematical foundation (Nernst-Planck-Poisson equations + the Scharfetter-Gummel scheme) lets **Bio-COMSOL** simulate not only living tissue,
but also design next-generation **iontronic devices**:

* **Ion transistors and diodes (`chip2d.py`, `rectifier.py`):** computing conductance, spreading resistance (Schwarz-Christoffel analytics), EDL conductance modulation (GG0) and ion transport in synthetic nanopores and polymer membranes.
* **Neuromorphic "liquid" chips:** modeling synaptic plasticity (`STDP`) and memory in electrolytes, where fast ions ($Na^+$, $K^+$) carry the signal while slow ones ($Ca^{2+}$) handle
long-term conductance switching.
* **Biosensors and microfluidics:** predicting current-voltage curves (I-V) and potential distributions in micro- and nanochannels without expensive commercial packages.
