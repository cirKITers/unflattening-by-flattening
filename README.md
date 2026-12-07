# Unflattening by Flattening

This project contains the numerical experiments and figure generator for our paper [*Unflattening by Flattening: How Input Distributions Shape Output Variance in Angle-Encoded Circuits*](https://doi.org/10.48550/arXiv.2610.01446).
The paper studies how input distributions and circuit algebras affect the trainability of quantum machine learning circuits.

## Layout

```text
unflattening/     experiments and utilities shared by all studies
├── experiments/  one module per experiment, with parameters and a main() entry point
├── pipeline.py   one Fluksio flow per study, one node per experiment
├── figures.py    CSV I/O and figure rendering
└── utils/
    ├── dla.py    Pauli-string Lie algebras and statevector validation
    ├── doping.py non-Gaussian RZZ gates in matchgate circuits
    ├── priors.py angle priors, polar encoding, and input preconditioning
    ├── purity.py product-state g-purity and analytic variance
    └── plotting.py shared figure style and PGF/PNG export
dev/              one folder per study, plus the engine script
├── serve.sh          the engine, using ./.fluksio
├── s1-closed-forms/  closed-form g-purity: matchgate, uniform prior, off-diagonal
├── s2-dla-scaling/   variance scaling with the DLA and the input g-purity
├── s3-training/      preconditioned training, latent drift, gradient channels
├── s4-hardness/      non-Gaussian doping and hard floor-free algebras
└── s5-encoding/      re-uploading, encoding weights, fixed-Q acceptance rate
                      each study has its own data/ (CSV) and figures/ (PGF, PNG)
lean/             Lean 4 and Mathlib proofs of the purity statements, see lean/README.md
```

## Getting started

1. Start an engine: Run `dev/serve.sh` in a separate terminal to start the FLuksio engine.
2. Run a study, e.g.
```sh
uv run --no-sync fluksio run s1_closed_forms --sync unflattening --wait
```

To run every study:

```sh
for s in s1_closed_forms s2_dla_scaling s3_training s4_hardness s5_encoding; do
  uv run --no-sync fluksio run $s --sync unflattening --wait
done
```

Experiment results are written as CSV files to `dev/<study>/data/` with the corresponding figures in `dev/<study>/figures/`.

Possible experiments are listed below:

| Study | Experiment | CSV output in `data/` | Figure names in `figures/` |
| --- | --- | --- | --- |
| `s1-closed-forms` | `closedform` | `closedform` | none |
| | `uniform_prior` | `uniform_prior_mean`, `preconditioning_effect` | same names |
| | `offdiag_closedform` | `offdiag_purity`, `purity_regime_contrast`, `offdiag_variance` | first two names |
| `s2-dla-scaling` | `theorem1` | `matchgate_convergence`, `matchgate_scaling` | same names |
| | `bp_contrast` | `dla_regime_contrast` | same name |
| | `input_purity` | `input_purity_scaling` | same name |
| `s3-training` | `precondition_training` | `precondition_training`, `precondition_training_seeds` | `precondition_training` |
| | `latent_drift` | `latent_drift`, `latent_drift_seeds`, `latent_drift_hist` | `latent_drift`, `latent_drift_hist` |
| | `channel_scaling` | `channel_scaling`, `channel_scaling_n` | `channel_scaling` |
| `s4-hardness` | `doping` | `doping_variance`, `doping_variance_fits` | `doping_variance` |
| | `hollow_doping` | `hollow_scan`, `hollow_graphs`, `hollow_variance`, `hollow_sweep` | `hollow_dimension`, `hollow_sweep` |
| `s5-encoding` | `reuploading` | `reuploading_depth` | same name |
| | `encoding_weights` | `encoding_landscape`, `encoding_mean` | same names |
| | `acceptance_rate` | `acceptance_rate` | none |


3. Redraw figures: Render every figure from the existing CSV files, without
an engine:
```sh
uv run --no-sync python -m unflattening.figures
```

To redraw selected figures, append their names:

```sh
uv run --no-sync python -m unflattening.figures offdiag_purity
```

## Toolstack

```
- [qml-essentials](https://github.com/cirKITers/qml-essentials): quantum Fourier models and Lie-algebra utilities
- [jaqsi](https://github.com/cirKITers/jaqsi): simulator in JAX
- JAX: array computation and automatic differentiation
- Fluksio: data pipeline and experiment tracking
- Optax: optimization and training
- NumPy: sampling and numerical analysis
```

