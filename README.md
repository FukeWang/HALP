# HALP: Augmented Lifted Propagation for Long-Range Satellite Orbit Prediction

Reference implementation and reproducibility package for the manuscript

> Decoupling the state growth bound from the prediction horizon in augmented
> lifted propagation for long-range satellite orbit prediction

submitted to *Expert Systems with Applications*.

## What this repository contains

- A lifted linearization of the orbit dynamics in which the norm bound of the
  propagation operator over the whole prediction window is a constant
  independent of the prediction span.
- A structured hidden state that carries the state-dependent correction, with
  its own growth budget.
- A cumulative curriculum over prediction horizons, from 0.5 h to 720 h.
- The training, evaluation and figure-generation scripts used for every table
  and figure in the manuscript.

Only the HALP method is included. The baseline methods (SGDP4, C25-Gen,
C25-Spc, OrbitNet-adapt, NODE-RBF, iTransformer-adapt) are not part of this
repository.

## Layout

```
.
├── paths.py                # central path configuration
├── scdml_data.py           # SCD-ML loader and validation
├── model.py                # model definition
├── run_elift_scdml.py      # main training / evaluation entry point
├── run_elift_timesplit.py  # temporal-extrapolation holdout
├── run_sensitivity.py      # capacity sensitivity sweep
├── agg_*.py                # aggregation over runs
├── emit_latex_tables.py    # regenerates the paper tables
├── make_paper_figures.py   # regenerates the paper figures
├── plot_*.py               # diagnostic plots
├── download_data.py        # fetches SCD-ML from Zenodo
├── REPRO_NOTES.md          # dataset provenance and validation notes
└── data/scd_ml_data/       # SCD-ML dataset (168 MB)
```

## Environment

- Python 3.10+
- PyTorch 2.x (CUDA recommended, CPU works but is slow)
- numpy, pandas, scipy, matplotlib

Tested with PyTorch 2.7.1+cu128 on an NVIDIA RTX PRO 6000 (96 GB).

```bash
conda create -n halp python=3.11 -y
conda activate halp
pip install torch numpy pandas scipy matplotlib
```

## Data

`data/scd_ml_data/` holds the four files of the SCD-ML dataset
(Zenodo record [12804622](https://doi.org/10.5281/zenodo.12804622),
Calderón et al., *Expert Systems with Applications* 281 (2025) 127453),
released under CC BY 4.0. The files carry no filename extension and are
comma-separated text. Do not rename them; the loader expects the exact names.

The copy here is provided for convenience. To fetch a fresh copy from Zenodo
instead:

```bash
python download_data.py            # writes to data/scd_ml_data/
```

Checksums of the four files are verified by the script and listed in its
header. Expected sample count after loading: 35,999.

```bash
python -c "from scdml_data import load_dataset; d = load_dataset(); print(len(d['H']))"
```

## Reproducing the main results

The main table averages ten repeated runs over seeds 667–676, each on a random
50/50 train-test split.

```bash
# one seed, full protocol (9 cumulative stages of 30 epochs + 1 final stage of 100)
python run_elift_scdml.py --seeds 667 --epochs 370 --final-epochs 100 --batch 32 \
    --lr 3e-4 --final-lr 3e-5 --curriculum --d-lift 32 --hid-p 8 --hidden 128 \
    --norm-mode step --h0-mode net --coef-mode frozen --device cuda

# all ten seeds
python run_elift_scdml.py --seeds 667-676 --epochs 370 --final-epochs 100 --batch 32 \
    --lr 3e-4 --final-lr 3e-5 --curriculum --d-lift 32 --hid-p 8 --hidden 128 \
    --norm-mode step --h0-mode net --coef-mode frozen --device cuda
```

A full 370-epoch run takes roughly 4 hours on the GPU above. Output goes to
one directory per run under `runs/`.

Aggregate into the paper's tables:

```bash
python agg_ablation.py
python agg_hidden_state.py
python agg_sensitivity.py
python emit_latex_tables.py
```

## Verified reproduction of seed 667

Seed 667 was re-run end-to-end from a clean clone on an RTX PRO 6000
Blackwell (96 GB) with torch 2.13.0+cu130, using the exact command above.
Training completed in about 4 hours; the final stage reached a training-set
MAE of 7.36e-4, against 7.03e-4 in the original run (a 4.7% difference).

| Horizon | Paper (km) | This run (km) | Deviation |
|--------:|-----------:|--------------:|----------:|
| 0.5 h   | 27.89 | 22.09 | -21% |
| 1 h     | 28.07 | 20.43 | -27% |
| 2 h     | 26.29 | 22.07 | -16% |
| 5 h     | 35.68 | 33.51 |  -6% |
| 10 h    | 25.35 | 25.68 |  +1% |
| 24 h    | 26.16 | 25.00 |  -4% |
| 48 h    | 26.91 | 29.50 | +10% |
| 120 h   | 34.33 | 42.75 | +25% |
| 240 h   | 35.47 | 52.41 | +48% |
| 720 h   | 44.05 | 44.25 |   0% |

The cross-horizon mean is 31.7 km here against 28.4 km in the paper, so the
two runs agree in magnitude but not to the last digit. Two points deserve
emphasis. First, the environment matters: the same code, seed and
hyperparameters run under torch 2.7.1 produced a final-stage training MAE of
2.37e-3 and a 0.5 h error of 78 km, so a much older stack will not reproduce
these numbers. Second, a single seed is not the paper's ten-seed average, and
the 120 h and 240 h entries differ most; a multi-seed sweep is the honest way
to bound the spread.

## Reproducing the temporal-extrapolation results

```bash
python run_elift_timesplit.py --seeds 667-671 --device cuda
```

Trains on the earliest 80% of epochs, leaves a 720 h gap, and tests on the
remaining epochs. Checkpoints are selected on the gap-region validation set.

## Ablation variants

| Variant | Flag |
|---|---|
| Complete HALP | defaults |
| No hidden-state augmentation | `--hid-p 0` |
| Constant hidden-state initial value | `--h0-mode const` |
| No cumulative curriculum | omit `--curriculum` |
| Identity encoder–decoder | `--lift-mode identity --d-lift 6` |
| No horizon normalization | `--norm-mode fixed` |

```bash
python run_elift_scdml.py --seeds 667-676 --epochs 370 --final-epochs 100 --batch 32 \
    --lr 3e-4 --final-lr 3e-5 --curriculum --hid-p 0 --device cuda
```

## Capacity sweep

```bash
python run_sensitivity.py --device cuda
```

Sweeps hidden width h ∈ {32, 64, 128, 256}, hidden-state dimension p ∈ {2, 4, 8, 16}
and lifted dimension d ∈ {8, 16, 32, 64}, one factor at a time.

## Key hyperparameters

| Setting | Value |
|---|---|
| Lifted dimension d | 32 |
| Hidden-state dimension p | 8 |
| Mapping network width | 128 (two hidden layers, GELU) |
| Recursion steps S | 720 |
| Step length Δ | (t1 − t0)/S, in seconds |
| Growth budget R_tot | 0.128 |
| Growth budget R_hid | 0.064 |
| Skew-symmetric amplitude κ | 3ω₀, ω₀ ≈ 1.55e-4 rad/s |
| Decay floor λ_fl | 1e-3 |
| Learning rate | 3e-4 per stage, 3e-5 final, cosine decay |
| Optimizer | Adam, reset at each stage |
| Batch size | 32 |
| Gradient clipping | global norm 1.0 |
| Checkpoint selection | lowest training-set MAE of the 6-D normalized endpoint state |

## Determinism notes

- The split uses `np.random.RandomState(seed).permutation`, identical to the
  protocol in the manuscript.
- Normalization statistics (median / IQR) are computed on training anchors only
  and applied unchanged to the test set.
- GPU kernels are not bit-exact across hardware and driver versions, so reruns
  may differ in the last digits. Means and standard deviations across ten seeds
  are stable to well within the differences discussed in the paper.
- 385 samples have a zero time difference (Δt = 0) in the nominal 0.5 h group.
  The implementation clamps the Δ denominator at 1.0 s so these reduce to
  identity propagation rather than dividing by zero.

## Citation

If you use this code, please cite the manuscript above and the SCD-ML dataset:

```bibtex
@article{calderon2025,
  title   = {Refining satellite trajectories with celestial body features using neural networks},
  author  = {Calder{\'o}n, J. and Ayala, D. and Ayala, R. and Valencia-Cabrera, L. and Hern{\'a}ndez, I. and Ruiz, D.},
  journal = {Expert Systems with Applications},
  volume  = {281},
  pages   = {127453},
  year    = {2025},
  doi     = {10.1016/j.eswa.2025.127453}
}
```

## Licence

Code released for research use. The SCD-ML dataset is redistributed under
CC BY 4.0, its original licence.
