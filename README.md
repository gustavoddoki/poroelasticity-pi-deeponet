# Hybrid PI-MIONet for 1D Biot consolidation

Can a neural operator retain its accuracy on familiar spatial frequencies
and handle a frequency excluded from training? This project compares
physics-informed neural operators with finite-volume Gauss-Seidel solvers
for displacement and pore pressure in the 1D Biot equations.

## Results for E = 10⁸ and K = 10⁻⁵

The [hybrid](src/poroelasticity/neural/hybrid.py) matched the Gaussian
network on all 128 in-band cases. On the 16 pure mode-11 cases, median
pressure error fell from **1.139% with the multiscale network to 0.0553%**
with the hybrid. Training and validation used only modes 1, 3, 5, 7 and 9.

![Pressure errors for the Gaussian, multiscale, integrated Gauss-Seidel, routing-only and hybrid models](results/figures/hybrid_comparison.png)

*Current hybrid experiment (v7). Dots show medians and lines span the
16 cases in each group on a log scale. Errors are relative L2 percentages
at t = 1 on 32 physical cells. The underlying data are in
[the paired evaluation](results/kaggle-v7/paired.json).*

| Method | Pressure, modes 1 + 11 | Pressure, mode 11 | Displacement, modes 1 + 11 | Displacement, mode 11 |
| --- | ---: | ---: | ---: | ---: |
| Gaussian PI-MIONet | 94.423% | 948.980% | 72.178% | 1,036.927% |
| Multiscale PI-MIONet | 0.1283% | 1.1386% | 0.0597% | 0.6492% |
| Integrated Gauss-Seidel | 0.2977% | 2.4655% | 0.2285% | 2.4655% |
| Routing only | 0.0453% | 1.1386% | 0.0339% | 0.6492% |
| **Hybrid with learned correction** | **0.0170%** | **0.0553%** | **0.0041%** | **0.0515%** |

### Biot equations

Let $u$ denote displacement, $p$ pore pressure and $q$ Darcy flux.
The inputs are the body force $U$, the fluid source $P$ and the prescribed
initial profiles $u_0$ and $p_0$.

```math
-Eu_{xx}+p_x=U,\qquad u_{xt}+q_x=P,\qquad q=-Kp_x.
```

With $u_x(0,t)=p(0,t)=0$, the hybrid uses the equivalent mass equation

```math
\frac{p_t}{E}+q_x=H,\qquad
H=P+\frac{1}{E}\int_0^x U_t(s,t)\,ds.
```

The benchmark assumes smooth forcing so that $H$ can be computed from
the prescribed inputs. [Derivation and scaling](TRAINING.md#integrated-mechanics)

### What the hybrid adds

The sensors separate the input into Fourier bands. The frozen Gaussian
network receives the components within the training spectrum. The frozen
multiscale network handles the remaining bands. A new 4,320-parameter
adapter uses its equation residuals to correct the predictions before the
fields are added. Disabling this correction gives the routing-only row.
The correction reduced pressure error in 29 of the 32 cases involving
mode 11. In three mixed cases, routing alone was more accurate.

Across the 160 paired cases the hybrid achieved lower errors in both fields
than integrated Gauss-Seidel on the tested 32-cell, 64-step grid. These
are manufactured problems with smooth, known forcing. The grid of Fourier
features can represent mode 11 at inference, and the earlier test results
were known during design. These comparisons measure transfer within that
basis. They do not establish performance on arbitrary frequencies or
against a grid-converged numerical reference.

### Training and runtime

Only the adapter was trained in this run. The frozen networks were trained
in the two earlier physics-only runs. Each known mode took a turn as a
fallback training example. No positive-time solution labels entered
optimization or checkpoint selection. Trained on an NVIDIA Tesla T4 using
Kaggle, the adapter took **55.6 s** for 30,000 Adam updates and 1,000
L-BFGS iterations, excluding the cost of
training the two parent models. The best physical validation score occurred
at L-BFGS iteration 840.

| Median time per case | Gaussian | Multiscale | Hybrid | Integrated GS |
| --- | ---: | ---: | ---: | ---: |
| Default stiff case | 2.96 ms | 3.07 ms | 3.99 ms | 303.25 ms |
| Mixed modes 1 + 11 | 2.63 ms | 3.14 ms | 5.63 ms | 301.15 ms |

Neural timings come from separate T4 sessions. The compiled CPU solver
advances 64 steps while inference queries the final time. The default
timing uses 30 predictions or three solves. Mixed timings use one warm
call for each of 16 draws. The pure mode-11 comparison ran locally.

[Hybrid training protocol](TRAINING.md#hybrid-pi-mionet) ·
[All paired errors](results/kaggle-v7/paired.json) ·
[Kaggle timings](results/kaggle-v7/realistic.json) ·
[Adapter weights and history](results/kaggle-v7/)

To replay all 160 cases using the three saved checkpoints and regenerate
the figure, use Python 3.12 in an activated virtual environment

```bash
python -m pip install -e ".[dev,neural,plot]"
python experiments/compare_multiscale.py results/kaggle-v5 results/kaggle-v6 results/kaggle-v7
python experiments/plot_hybrid.py
python -m pytest -q
```

To train the hybrid on Kaggle, first run the Gaussian and multiscale jobs
in the training guide under the same account. The builder attaches their outputs as private
kernel inputs.

```bash
python experiments/build_kaggle.py YOUR_USERNAME --hybrid
kaggle kernels push -p runs/kaggle-upload
```

## Research and implementation

- [Hybrid architecture](src/poroelasticity/neural/hybrid.py)
- [Training script](experiments/train_hybrid.py)
- [Evaluation and Gauss-Seidel comparison](experiments/benchmark_realistic.py)
- [Training protocols and earlier benchmarks](TRAINING.md#earlier-benchmark-results)

This project builds on the study [PI-DeepONets for Solving the One-Dimensional Biot’s Consolidation Model](paper/manuscript.tex).

### Original research repositories

- [Poroelasticity-DeepLearning](https://github.com/gustavoddoki/Poroelasticity-DeepLearning) contains the original neural operator implementation used for the undergraduate thesis.
- [Poroelasticity-NumericalMethods](https://github.com/gustavoddoki/Poroelasticity-NumericalMethods) contains the original Gauss-Seidel implementation developed during undergraduate research.

The benchmarks above use the configurations documented in this repository.
