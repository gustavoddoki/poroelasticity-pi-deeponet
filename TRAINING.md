# Neural Training Guide

The neural model is a physics-informed multi-input operator network (MIONet):
four branch encoders process `U`, `P`, `u0`, and `p0`, while a trunk encoder
processes `(x, t)`. Separate operator heads predict displacement, pressure,
and the normalized Darcy flux.

## Hybrid PI-MIONet

The [hybrid](src/poroelasticity/neural/hybrid.py) combines the frozen
Gaussian (v5) and multiscale (v6) checkpoints with a new residual adapter.
It uses linear superposition of the integrated Biot equations for constant
coefficients and homogeneous boundary conditions. It is specific to the
stiff benchmark and the same sensor layout.

### Routing

Project the two initial profiles and both source grids onto the
boundary-compatible discrete Fourier basis. The scaled input norm threshold
is the same as in v6. Reconstruct the part supported on indices 1, 3, 5, 7
and 9 and send it to v5. If all active bands are known, pass the original
input through unchanged. An empty band contributes zero. The shared v6
network processes each remaining active band separately. Add the resulting
displacement, pressure and flux fields. The split is fixed by the training
spectrum and sensor values. It uses no family names or test labels.

### Physics-only adapter

For each fallback band take the three dimensionless v6 equation residuals
at the 11 sensor times. Concatenate those 33 values with a copy multiplied
by 1/m². Two bias-free linear layers (66 → 48 → 24) map this vector to
eight shifted Chebyshev coefficients per field. Add the corrections to
the three temporal amplitudes before Fourier reconstruction. This preserves
the boundary conditions and leaves a zero-residual prediction unchanged.
The feature calculation needs a time derivative of the frozen predictor,
computed by forward-mode automatic differentiation.

The [training script](experiments/train_hybrid.py) treats each active
training band in turn as if it were outside the Gaussian expert's range.
The other bands are orthogonal in the projected PDE, so their frozen
contribution has no effect on the adapter gradient. Only the adapter's
4,320 parameters are updated. Neither parent is retrained. Inputs and
validation use the same seeds, mode whitelist and families as v6.
Only modes 1, 3, 5, 7 and 9 enter these steps. The validation objective
measures corrected fallback predictions on known bands, not a hybrid
score on the held-out cases.

Training minimizes the same three projected PDE residuals and two
initial-condition errors as v6. The optimizer scales the loss by 10⁶ for
numerical conditioning. The validation log records unscaled values.
Adam uses batches of 256 active pairs, followed by full-batch L-BFGS.
Checkpoint selection includes the zero-correction initialization.

For local training, keep both parent folders under `results/`. To run
the Kaggle job, the account must have the original private Gaussian and
multiscale kernel outputs available as input sources. The builder attaches
both outputs and copies the weights and the v5 transforms. Score files
from prior evaluations do not enter optimization.

```bash
python experiments/train_hybrid.py runs/hybrid --require-gpu
python experiments/benchmark_realistic.py runs/hybrid
python experiments/compare_multiscale.py results/kaggle-v5 results/kaggle-v6 runs/hybrid
```

The paired replay also disables the adapter while leaving routing intact.
This separates the contribution of the new training from the effect of
splitting the inputs. The 144 earlier cases and 16 pure mode-11 cases
were known during design. They measure performance on a repeated benchmark.

## Multiscale PI-MIONet with adaptive Fourier features

This [architecture](src/poroelasticity/neural/multiscale.py) uses the same
stiff material, integrated equations, four inputs, 11 spatial sensors and
11 sensor times as the Gaussian experiment. The Keras branch encoders,
product fusion and linear skip share one set of weights across scales.
It uses an explicit spectral representation aligned with the boundary
conditions. It is a stronger prior than the previous polynomial trunk.

### Adaptation and holdout

For X = x/L and odd m, let k = mπ/2. The mixed conditions admit cos(kX)
for displacement and flux and sin(kX) for pressure. Weighted discrete
cosine and sine projections use half weight at the endpoints. At inference,
11 equally spaced spatial sensors resolve ten odd indices from 1 to 19.
The model keeps a scale if its input norm exceeds 10⁻⁸ times the strongest
scale of that case. No frequency labels are passed to the predictor.

The [training code](experiments/train_multiscale.py) constructs only the
five projections for m = 1, 3, 5, 7, 9. Neither the training functions nor
validation functions contain mode 11. Checkpoint selection uses validation
physics residuals alone. The inference grid includes the eleventh mode by
construction. This tests transfer of a learned scale response to a new
index within a known Fourier family. It does not test discovery of an
unknown basis. Modes above the sensor bandwidth can alias.

Within each active band, the branch inputs are two initial amplitudes and
two dimensionless forcing traces divided by k². A shared 24-unit tanh
encoder per input feeds a four-way product. The skip supplies the same
inputs and their products with r = 1/m². The projection learns coefficients
for eight shifted Chebyshev functions and two sine/cosine pairs in time.
The spatial gains exp(gᵢ r) are learned separately for displacement,
pressure and flux. Both temporal frequencies are trainable, starting at
one and two cycles. Spatial indices follow the boundary conditions and
remain discrete. The active set depends on the observed sensors.

### Physical loss and replay

Write the dimensionless fields of each band as a cos(kX), b sin(kX)
and −k z cos(kX), with S = t/T. If F and G are the projected dimensionless
body force and integrated mass source, the scaled residuals are

```math
a+\frac{L}{Ek}b-\frac{F}{k^2},\quad
\frac{L^2}{EKT k^2}\frac{db}{dS}+z-\frac{G}{k^2},\quad b-z.
```

The mean loss also includes the two initial-condition errors. All five
terms receive equal weight. Spatial derivatives are exact in this basis.
Forward-mode automatic differentiation evaluates the pressure time
derivative. The source traces at 25 training times and 37 validation
times enter the loss. The network sees only the original 11 sensor times.
No target fields at positive time enter training or model selection.

Adam samples 128 active function/scale pairs at a time. L-BFGS uses all
active training pairs. Validation uses 128 separate functions. Physical
MSE values across architectures have different normalizations and should
not be used to rank the models. Compare physical field errors instead.

```bash
python experiments/train_multiscale.py runs/multiscale --require-gpu
python experiments/benchmark_realistic.py runs/multiscale
python experiments/compare_multiscale.py results/kaggle-v5 runs/multiscale
```

The comparison repeats the earlier 144 cases and checks saved Kaggle
scores against both checkpoints locally. A separate local group uses
16 pure mode-11 draws with seed 291013. The earlier mixed mode-11
benchmark was known during architecture design. The pure-mode group
checks transfer without a low-frequency component.

## Spatial generalization with Gaussian fields

The [Gaussian run](src/poroelasticity/gaussian.py) keeps the integrated
equations, four inputs, hard mixed boundary constraints and material
coefficients described below. It expands the training spectrum to spatial
indices 1, 3, 5, 7 and 9. The fifth mode is a coverage test in this run.
Only the eleventh mode is absent from the training spectrum among the
spatial indices tested. None of the test draws enter checkpoint selection.

For each field, draw independent standard normal coefficients Z for the
following finite series, with X = x/L and S = t/T.

```math
v(X,S)=\sum_{m\in\{1,3,5,7,9\}}\sum_{j=0}^7
\frac{Z_{mj}\,\phi_m(X)\,T_j(2S-1)}
{(1+(m/s)^2)(1+j)^{3/2}}.
```

Here T denotes Chebyshev polynomials. The spatial functions are
cos(mπX/2) for displacement and sin(mπX/2) for pressure. Applying the
linear PDEs generates correlated Gaussian sources. This is a finite,
boundary-compatible Gaussian process. Its covariance is the sum of the
outer products of the scaled basis functions. The simulator supplies the
initial data and forcing sensors. Interior solution labels are excluded.

The 4,096 training functions cycle through the three previous training
families, five-mode exponential mixtures and Gaussian draws at scales
s = 1 and 2. Evaluation includes s = 5, which puts relatively more energy
at high spatial frequencies within the same band. The unseen-mode family
combines modes 1 and 11. The amplitude of the second mode has a random sign.
The 11 spatial sensors can represent these frequencies. The training data
do not determine the response in the missing direction.

### Optimization and replay

The trunk uses 20 spatial features per temporal polynomial, up from eight.
The two spatial Fourier terms use 8π and 10π in normalized coordinates.
Half of the 1,024 candidate spatial coordinates use a cosine transform to
increase coverage near the boundaries. Adam uses 64 functions per update.
L-BFGS uses all 4,096 functions. With A the QR-conditioned stacked physical
operator, AᵀA = 1024 I. For a row of model coefficients c and physical
right-hand sides y, the L-BFGS objective is proportional to
‖c − yA/1024‖². It differs from the full residual loss only by a constant
after normalization. Validation always evaluates the full physical residuals.

```bash
python experiments/train_constrained.py runs/spatial --gaussian --require-gpu
python experiments/benchmark_realistic.py runs/spatial
python experiments/compare_spatial.py results/kaggle-v4 runs/spatial
```

The [paired comparison](experiments/compare_spatial.py) replays both
checkpoints in float64. It checks local errors against the stored Kaggle
metrics for all overlapping cases. The first 80 cases reuse the prior
benchmark seed and draw order. Four more groups add 64 fresh cases.
Only final-time relative L2 errors on physical cells are compared.
The combined changes to training, input distribution and trunk capacity
do not isolate the effect of the Gaussian samples alone.

## Stiff material and multiple forcing families

The realistic run uses the constrained architecture below with E = 10⁸,
K = 10⁻⁵, L = 0.5 and T = 1. These are manufactured benchmarks with stiff
material coefficients. There are no experimental observations.

### Integrated mechanics

Integrating equilibrium from the left boundary, where both pressure and
displacement gradient vanish, gives

```math
E u_x = p - \int_0^x U(s,t)\,ds,\qquad
\frac{p_t}{E}+q_x = H,\qquad
H=P+\frac{1}{E}\int_0^x U_t(s,t)\,ds.
```

The second equation follows by differentiating the first in time and
substituting in mass balance. It avoids extracting small pressure changes
from a learned displacement derivative. This requires smooth forcing and
access to its time derivative and spatial integral. The experiment evaluates
the integral from known forcing coefficients in float64. Cancellation in H
can amplify input noise. Sparse noisy measurements would require a separate
study. No interior solution or final-time labels enter training or selection.

The four inputs are u0, p0, U and H. Both field scales are 1 and the flux
scale is K/L. In X = x/L and S = t/T the three residuals are

```math
-u_{XX} + (L/E)p_X - UL^2/E,\quad
\frac{L^2}{EKT}p_S + q_X - HL^2/K,\quad q + p_X.
```

The two initial-condition losses, mixed boundary constraints, adaptive
sampling and optimizer schedule follow the constrained experiment.
The validation set uses fresh draws of training families only.

### Forcing and evaluation

The [generator](src/poroelasticity/realistic.py) constructs consistent U and P
by applying the original PDEs to smooth manufactured fields. Each spatial
index m uses cos(mπX/2) for displacement and sin(mπX/2) for pressure.
The network receives sensors, never the mode indices or decay rates.

| Family | Indices | Time dependence | Used for fitting |
| --- | --- | --- | --- |
| Decay | 1 | Exponential decay | Yes |
| Mixture | 1, 3 | Independent exponential decays | Yes |
| Polynomial | 1, 3 | Random Chebyshev polynomials up to degree 7 | Yes |
| Oscillatory | 1, 3 | Offset sinusoids, angular frequencies 2–5 | No |
| Higher mode | 1, 5 | Independent exponential decays | No |

A pilot on exponential inputs motivated the polynomial augmentation after
poor extrapolation to oscillatory forcing. The last two families were used
as development diagnostics. They remain absent from the fitting and
checkpoint-selection pools. Final evaluation uses fresh draws (seed 83537).

The [benchmark](experiments/benchmark_realistic.py) evaluates 16 draws per
family plus one default unit-amplitude, unit-decay case. It computes
100 times the L2 norm of each error vector divided by the corresponding
reference norm on the 32 physical cell centers at t = 1. This avoids
pointwise division near zeros. Each family reports the median across draws.
Each draw is timed once per method after warmup. The default case uses
30 neural calls and three solves per numerical formulation.

Both CPU implementations use Numba and 64 implicit Euler steps. The
original uses the repository's stabilized coupled Gauss-Seidel sweep.
The integrated variant first solves the pressure diffusion equation from
H, then updates mechanics using that pressure. Both require the maximum
update of each field divided by max(1, field infinity norm) to fall below
1e-11 per step. This stricter two-field stopping rule replaces the original
combined residual criterion. A small iteration update cannot eliminate
truncation error. Timings include source preparation and exclude compilation.

```bash
python experiments/train_constrained.py runs/stiff --realistic --require-gpu
python experiments/benchmark_realistic.py runs/stiff
```

## Boundary-constrained PI-MIONet

The [constrained architecture](src/poroelasticity/neural/constrained.py) is a
new PI-MIONet variant trained from scratch. It preserves four separately
encoded inputs, multiplicative fusion, coordinate-dependent trunk projection
and the mixed equations. The old weights are incompatible. The encoders
are now single 32-unit tanh layers. A linear skip adds whitened sensor
features to the product by concatenation. The whitening transform is fitted
only on training inputs. Source sensors use an 11 by 11 subset of the
original 51 by 101 grid and initial conditions use 11 spatial sensors.

For reference displacement 1, write X = x/L, S = t/T, pressure scale
E/L and flux scale KE/L². With dimensionless fields and sources, minimize

```math
-u_{XX}+p_X-UL^2/E,\quad u_{XS}+(KET/L^2)q_X-PLT,\quad q+p_X,
```

plus the two initial-condition errors. The benchmark uses the default
material only. Factors (1−X²), X and (1−X) enforce u(1,S) = 0,
p(0,S) = 0 and q(1,S) = 0. All displacement features have zero derivative
at the left boundary. The flux constraint uses the mixed formulation.

The trunk uses Chebyshev products and Fourier features followed by a
learned linear map. TensorFlow forward-mode automatic differentiation
computes the spatial and mixed derivatives of the features. Because the
projection is linear and the branch inputs are fixed for a function, the
derivative matrices can be reused. QR preconditions the stacked residual
matrix. No spatial eigenmode of the manufactured solution is prescribed.

The [training script](experiments/train_constrained.py) uses float64 and
4,096 functions with 1,024 shared candidate points. Each Adam update samples
16 functions and 32 points. Every 500 updates it ranks candidate points by
weighted squared residuals on 64 functions and updates loss weights using
smoothed, clipped inverse gradient norms. Eight points per subsequent batch
come from the highest-scoring 128, the other 24 from the full pool.
The initial restricted pool is the first 128 random candidates.

Adam uses cosine decay from 0.001 to 1e-7. L-BFGS starts from the best Adam
checkpoint and uses equal weights, the first 512 training functions and
all 1,024 points. SciPy runs the optimizer on CPU with TensorFlow objective
and gradient evaluation on GPU in Kaggle. Across both stages the lowest
unweighted residual MSE on 128 independent functions and 256 points selects
the saved weights. Only initial and forcing data enter optimization and
selection. Analytical field errors are computed after training.

```bash
python experiments/train_constrained.py runs/constrained --require-gpu
python experiments/benchmark.py runs/constrained
python experiments/compare_models.py runs/kaggle-v1/full results/kaggle-v2 runs/constrained
```

The paired comparison requires all three trained checkpoints. It uses the
same 256 cases as the modal comparison, so this is a repeat evaluation
on a known benchmark family. The Adam and L-BFGS validation histories
allow a comparison of training stages. No individual improvement can be
attributed to one architecture change from these combined runs.

## Single-mode pressure experiment

The [modal model](src/poroelasticity/neural/modal.py) is a separate reduced
operator for the default material. In this family every input has just one
spatial frequency, `w = pi/(2L)`. Use `u = a(t) cos(wx)` and
`p = b(t) sin(wx)`. The initial amplitudes come from the endpoint sensors
`u0(0)` and `p0(L)`. The source amplitudes are `F(t) = U(0,t)` and
`G(t) = P(L,t)`. Substituting the basis into the PDE yields two residuals.

```math
r_1=Ew^2 a+w b-F,\qquad r_2=-w a'+K w^2 b-G.
```

Darcy flux follows from the pressure derivative. The spatial basis enforces
the boundary conditions, and subtracting each shifted Legendre polynomial's
initial value enforces both initial conditions. The model learns 16 temporal
coefficients using two bias-free linear dense layers. Their composition is a
linear map, matching superposition. The exponential time dependence and decay
parameters are never given to the model.

Input whitening uses a truncated SVD of training sensors. A QR factorization
of the residual matrix conditions the temporal basis. The optimizer updates
only the dense weights. Training minimizes the squared residuals scaled by
`w²` at 101 times, with 16 functions sampled per update from a fixed pool of
8,192. Every 100 updates the model is evaluated on 512 other functions.
The lowest validation residual MSE selects the saved checkpoint. The optimizer
uses SGD with cosine decay from 0.02 to 0.00002.

```bash
python experiments/train_modal.py runs/modal --epochs 100000 --require-gpu
python experiments/benchmark.py runs/modal --modal
python experiments/compare_models.py runs/kaggle-v1/full runs/modal
```

The last command needs the original PI-MIONet weights in the first directory.
It evaluates 256 fresh parameter draws with seed 420001. Each draw uses 32
final cell centers and a common set of 64 random space-time points. The
default benchmark is scored separately. Errors are computed per function
before aggregating. This test does not cover higher spatial modes. The
endpoint sensors alone would miss important information for general inputs.

## Reproducible Smoke Test

Install the optional neural dependencies and run a small experiment:

```bash
pip install -e ".[dev,neural]"
python experiments/train_pi_deeponet.py \
  --epochs 10 \
  --num-functions 4 \
  --points-per-function 4 \
  --validation-functions 8 \
  --validation-points 16 \
  --checkpoint-every 5 \
  --output-dir runs/smoke
```

The output directory contains the complete configuration, metrics, best
weights, and resumable TensorFlow checkpoints. Resume an interrupted run with:

```bash
python experiments/train_pi_deeponet.py \
  --epochs 100000 \
  --output-dir runs/hypothetical \
  --resume
```

## Experiment Configurations

Hypothetical material parameters:

```bash
python experiments/train_pi_deeponet.py \
  --epochs 100000 \
  --num-functions 16 \
  --points-per-function 16 \
  --elastic-modulus 1 \
  --hydraulic-conductivity 1 \
  --output-dir runs/hypothetical
```

Realistic material parameters use the physics-only mixed Darcy formulation:

```bash
python experiments/train_pi_deeponet.py \
  --epochs 100000 \
  --num-functions 16 \
  --points-per-function 16 \
  --validation-functions 32 \
  --validation-points 64 \
  --elastic-modulus 1e8 \
  --hydraulic-conductivity 1e-5 \
  --displacement-data-weight 0 \
  --pressure-data-weight 0 \
  --joint-warmup-epochs 100000 \
  --displacement-steps 1 \
  --pressure-steps 1 \
  --dtype float32 \
  --validate-every 100 \
  --log-every 10 \
  --output-dir runs/realistic-mixed-physics-only
```

Define the Darcy flux as `q = -K p_x`. The original mass equation is then
represented by the equivalent first-order system

```text
u_xt + q_x - P = 0
q + K p_x = 0
```

The network predicts the normalized flux `q_hat = q / q_c`, with
`q_c = K p_c / L` and `p_c` obtained from the RMS initial-pressure branch.
Dividing Darcy's identity by `q_c` gives an order-one pressure gradient without
dividing the mass residual or any displacement error by `K`. The impermeable
right boundary is imposed as `q_hat(L,t) = 0`.

The loss contains only momentum balance, mass balance, Darcy's identity,
boundary conditions, and initial conditions when both data weights are zero.
Analytical `u`, `p`, and `q` values are used only for validation metrics and
checkpoint selection, never as optimization targets in this configuration.

Two-output checkpoints are incompatible with this three-output model. Start a
new run directory. `--initial-weights` may only reference weights produced by
the mixed model; `--initial-weights` and `--resume` are mutually exclusive.

An attempted auxiliary residual that divided the mass equation by `K` was
removed after it amplified early displacement error and caused pressure
divergence. Alternating displacement and pressure updates also failed to
improve pressure identifiability. Both are retained only as negative ablations.

The trainer stores two weight files. `best.weights.h5` minimizes the mean
relative validation error across displacement and pressure.
`best.objective.weights.h5` minimizes the validation training objective. Keeping
both makes disagreement between physical residuals and field accuracy visible.

Start with `float32`, which is substantially faster on common free GPUs. The
mixed residual removes the second pressure derivative and normalizes the Darcy
identity; compare `float64` as a precision ablation rather than a requirement.

## Free GPU Runtimes

Lightning AI and Modal both provide recurring free compute credits. Free
runtimes can be interrupted, so use short checkpoint intervals and preserve the
entire run directory in persistent storage. Google Colab is suitable for smoke
tests but its free GPU availability and runtime duration are not guaranteed.

## Scientific Scope

The manufactured source terms and initial conditions are generated from the
same six random parameters. Consequently, this experiment evaluates
generalization within that parametric family; it does not establish
generalization to arbitrary source functions.

For `E=1e8` and `K=1e-5`, pressure has weak influence on the physics residuals.
An observed 100,000-epoch pure-physics run reduced validation loss below
`4e-4` while pressure relative error remained above `70%`. This is an
identifiability and scaling failure: a small residual is not evidence of an
accurate pressure field in this regime.

Use `--displacement-data-weight` and `--pressure-data-weight` to add separately
reported manufactured-solution supervision. The legacy `--data-weight` option
sets both to the same value. Any nonzero value means the experiment is hybrid,
not physics-only.

Mixed runs must report all three residuals, both learning rates, precision,
flux normalization, random seed, and relative validation errors for `u`, `p`,
and `q`.

# Earlier benchmark results

## Multiscale PI-MIONet on Kaggle (E = 10⁸, K = 10⁻⁵)

**With mode 11 excluded from training and validation, median pressure
error fell from 94.42% to 0.1283%** on the 16 mixed mode-1 and mode-11
cases. Integrated Gauss-Seidel reached 0.2977% on the same grid.
The previous Gaussian PI-MIONet remained more accurate on all eight
in-band families by median pressure error.

![Median pressure errors, with both mode-11 tests shaded](results/figures/multiscale_comparison.png)

The table reports median relative L2 errors at t = 1 on 32 physical cell
centers. Each row summarizes 16 cases. The mixed test repeats the previous
Kaggle benchmark. The independent pure-mode check ran locally with both
saved checkpoints and the same integrated CPU solver (64 time steps).

| Test | Field | Gaussian PI-MIONet | Multiscale PI-MIONet | Integrated Gauss-Seidel |
| --- | --- | ---: | ---: | ---: |
| Modes 1 and 11 | Pressure | 94.423% | 0.1283% | 0.2977% |
| Modes 1 and 11 | Displacement | 72.178% | 0.0597% | 0.2285% |
| Mode 11 alone | Pressure | 948.980% | 1.1386% | 2.4655% |
| Mode 11 alone | Displacement | 1,036.927% | 0.6492% | 2.4655% |
| Modes 1 and 5 | Pressure | 0.000886% | 0.0982% | 0.0844% |
| Rough Gaussian fields | Pressure | 0.002528% | 0.7083% | 0.3829% |

For pressure, the multiscale model beat the previous network in all
32 mode-11 cases and integrated Gauss-Seidel in 30 of 32. The higher
error on mode 11 alone shows why testing mixtures alone can be misleading.

### What the network learned

The [multiscale model](src/poroelasticity/neural/multiscale.py) shares four
branch encoders across spatial scales. Training used only indices 1, 3, 5,
7 and 9. The sensors select active Fourier bands at inference. Spatial
gains and two temporal frequencies are trainable. The spatial basis is
fixed by the boundary conditions and sensor grid, which **can represent
mode 11 at inference**. This evaluates transfer to an unseen index in a
known basis. The model receives no mode labels at inference.

Training on a Tesla T4 took **6 min 9 s** for 100,000 Adam updates and
1,000 L-BFGS iterations. The last L-BFGS checkpoint had the lowest physics
validation loss. Both optimization and selection used the integrated
Biot equations, prescribed initial conditions and forcing only.
On the default stiff case the median was 3.07 ms for GPU inference and
299.36 ms for the integrated CPU solve after warmup. The network queries
the final time directly. Timings exclude training and compilation.

[Protocol and equations](#multiscale-pi-mionet-with-adaptive-fourier-features) ·
[Paired scores](results/kaggle-v6/paired.json) ·
[Kaggle measurements](results/kaggle-v6/realistic.json) ·
[Weights and training history](results/kaggle-v6/)

With the neural and plot dependencies installed, replay the 144 original
cases and 16 additional pure-mode cases locally.

```bash
python experiments/compare_multiscale.py results/kaggle-v5 results/kaggle-v6
python experiments/plot_spatial.py --multiscale
```

To repeat the private Kaggle GPU run with an authenticated CLI, use

```bash
python experiments/build_kaggle.py YOUR_USERNAME --multiscale
kaggle kernels push -p runs/kaggle-upload
```

## Previous Gaussian benchmark (E = 10⁸, K = 10⁻⁵)

**Pressure error fell from 33.98% to 0.000886% on the same 16 cases
combining modes 1 and 5.** The expanded PI-MIONet trained with Gaussian
random fields and spatial indices 1, 3, 5, 7 and 9. Mode 5 is now covered
by training. To test extrapolation, we reserved mode 11.

![Pressure errors across spatial families, with unseen mode 11 shaded](results/figures/spatial_comparison.png)

Median relative L2 pressure error at t = 1, with 16 draws per row and
32 physical cell centers per draw. The CPU reference uses the integrated
equations and 64 implicit time steps.

| Source family | Previous PI-MIONet | Expanded PI-MIONet | Integrated Gauss-Seidel |
| --- | ---: | ---: | ---: |
| Modes 1 and 5 | 33.98% | 0.000886% | 0.08440% |
| Five-mode decay | 207.42% | 0.003189% | 0.45280% |
| Smooth Gaussian fields, s = 1 | 17.32% | 0.000212% | 0.08502% |
| Rougher Gaussian fields, s = 5 | 120.83% | 0.002528% | 0.38294% |
| Modes 1 and 11 | 117.41% | 94.42% | 0.29773% |

Across all 144 paired cases, the expanded model reduced pressure error
in 139 and displacement error in 143 relative to the previous network.
It beat integrated Gauss-Seidel on both fields in all 128 cases within
the training frequency band. **Gauss-Seidel won all 16 cases containing
mode 11.** Its median displacement error there was 0.228%, versus 72.18%
for the expanded network. Use the numerical solver when input frequencies
fall outside the validated band.

The Gaussian training scales were s = 1 and 2. The held-out scale s = 5
increases the variance of high-frequency components within the same band.
The test shows transfer to a different covariance. It also shows that
this transfer does not extend to arbitrary spatial frequencies.

### Training and runtime

Training and checkpoint selection used physical residuals, prescribed
initial conditions and forcing only. The new run also widened the trunk
and changed batch size and refinement, so several changes contributed to
the result. The Tesla T4 run took **5 min 24 s** for 100,000 Adam steps
and 1,000 L-BFGS iterations. Validation residual MSE reached 2.49 × 10⁻¹¹.

On the default stiff case, median inference was **2.96 ms** on GPU versus
**288.52 ms** for the compiled integrated CPU solver. The broader network
traded some accuracy on this one case for coverage. Pressure error rose
from 0.000149% to 0.000390%. The timing protocol in this section applies to both runs.

[Protocol and covariance](#spatial-generalization-with-gaussian-fields) ·
[Paired errors](results/kaggle-v5/paired.json) ·
[Kaggle measurements](results/kaggle-v5/realistic.json) ·
[Weights, transforms and history](results/kaggle-v5/)

To replay both checkpoints and regenerate the figure with the neural and
plot dependencies installed, run

```bash
python experiments/compare_spatial.py results/kaggle-v4 results/kaggle-v5
python experiments/plot_spatial.py
```

To submit the expanded training run with an authenticated Kaggle CLI, run

```bash
python experiments/build_kaggle.py YOUR_USERNAME --gaussian
kaggle kernels push -p runs/kaggle-upload
```

## Previous stiff-material benchmark (E = 10⁸, K = 10⁻⁵)

**The network handled new time dependence but missed a new spatial mode.**
Across 16 oscillatory cases outside the training families, the median
relative pressure error was 0.00116%. When the fifth spatial mode appeared
instead of the third, it rose to 33.98%, reaching 174.88% in the worst case.
Integrated Gauss-Seidel was more reliable on that family.

These are manufactured sources at realistic material coefficients. All
errors below are relative L2 percentages at t = 1 on 32 physical cell
centers. Each family has 16 fresh draws. The first three families were used
for fitting. The last two were development diagnostics, excluded from
training and checkpoint selection.

| Source family | PI-MIONet u | Integrated GS u | PI-MIONet p | Integrated GS p | Original GS p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exponential decay | 0.000700% | 0.02008% | 0.000924% | 0.02016% | 26,226% |
| Two exponential modes | 0.002996% | 0.02946% | 0.002659% | 0.02395% | 35,951% |
| Polynomial in time | 0.001054% | 0.02319% | 0.000631% | 0.03124% | 4,672,454% |
| Oscillatory in time | 0.001995% | 0.02832% | 0.001158% | 0.02792% | 84,410% |
| Higher spatial mode | 31.90% | 0.07244% | 33.98% | 0.08440% | 41,228% |

### Default stiff case and timing

| Method | Relative L2 displacement | Relative L2 pressure | Median time |
| --- | ---: | ---: | ---: |
| Constrained PI-MIONet, Tesla T4 | 0.000040% | 0.000149% | 2.62 ms |
| Integrated Gauss-Seidel, CPU | 0.02008% | 0.02016% | 271.59 ms |
| Original coupled GS sweep, CPU | 0.02016% | 24,361% | 817.78 ms |

The default case uses one spatial mode, unit amplitudes and unit decay rates.
The network queries the final profile in one call. Both CPU solvers take 64
implicit steps. Times include input preparation after warmup (30 predictions
or three solves). The numerical sweeps use Numba here, so timings differ
from the pure Python implementation in the E = K = 1 experiment.

### Why the formulations differ

At these scales the original mass balance subtracts large contributions
to recover a small flow signal. Iterative convergence does not guarantee
accurate pressure. In a [local refinement study](results/kaggle-v4/local_refinement.json),
increasing the time steps from 64 to 256 at 32 cells reduced the original
pressure error from 24,361% to 5,586%. Integrated GS stayed near 0.020%.

The network and integrated GS use an equivalent pressure equation obtained
by integrating mechanical equilibrium. Both require the time derivative
and spatial integral of the smooth body force. The original sweep uses
the raw sources. This distinction matters for noisy or sparse data.
The [derivation and protocol](#stiff-material-and-multiple-forcing-families)
explain the extra information and the two-field convergence test.

Training took **5 min 4 s** on Kaggle, including validation and checkpointing.
The model used 100,000 Adam steps and reached the 1,000-iteration L-BFGS
limit. The last L-BFGS checkpoint minimized physical validation MSE
(4.13 × 10⁻⁹). Only forcing, initial conditions and physical constraints
entered training and selection. Analytical profiles were used for scoring.

[Raw timings and all field errors](results/kaggle-v4/realistic.json) ·
[Weights and transforms](results/kaggle-v4/) ·
[Training history](results/kaggle-v4/history.tsv) ·
[Benchmark code](experiments/benchmark_realistic.py)

To repeat the private GPU run with an authenticated Kaggle CLI, use

```bash
python experiments/build_kaggle.py YOUR_USERNAME --realistic
kaggle kernels push -p runs/kaggle-upload
```

To evaluate the saved weights locally with the neural dependencies installed,
copy them to a fresh directory to preserve the published timings.

```bash
python -c "import shutil; shutil.copytree('results/kaggle-v4', 'runs/stiff-eval')"
python experiments/benchmark_realistic.py runs/stiff-eval
```

## Pressure accuracy on Kaggle (E = K = 1)

The constrained PI-MIONet reduced final-time pressure MAPE from **10.515%
to 0.001002%** on the default case (E = K = 1). It learned a spatial
representation without being given the solution's sine/cosine mode.
Training and checkpoint selection used only the PDEs, boundary conditions,
initial data and forcing. The analytical solution was reserved for scoring.

| Method | Median time per case | Displacement MAPE | Pressure MAPE | Displacement relative L2 | Pressure relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original PI-MIONet | 6.43 ms | 4.063% | 10.515% | 1.498% | 10.830% |
| Modal operator | 3.03 ms | 0.000600% | 0.001627% | 0.000581% | 0.001626% |
| Constrained PI-MIONet | 2.96 ms | 0.000048% | 0.001002% | 0.000046% | 0.000483% |
| Gauss-Seidel (32 cells, 64 steps) | 68.81 s | 0.1111% | 0.2458% | 0.1111% | 0.2458% |

Each neural row reports 30 warm inferences on a Tesla T4 in a separate
Kaggle session. The CPU row uses three solves in the constrained run.
Earlier CPU medians were 69.65 s and 73.32 s with identical errors.
Neural inference queries the final profile directly. The Python CPU solver
advances through all time steps. The small timing difference between the
two fastest models falls within their run-to-run variation.

### Does the improvement hold across 256 additional cases?

Both fields improved against the original PI-MIONet in **256 of 256** cases.
The modal operator still had the lowest median pressure MAPE across this
family. Its fixed spatial mode matches the one used to generate the data.
The new model also saw only this family during training. These results
do not establish accuracy on arbitrary forcing or other materials.

| Pressure metric | Original | Modal | Constrained |
| --- | ---: | ---: | ---: |
| Median final-time MAPE | 13.923% | 0.001216% | 0.004714% |
| 95th percentile final-time MAPE | 54.422% | 0.012136% | 0.062769% |
| Mean space-time relative L2 | 4.912% | 0.001182% | 0.001194% |

![Validation residuals and paired pressure errors on logarithmic scales](results/figures/pressure_comparison.png)

The [paired evaluation](experiments/compare_models.py) ran locally using
the saved weights, 32 final cell centers and 64 shared random space-time
points per case. Gauss-Seidel was timed and scored on the default case only.

### Training and model selection

| Run | Training time | Selected update | Checkpoint criterion |
| --- | ---: | ---: | --- |
| [Original](results/kaggle-v1/) | 1 h 57 min 15 s | 99,300 | Validation field errors |
| [Modal](results/kaggle-v2/) | 34.41 s | 19,400 | Modal residual MSE |
| [Constrained](results/kaggle-v3/) | 4 min 35 s | Adam 100,000 | Mixed physics and initial-condition MSE |

The [constrained model](src/poroelasticity/neural/constrained.py) retains four
branches and multiplicative fusion. It adds a linear skip, dimensionless
equations, exact mixed boundary conditions, Fourier and polynomial features,
gradient-based loss balancing and residual-based sampling. A linear trunk
projection allows reuse of automatically differentiated features. The
training workload, sensor count and architecture differ across runs.

L-BFGS converged after 16 iterations. Its validation MSE was 1.811e-11
versus 1.801e-11 for the final Adam update, so the Adam weights were retained.
See the [training protocol](#boundary-constrained-pi-mionet),
[validation history](results/kaggle-v3/history.tsv),
[raw timings](results/kaggle-v3/benchmark.json) and
[paired results](results/kaggle-v3/paired.json).

## Other experiments

- **Numerical accuracy.** With E = K = 1, the corrected Gauss-Seidel solver
  reaches **0.1111% displacement MAPE** and **0.2458% pressure MAPE** on a
  32-cell grid with 64 time steps. Pressure error initially rises on coarse
  grids. See the [refinement study](REPRODUCIBILITY.md#result-status).
  The reported metrics include both ghost cells, which the plot omits.
- **Neural validation.** In an earlier raw-source experiment (E = 1e8, K = 1e-5),
  a physics-only run reached validation loss below 0.0004 while pressure
  relative error stayed above 70%. This motivates tracking field errors
  alongside residuals and keeping separate best checkpoints.
  See [experiment limitations](#scientific-scope).

The original [manuscript](paper/manuscript.tex) reports roughly 30 ms
inference and 88.63% pressure MAPE before fine-tuning in the stiff case.
Its original checkpoints and complete run settings are unavailable.
The current hybrid results above use relative L2 error and a different
evaluation protocol, so the historical MAPE belongs to a separate benchmark.

## GPU benchmark protocol for E = K = 1

The [Kaggle runner](experiments/build_kaggle.py) trains the original PI-MIONet by default
with E = K = 1, 16 functions per epoch, 16 collocation points per function
and seed 2026. Training uses physics losses only. The checkpoint is selected
by the lowest mean validation relative L2 error across displacement and pressure.
The [modal run](#single-mode-pressure-experiment) uses 101 times per
function and selects weights by validation residual alone.

The [benchmark](experiments/benchmark.py) compares each neural model and Gauss-Seidel against the
same analytical fields at t = 1 on 32 physical cell centers. It excludes
ghost cells when computing both MAPE and relative L2 error. The neural
timing includes sensor construction, transfers and synchronized predictions
after warmup. Gauss-Seidel advances through 64 time steps on the CPU.
These timings describe one input on different devices. They exclude model
loading and training.

To evaluate a saved run, use `python experiments/benchmark.py runs/hypothetical`.
The script writes individual timings and field errors to `benchmark.json`.
To evaluate the included constrained checkpoint after installing the neural dependencies,
copy it to a fresh directory so the published timings stay intact.

```bash
python -c "import shutil; shutil.copytree('results/kaggle-v3', 'runs/constrained-eval')"
python experiments/benchmark.py runs/constrained-eval
```

To repeat the constrained run with an authenticated Kaggle CLI, replace
`YOUR_USERNAME` below. The second command submits a private GPU job.

```bash
python experiments/build_kaggle.py YOUR_USERNAME --constrained
kaggle kernels push -p runs/kaggle-upload
```
