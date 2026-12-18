# Shared-private JEPA (Paper 2; D331)

Status: steps 1 (synthetic data, linear reference) and 2 (two-sensor JEPA, shared block: EMA, VICReg, W-MSE, SIGReg) run on seed 0; W-MSE and SIGReg match the linear reference, EMA and VICReg collapse dimensionally within 100 epochs. Herning test (D335-D337: W-MSE, broadband log energy in 0.5 ms windows) run on 4 Dec: the blocks do not separate and the probes are no better than the untrained encoder; next input step open. Stage 1 Herning check without SSL, part A (D348, D350) run 8-9 Dec: 1/3-octave log power, linear probe, R² 0.855 on ln(h_rel) (Paper 1's statistics 0.774); coupling test (D349) next.

Can a non-contrastive (JEPA) method split two synchronous sensors into a block both share and a private block per
sensor, and does that split match the information split measured in `studies/sensor_complementarity` (D319)?
Plan, prior work and open decisions: the Project doc `claude/paper2-shared-private-jepa-brief.md`.

Ladder (D263: one step at a time):
1. synthetic generator with planted shared and private factors, and the linear reference (`synthetic.py`);
2. two-sensor JEPA, shared block only, four anti-collapse variants: EMA teacher, VICReg, W-MSE, SIGReg (`jepa_shared.py`);
3. + private blocks with within-sensor prediction;
4. + decorrelation between the blocks.

## Step 1: `synthetic.py`

    uv run python studies/shared_private/synthetic.py

Numpy and pandas only; runs in seconds. Generator, linear reference and evaluation are described in the script's
docstring; settings are at its top (own choices, D331). Output: `results/synthetic.csv`.

Seed 0 (true label shares: shared 0.54, unique AE 0.27, unique UL 0.14, noise 0.05):
- the canonical correlations separate cleanly: two cross-sensor pairs at 0.90 and 0.86, the rest below 0.05; two
  past-future pairs per sensor at 0.58-0.86, the rest below 0.04, so the numbers of factors can be read off them;
- recovery: each block explains its own factors (R² 0.81-0.91, below 1 because of the channel noise) and none of the
  others (|R²| < 0.01);
- label: shared block 0.48 (one sensor's side) or 0.51 (both sides), private AE 0.26, private UL 0.13; all blocks
  0.891 = the raw channels of both sensors, so nothing is lost by the split.

**Caveat for the variance partitioning (D319).** On the raw channels it gives shared 0.43, unique AE 0.31, unique UL
0.15. Against the blocks, it books part of the shared information as unique: a second sensor is also a second noisy
reading of the shared factors (shared block from both sides 0.51 against 0.48 from one), and R²(both) − R²(other
sensor) counts that gain as unique. How large the effect is on the Herning statistics is not known; it grows with the
channel noise.

Options, not built (D263): predictable sensor-specific nuisance (a private factor that the label does not use: within-
sensor prediction cannot tell it from a useful private factor without labels); propagation delay between the sensors;
nonlinear mixing; band structure for band masking; more seeds.

## Step 2: `jepa_shared.py` (D332-D334)

    uv run python studies/shared_private/jepa_shared.py            # all four variants, about 8 min on 2 CPU threads (SIGReg: 7 min)
    uv run python studies/shared_private/jepa_shared.py ema wmse   # some of them

Linear encoder per sensor to a 2-dimensional shared block, linear predictors AE -> UL and UL -> AE, MSE prediction
loss, on step 1's data. Only the anti-collapse mechanism differs: EMA target encoders with stop-gradient (TS-JEPA's
momentum schedule), VICReg's variance and covariance terms (paper coefficients 25/25/1), W-MSE's hard batch
whitening (D333), or SIGReg as in LeJEPA and D-JEPA (D334: λ 0.05, 1024 random directions per step). Settings and sources in the
docstring. Output: `results/jepa_shared.csv` (final), `results/jepa_shared_log.csv` (every 10 epochs).

Seed 0, after 100 epochs (test steps):

| | EMA | VICReg | W-MSE | SIGReg | CCA reference |
|---|---|---|---|---|---|
| alignment with the CCA subspace (R², AE / UL) | 0.93 / 0.96 | 0.65 / 0.52 | 1.00 / 1.00 | 1.00 / 1.00 | 1 |
| recovery of the shared factors s (AE / UL) | 0.82 / 0.85 | 0.58 / 0.48 | 0.88 / 0.88 | 0.88 / 0.88 | 0.88 / 0.88 |
| energy along CCA direction 1 / 2 (AE) | 2.14 / 0.05 | 1.97 / 0.003 | 0.33 / 0.50 | 0.90 / 0.90 | |
| effective rank (RankMe, of 2) | 1.03 | 1.01 | 1.96 | 2.00 | 2 |
| label R², AE side | 0.29 | 0.19 | 0.48 | 0.48 | 0.48 |

- **EMA and VICReg collapse dimensionally:** the two embedding dimensions end up pointing the same way (correlation
  −1.00 to two decimals). An SD check does not see it; RankMe does.
- **VICReg** duplicates the most strongly shared direction (CCA pair 1, ρ 0.90) in both dimensions within the first
  10 epochs; the second (ρ 0.86) is lost. This is not the loss's optimum: on the full training data, its loss at the
  CCA solution (dimensions = canonical variates 1 and 2, best linear predictors) is 11.49, at the duplicated one
  11.74 (invariance 9.74 + covariance 2.00). The optimiser reaches duplication because the invariance term (weight
  25) pulls every dimension towards the best-predicted direction, and the covariance term (weight 1) that should
  separate them gains only 0.25 overall. With unit-variance dimensions in the span of the two canonical variates and
  angle θ between them, the loss is 11.49 + 0.25 cos²θ (checked numerically at 0, 30, 45, 60, 90 degrees), whose
  derivative −0.25 sin 2θ vanishes at exact duplication (θ = 0). A 1000-epoch run
  does not escape (energy along direction 2 still 0.004). VICReg's paper uses an 8192-dimensional expander, so this
  2-dimensional setting departs from it.
- **EMA** keeps the second direction only with a tiny variance: a least-squares fit can still read it (alignment 0.93),
  but the label R² falls (0.29 vs 0.48). The alignment also oscillates between 0.5 and 0.96 across epochs. The
  energy along direction 1 doubles in 100 epochs while direction 2 stays near its initial value: the stronger mode
  grows first. This is slow learning, not a fixed point: in a 1000-epoch run (whose EMA momentum also rises more
  slowly, as the schedule is per epoch) direction 2 grows back (energy 0.55, RankMe 1.82, alignment 1.00).
  Consistent with the linear analysis of predictor + EMA methods by Tian, Chen & Ganguli (ICML 2021), where each
  mode evolves on its own and weak modes grow more slowly or decay; the details here are not derived.
- **W-MSE** matches the linear reference: the whitened embedding cannot put two dimensions on one direction, and
  in the linear case its minimiser is the CCA subspace.
- **SIGReg** also matches it, with the most balanced embedding (energy 0.90 / 0.90). It too starts on the strongest
  direction (epoch 10: energy along direction 2 0.05, alignment 0.53) but leaves it by epoch 20. Unlike VICReg's
  covariance term, its penalty on a duplicated embedding is large compared with what duplication gains in
  prediction: SIGReg is 0.71 on a 2-d isotropic Gaussian batch and 24.0 on a duplicated one (batch 256), so with
  λ = 0.05 duplicating costs about 1.2 against a prediction gain of about 0.07 (0.95 × (ρ1² − ρ2²)); for VICReg the
  costs are 2.0 against 1.75.

Options, not built (D263): larger embeddings with an expander as the papers use; a stronger covariance coefficient
for VICReg; longer training for EMA (all variants alike); more seeds.

## Herning test: `herning_features.py`, `jepa_herning.py` (D335-D337)

Does the full shared-private JEPA (shared and private blocks, masked prediction within a sweep, separation term)
work on real data: are the blocks different, and how well do probes on them predict the relative film thickness?

    uv run python studies/shared_private/herning_features.py        # once: a tenth of Paper 1's sweeps, some minutes
    uv run python studies/shared_private/jepa_herning.py            # W-MSE (default, D336)
    uv run python studies/shared_private/jepa_herning.py vicreg     # VICReg instead

Input (D337): a random 10 % of the training and of the test sweeps of Paper 1's split (D317; about 3,300 sweeps),
each as 200 windows of 0.5 ms with one number per sensor: the log energy of the broadband signal (Paper 1's
definition: AE 31.25-500 kHz, UL 0-20 kHz, after decimation by 4). Stored in
`data/derived/herning_lubricant/shared_private_subset.npz` with labels, conditions and the Paper 1 statistics of the
same sweeps. Model, losses and evaluation are described in `jepa_herning.py`'s docstring. Outputs:
`results/jepa_herning_<variant>.csv` (ridge probes for film thickness, speed, temperature, load at 1/10/100 % labels,
from the blocks and from baselines: sweep-mean log energy, Paper 1 statistics, untrained encoder),
`..._blocks.csv` (RankMe per block; test canonical correlations c_AE~c_UL, p_AE~p_UL, c~p within each sensor;
information split from the block probes), `..._log.csv`.

Tested on fake data with the same layout: features 0.03 s per sweep, training and probes about 1.5 min on 2 CPU
threads. With one number per window, the per-window encoder can only make functions of that number, and the sweep
embedding is a mean of such functions (learned moments of the within-sweep log-energy distribution); on the fake data
the blocks came out nearly one-dimensional (RankMe 1.1-1.3 of 4) and a sensor's shared and private blocks overlapped
(test canonical correlation 0.97-1.00). Fake data only: watch the same quantities on Herning.

### Result on Herning, 4 Dec (W-MSE, broadband log energy, seed 0; 2,640 training and 660 test sweeps)

Ridge R² on the test sweeps at 100 % labels (film = relative film thickness):

| representation | film | speed | temperature | load |
|---|---|---|---|---|
| shared block (both sensors) | 0.12 | 0.86 | 0.27 | 0.22 |
| all blocks | 0.15 | 0.86 | 0.30 | 0.24 |
| untrained encoder, all blocks | 0.15 | 0.86 | 0.30 | 0.23 |
| mean log energy, both sensors | 0.11 | 0.85 | 0.23 | 0.16 |
| Paper 1 statistics, both sensors | 0.61 | 0.97 | 0.85 | 0.93 |

- **Training adds nothing measurable:** the trained blocks equal the untrained encoder and are barely above the
  sweep's mean log energy. The input carries mainly the energy level, which follows speed (R² 0.85).
- **The blocks are not different:** each block is close to one-dimensional (RankMe 1.0-1.6 of 4); within each sensor
  the shared and private blocks are linear functions of each other (test canonical correlations 0.97-1.00 for the
  first two or three pairs); the private blocks of AE and UL share a direction (second pair 0.90), so shared
  information sits in the private blocks too. The shared blocks do share one strong direction (0.91).
- As the fake-data check warned: one number per window gives the sweep embedding little more than the level of the
  log energy, and both blocks take it.

## Synthetic planted-bands test: `planted_bands.py` (D338)

Does a learnable time-frequency front end put its filters where the shared and the private information lie? Synthetic
two-sensor sweeps with one planted shared band (its energy set per sweep by a latent s, in both sensors, at a
different frequency in each) and one planted private band per sensor (latents a, b), in white noise. Three arms with
the Herning test's encoder and W-MSE losses (D336): a fixed bank of K = 4 octave filters per sensor, one learnable
bank per sensor (A), two learnable banks per sensor (B: shared path trained by cross-sensor prediction, private path
by masked prediction within a sweep).

    uv run python studies/shared_private/planted_bands.py

Outputs: `results/planted_bands.csv` (block -> latent R² per arm; linear reference: first cross-sensor CCA pair on
the sweep log periodograms and the bin where it peaks per sensor) and `results/planted_bands_filters.csv` (per
filter: initial and learned centre, FWHM, fraction of the response inside the planted shared and private bands;
0.76 = matched). Details in the script's docstring.

First full run (4 Dec, seed 0; planted shared AE 0.15 / UL 0.25, private AE 0.40 / UL 0.08 of Nyquist):
- Linear reference finds the shared bands (peak bins AE 0.14, UL 0.27; test canonical correlation 0.997).
- Block R² (fixed / A / B): c_AE -> s 0.85 / 0.87 / 0.85, c_UL -> s 0.86 / 0.87 / 0.85; p_AE -> a 0.92 / 0.91 /
  0.76; **p_UL -> b 0.01 / 0.00 / 0.00 in every arm**; linear leakage (p -> s, c -> private latent) <= 0.03 everywhere.
- Filters moved at most about 0.09 of Nyquist; widths stayed at their initial values; no filter is matched to a
  planted band (largest fraction inside a band 0.34; matched = 0.76). B's shared banks moved towards the shared
  bands (AE 0.088 -> 0.125; UL 0.177 -> 0.198 and 0.354 -> 0.330, from both sides towards 0.25). B's private banks
  did not move to the private bands: UL's moved towards the shared band (0.088 -> 0.169, 0.177 -> 0.221; 0.34 of
  filter 1 inside the shared band), and one of AE's moved into its shared band (0.177 -> 0.154).
- So the success criterion (D338) is not met. UL's private latent is lost already with the fixed bank, where the
  octave filter at 0.088 carries it, so the cause lies in the objective, not in the front end. Hypothesis (not
  checked): L_sep removes only linear correlation, so p can hold a nonlinear function of s (e.g. s^2), which is
  constant within a sweep and so rewarded by masked prediction; the linear leakage R² cannot see it. The filters had
  probably not finished moving (800 steps at lr 1e-3).
- D339: nonlinear leakage probe added to the evaluation (R² from a cubic polynomial of s, of the own private
  latent, and of both, onto each block), to check the hypothesis.

Rerun with D339 (4 Dec): the hypothesis is rejected. c is almost entirely a function of s (cubic(s) -> c R² 0.99 in
all arms; the linear 0.85 was nonlinearity) and p_AE of a (cubic(a) -> p_AE 0.95 / 0.95 / 0.97; so B's lower linear
p_AE -> a was nonlinearity too), but p_UL is a function of neither: cubic(s + b) -> p_UL 0.03 in all arms.
Debugging (Claude, cloud CPU, fixed arm, seed 0; not a results run):
- the generator is fine: b is in the UL input (R² 0.91 from the sweep-mean octave log energies; filter 0.088
  correlates 0.95 with b);
- p_UL has no sweep-level part: split-half correlation of its sweep means -0.03, variance between sweep means
  0.001 against 0.099 within sweeps; per window it follows the top filter (0.707, background noise only; r = 0.65);
- longer training does not help: at 400 epochs the private loss settles at 1.00 (UL's whitened loss with nothing
  predictable is 1, AE's is about 0) and p_UL is still window noise (split-half 0.00).
Explanation (Claude, 4 Dec; replaces a first, incomplete argument about flatness alone): the sign of the learned
private predictor. With 1-d blocks W-MSE standardises the context mean pc and the target mean pt over the batch, so
the private loss is 1 + alpha^2 + beta^2 - 2 alpha rho, with alpha the predictor's weight and rho = corr(pc, pt). Both
means come from the same encoder, so rho = v / sqrt((v + tau^2/n_c)(v + tau^2/n_t)) >= 0 (v: variance of p's
sweep-level part, tau^2: its window-level variance); rho = 0 exactly when p has no sweep-level part. dL/drho = -2 alpha:
if alpha < 0, the encoder is pushed to remove p's sweep-level part, while alpha moves towards rho. If rho reaches 0
before alpha crosses 0, both sit at alpha = rho = 0 (L = 1): dL/dalpha = 2(alpha - rho) = 0, and the encoder's
gradient -2 alpha drho/dtheta = 0 (drho/dtheta also vanishes when v = 0); weight decay holds alpha at 0. A saddle
in (alpha, rho), but rho can only move through the encoder, so training stays there; whitening still needs a
unit-variance output, which the encoder takes from the noise-only filter (0.707).
Evidence (seed 0, initial private-predictor weights AE / UL): fixed and A -0.18 / -0.99, B +0.85 / -0.49. UL started
negative in every arm and failed in every arm; AE started slightly negative (fixed, A) or positive (B) and succeeded.
After 400 epochs (fixed): alpha_AE 0.99, alpha_UL -0.008. B's UL private bank moved away from the private band
(0.088 -> 0.169), as removing sweep-level information would. The cross predictors can be negative without harm
(both end at -0.996), because c_AE and c_UL come from different encoders and can flip sign against each other.

Rerun with D340 (identity private predictor, 4 Dec): the private block is no longer stuck, but UL's private latent
is still lost, now because p_UL holds s.
- AE private works in every arm: cubic(a) -> p_AE 0.98 / 0.99 / 0.99 (fixed / A / B).
- UL: cubic(b) -> p_UL 0.00 in every arm; cubic(s) -> p_UL 0.97 / 0.96 / 0.94.
- Fixed and A: p_UL is almost linear in s (p_UL -> s 0.88 / 0.76), and c holds s only nonlinearly (c -> s 0.05-0.14,
  cubic(s) -> c 0.93-0.96): c and p split s into linearly uncorrelated functions, which L_sep cannot see.
- B: c is close to linear in s (0.94 both sensors), p_UL a nonlinear function of s (linear 0.06, cubic 0.94).
- Filters: B's shared banks moved towards the shared bands (AE 0.088 -> 0.141, 0.40 of it inside the band; UL
  0.177 -> 0.211 and 0.354 -> 0.299, from both sides towards 0.25); B's UL private bank moved towards the shared band
  too (0.177 -> 0.174, 0.354 -> 0.298), not to 0.08. In A, UL filter 0 moved to 0.081 (the private band).
Reading: masked prediction rewards whatever is most predictable within a sweep, and with a 1-d private block only
one thing fits. A nonlinear function of s is at least as predictable as b here (the shared band is broad and strong,
UL's private band narrow: split-half correlation of the octave log energies 0.994 for the s filters, 0.989 for the
b filter), and L_sep removes only linear correlation with c. So separation needs a nonlinear dependence penalty
(or another way to keep shared information out of p).

Rerun with D341 (normalised HSIC as L_sep, 4 Dec): the blocks separate in every arm.
- c is a function of s (cubic(s) -> c 0.99 for both sensors, all arms), p_AE of a and p_UL of b (cubic 0.99, all
  arms); leakage at most 0.01 (cubic(s) -> p, cubic(private latent) -> c). Linear R² lower (c -> s 0.93 / 0.95 / 0.76,
  p_UL -> b 0.77 / 0.77 / 0.75 for fixed / A / B): nonlinear but complete.
- Filters: still little movement, widths at their initial values, no filter matched (largest fraction inside a band
  0.40). A: AE filter 0 0.088 -> 0.143 (shared band), UL filter 0 -> 0.076 (private band). B: UL private filter 0
  -> 0.074 (private band), AE shared filter 0 -> 0.112 (partly), UL shared filter 0 -> 0.025 (unused, drifted).
- So the block part of the success criterion (D338) is met, by every arm including the fixed bank; the filter part is
  not, and B is no better than A. Reading: each planted band lies inside one octave filter, so the fixed bank already
  carries every latent in a separate input and nothing rewards moving or narrowing the filters; unused filters are
  unconstrained. The test cannot show a benefit of learnable (or pathway-specific) filters in this configuration.

Check before a harder layout (4 Dec, Claude, generator only, no training; 1000/500 sweeps; R² of s from sweep-mean
log energies, linear / 20-nearest-neighbour fit): shared and private band in the same octave do not defeat the fixed
octave bank, because the neighbouring filters' tails see the two bands in different proportions and the two latents
can be unmixed (bands 0.15 + 0.20: 4 octave filters 0.86 / 0.93, one filter matched to 0.15: 0.92 / 0.93; D338
layout 0.15 + 0.40: 0.94 / 0.96 vs 0.96 / 0.99). The fixed bank fails when more bands vary independently than there
are filters (0.15 with private bands at 0.12, 0.19, 0.30, 0.45: 0.28 / 0.34 vs matched 0.79 / 0.78; with a sixth at
0.24: 0.25 / 0.28 vs 0.78 / 0.77). (A cubic fit on the log energies gave nonsense there: they are heavy-tailed, up to
8.5 SD, and the polynomial extrapolates; the D339 probe is cubic in the Gaussian latents, so not affected.)

Decisive test of the learnable front end (D342): layout "many", shared band plus four private bands per sensor
(more varying bands than filters; generator check: s from the octave filters R² 0.22-0.35, from one matched filter
about 0.70, both sensors).

    uv run python studies/shared_private/planted_bands.py many

Stopping rule, fixed before the run (D342): keep the learnable front end if A or B beats the fixed bank on R²
cubic(s) -> c by >= 0.10 in both sensors and has a shared-path filter with >= 0.40 of its response inside the shared
band; otherwise one variant (front-end learning rate x10), then drop it and continue with fixed bands.

Result of the decisive test (4 Dec, seed 0): the stopping rule is met by A, so the learnable front end stays.
- cubic(s) -> c (fixed / A / B): AE 0.74 / 0.99 / 0.93, UL 0.68 / 0.98 / 0.98 (rule: >= fixed + 0.10; A and B both
  pass). Linear c -> s: AE 0.14 / 0.69 / 0.52, UL 0.27 / 0.69 / 0.54.
- Shared filter inside the shared band (rule >= 0.40): A AE filter 0 moved 0.088 -> 0.150 and narrowed (FWHM 0.063 ->
  0.047), 0.55 inside; A UL filter 1 0.177 -> 0.242 (FWHM 0.125 -> 0.096), 0.45 inside. B: UL shared filter 1
  0.177 -> 0.240, 0.43 inside; AE shared bank fails (best 0.10: a wide filter at 0.148, FWHM 0.27, and two filters
  near 0.08). So A passes in both sensors, B only in UL.
- Separation stays clean: s in p <= 0.013, private latents in c <= 0.05; p holds the private latents (cubic of all four
  0.93-0.99), mostly the highest, broadest private band (AE a4 at 0.45, UL b4 at 0.55: the most predictable within a
  sweep).
- B is not better than A: the pathway-specific claim (two banks per sensor) is not supported by this run, the
  learnable front end (A) is. In A one bank serves c and p, so which filter serves which block needs an attribution
  analysis. One seed only.

Seeds 0-4 (D343, layout "many"): condition 1 of the rule holds in every seed, condition 2 mostly does not.
- cubic(s) -> c, AE / UL: fixed 0.34-0.76 / 0.54-0.78; A 0.95-0.99 / 0.98-0.99; B 0.93-0.99 / 0.95-0.99. Learnable
  filters beat the fixed bank by >= 0.10 in both sensors in 5/5 seeds, for A and for B.
- Shared filter >= 0.40 inside the shared band, both sensors: A 1/5 seeds (seed 0), B 1/5 (seed 4). Per sensor: A AE
  2/5, A UL 4/5; B AE 2/5, B UL 3/5. So the full rule passes in 1/5 seeds per arm.
- Where AE localisation fails (A, seeds 1, 3, 4), the bank does not sit still: one filter moves down from 0.177 to
  about 0.08, one centres at 0.15-0.20 and widens (FWHM 0.25 -> 0.28-0.31), covering the shared band and its private
  neighbours 0.12 and 0.19, and c still holds s (0.95-0.97). The front end learns a combination that cancels the
  private bands rather than one narrow filter on the shared band, so filter positions alone are not a reliable
  read-out of where the shared information lies. Separation stays clean in all seeds (s in p <= 0.013).

## Herning check without SSL, stage 1: `stage1_features.py`, `stage1_probe.py` (D346, D348)

Which bands, window lengths and statistics carry film-thickness information, before the JEPA input is fixed (D346).
Part A (D348): per-sweep summaries of fixed band grids, ridge only.

    uv run python studies/shared_private/stage1_features.py   # about 0.5 s per sweep (~30 min); needs shared_private_subset.npz
    uv run python studies/shared_private/stage1_probe.py      # writes results/stage1_ridge.csv, prints R² tables

Same 3,300 sweeps and split as the Herning test (D335). Per sensor: octave (Paper 1's bands) and 1/3-octave grids over
Paper 1's ranges; windows 0.1, 0.25, 0.5, 1, 2, 5 ms; log power per window, kurtosis from 0.5 ms; mean and SD over
the windows of a sweep (720 features in all). Harness ridge on h_rel, test R² over all test sweeps and within each oil
(one fit, as Paper 1's `per_oil.py`); Paper 1's 154 statistics of the same sweeps as reference.

Caveat: a window shorter than a few periods of a band's centre frequency carries little of that band (time-bandwidth
product BT below 1: e.g. 0.5 ms in UL's lowest 1/3 octave, 0.63-0.79 kHz, gives BT of about 0.08), and the kurtosis
there is biased low (Gaussian noise gives about 1.6 instead of 3 in the smoke test). Such features are kept, as
designed; the per-band window rule (T_k = nu/(2 B_k)) is the proposed fix if they matter.

Smoke test (container, synthetic sweeps whose level follows the label): runs end to end, 720 features, no NaN.

Part A result (8 Dec, run by the user; seed 0, one split; `results/stage1_ridge.csv`): test R² of h_rel, all test
sweeps, both sensors: 1/3 octave, all windows, power 0.73 (AE 0.63, UL 0.53); octave, all windows, power + kurtosis
0.65; Paper 1's 154 statistics on the same sweeps 0.61 (AE 0.38, UL 0.54). 1/3 octave beats octave, mostly for AE;
window length matters little; kurtosis helps the octave grid (+0.03 to +0.07), not the 1/3-octave grid once all
windows are in (multi-scale power carries much of it: kurt = 1 + Var(x²)/E[x²]²). Within-oil R² is negative for
Foodlube H1 Power and near zero for Keratech 22, as for Paper 1's statistics with ridge on h_rel (per-oil offsets);
with log h_rel Paper 1's ridge is positive within those oils, so the probe now also fits ln(h_rel) (D350).

Log target (9 Dec, D350; seed 0, one split): test R² of ln(h_rel), both sensors, all test sweeps / within Foodlube H1
Power 22, Foodlube High Torq 150, Keratech 22; MAE in h_rel units:
- 1/3 octave, all windows, power: 0.855 / 0.80, 0.70, 0.83; MAE 0.377 (h_rel target: 0.535);
- + kurtosis: 0.856 / 0.80, 0.71, 0.83; MAE 0.372;
- octave, all windows, power + kurtosis: 0.789 / 0.75, 0.50, 0.79; MAE 0.447;
- Paper 1's 154 statistics: 0.774 / 0.76, 0.45, 0.77; MAE 0.532.
Per sensor (1/3 octave, all windows, power): AE 0.71, UL 0.75 (Paper 1: 0.62, 0.67). A single window length gives
0.81-0.84 (both, 1/3 octave, power). With the log target the within-oil R² are positive for all three oils; the 1/3-
octave power features beat Paper 1's statistics in every oil, most in Foodlube High Torq 150 (0.70 vs 0.45), and
kurtosis adds nothing at 1/3 octave. Reference for step 2: a linear probe on per-sweep means and SDs of 1/3-octave
log power reaches 0.855 (ln h_rel).

User's expectation (8 Dec): AE-UL coupling is not only rotational; some transient bursts start at the same time in
both sensors but last differently long (modulation differs). Coupling test (D349): energy cross-correlation at lags and burst-onset coincidence with
onset-triggered averages, both against a circular time shift of one sensor against the other (keeps each sensor's bursts and
durations, breaks only the alignment); settings asked later. Suggested for the method, not decided: onset timing as candidate shared information and burst duration/decay as candidate
private information.

Options, not built (D263): further within-window statistics (kurtosis in longer windows, spectral kurtosis,
cross-band coupling); an encoder over all windows (bands x windows; 1-D temporal conv or transformer with bands as
channels; needs input masking so context and target windows are encoded separately).

Coupling test part 1 (D351): `uv run python studies/shared_private/stage1_coupling.py` (seconds; needs
shared_private_subset.npz). Per sweep the correlation of AE and UL broadband 0.5 ms log energies at lags +-10 ms,
r(0) against all circular shifts of >= 10 ms. Smoke test (synthetic: bursts with common onsets, UL four windows
long, AE one): coupled sweeps p < 0.05 in 100 %, independent in 5.5 %; mean r(tau) raised at tau = 0..3 windows only
(UL after AE), so a duration difference shows as an asymmetric curve.

Result (9 Dec, 3,300 sweeps): p < 0.05 in 23 % of sweeps (5 % expected without coupling); median r(0) 0.055 (10-90 %:
-0.15 to 0.29), median null -0.005. Strongest at 150 kg (44 %, median r(0) 0.15; 14 and 60 kg 18 % and 15 %) and
rising with temperature (quartiles 17, 20, 24, 32 %); little difference between oils (20-28 %) or speed quartiles
(20-27 %). Mean r(tau): peak at 0 (0.059) and +0.5 ms (0.046), slightly higher after than before (-0.5 ms: 0.038), but
also side lobes at -2 to -3 ms (0.06) and +5 to +7 ms (0.04) with dips at +2.5 ms and +-10 ms, which survive the
average over all speeds (so not tied to rotation; electrical or other speed-independent origin not excluded).
Coupling is real but weak on average (r(0)^2 about 0.003) and concentrated in part of the conditions; one-sided test,
so negative r(0) (10 % of sweeps below -0.15) is not tested.
Side-lobe diagnostic (D353): the same script also writes mean cross and auto curves (+-20 ms) per speed quartile
(results/stage1_coupling_curves.csv) and prints the lags of their maxima. Smoke test (a 100 Hz component common to
both, UL 2.5 ms later): auto maxima at 10 ms in both sensors and cross maxima at 2.5 + k x 10 ms in every quartile.

Result (9 Dec): the side lobes are speed-dependent, not a fixed-frequency source. First autocorrelation maximum, AE /
UL, per speed quartile: 100-800 rpm none clear within 20 ms; 800-1500 rpm 13.5 / 12.5 ms (weak, r 0.14 / 0.09);
1500-2300 rpm 8 / 8.5 ms (r 0.20 / 0.17; second at 16.5-17 ms); 2300-3000 rpm 6 / 6 ms (r 0.30 / 0.26; further at
12.5, 18.5 ms). Period x rpm is roughly constant: about 3.7-4.0 x the shaft frequency at the quartile midpoints (rough:
wide bins, 0.5 ms lag steps), the range of an outer-race ball-pass frequency (BPFO = (n/2)(1 - d/D) f_r, d_pw 38 mm;
ball count and diameter not checked). Both sensors' energies carry this modulation, and so does the cross curve at
the same period (1500-2300 rpm: maxima -2, +6, +14.5 ms, r up to 0.13), with an AE-UL phase offset (cross maximum at
-2 ms there, i.e. UL modulation about 2 ms ahead); at 2300-3000 rpm the cross curve is weak (<= 0.05). At 100-800 rpm
the cross curve has only a narrow peak at 0 to +0.5 ms (0.07, 0.05): the transient-type coupling. The lobes of the
all-speed average (D351) are these periodicities partly surviving the average (periods 6-13 ms overlap), so the
earlier reading "not tied to rotation" was wrong. No evidence of mains pickup at this resolution. Bearing: 9 balls,
so BPFO = 4.5 (1 - d/D) f_r = 3.4-3.7 f_r for d = 7-9 mm. Geometry-dependent inputs are left out of the method
(D354: geometry not available for all data).

Next (D263), settings asked after looking at part A: relational features (autocorrelation at lags, modulation spectrum
of band energy, burst inter-arrival); within-sensor autocorrelation and cross-sensor coupling against a within-sweep
shuffle.

## Step 2 on Herning: `stage2_features.py`, `jepa_herning.py` (D355)

    uv run python studies/shared_private/stage2_features.py   # ~20-30 min; 1/3-octave log power per 0.5 ms window
    uv run python studies/shared_private/jepa_herning.py      # W-MSE; results/jepa_herning_third_wmse*.csv

Input: per sweep 200 windows x (AE 12 + UL 15) 1/3-octave log powers. Method as the 4 Dec test, with the identity
private predictor (D340; context and target whitened with one matrix) and normalised HSIC (D341). Encoder order-free
(per-window MLP, mean over windows). Probes on h_rel, ln h_rel, speed, temperature, load at 1, 10, 100 % labels;
baselines: ridge on the input's per-sweep mean + SD (the bar for this input), Paper 1's statistics, untrained encoder.

Smoke test (container, synthetic: one shared and one private factor per sensor at sweep level, window noise): runs
end to end (VICReg switch too). With blocks 1 + 1 the split is clean: shared block -> shared factor R² 0.996,
private AE -> its factor 0.98, private UL -> 0.95, the other sensor's factor in a private block <= 0.04, test
canonical correlations c~p within a sensor <= 0.11. With blocks 4 + 4 on this 1 + 1 truth, the surplus whitened
dimensions of c fill with private factors (c -> each private factor 0.90): the shared block size must not exceed
the shared dimension. Herning keeps 4 + 4 (Paper 1's CCA: 4 AE-UL pairs with test rho > 0.7); the block diagnostics
show whether that holds.

Result on Herning (9 Dec, W-MSE, seed 0; 2,640 training, 660 test sweeps), test R² at 100 % labels:
- ln h_rel: all blocks 0.52 (shared 0.33, private AE 0.15, private UL 0.33); untrained encoder 0.57; ridge on the
  input's mean + SD 0.84 (AE 0.64, UL 0.75); Paper 1's statistics 0.77. At 1 % labels (26 sweeps): all blocks 0.24,
  untrained 0.35, input mean + SD 0.27, Paper 1 0.14.
- speed / temperature / load from all blocks 0.89 / 0.63 / 0.73 (input mean + SD 0.97 / 0.89 / 0.90); the shared
  block is mostly speed (0.83).
- Blocks: shared aligned (test canonical correlations c_AE ~ c_UL 0.99, 0.98, 0.96, 0.92), but low effective rank
  (RankMe c_AE 1.6, c_UL 2.3, p 1.7 of 4), and not separated: c ~ p within a sensor 0.97, 0.84 (AE) and 0.98, 0.83
  (UL), p_AE ~ p_UL 0.77, 0.51, although the HSIC term is small (0.04 at the end).
So the trained representation is below the untrained encoder and far below the simple summary of the same input;
the shared/private split is not achieved on Herning.

## Diagnostic after step 2: `diagnostic_capacity.py` (D374)

    uv run python studies/shared_private/diagnostic_capacity.py   # seconds; results/d374_diagnostic.csv

Linear references at the JEPA's size, on the step 2 input's per-sweep mean + SD (54 numbers), harness ridge, 100 %
labels. Test R² of ln h_rel (17 Dec, run in the cloud on copies of the two data files; the script reproduces it):
- capacity: PCA-4 0.36, PCA-8 0.35, PCA-16 0.57, PCA-32 0.76, all 54 0.84; 8 per sensor (16) 0.56;
- linear shared/private at 4 + 4 per sensor: shared (8) 0.37, private AE 0.11, private UL 0.07, all blocks (16)
  0.52; CCA test canonical correlations of the 4 shared pairs 0.98, 0.89, 0.86, 0.75 (training: 5th 0.69, 6th 0.62);
- for comparison (D355): JEPA all blocks 0.52 (shared 0.33, private AE 0.15, private UL 0.33), untrained 0.57.
Reading: at 16 numbers per sweep no linear representation that does not see the label gets much beyond 0.57, and
the exact linear shared/private split gets 0.52, the same as the JEPA. So the shortfall is mainly capacity: the film
information beyond speed lies in low-variance directions (PCA-8 holds speed 0.90 but ln h_rel 0.35), and 16
dimensions do not keep it; the JEPA objective does about as well as its linear counterpart. More than four shared
directions are strongly correlated across the sensors, so a shared block of 4 per sensor is also on the small side.

## Step 2 with larger blocks (D375)

    uv run python studies/shared_private/jepa_herning.py wmse 8 12   # results/jepa_herning_third_wmse_c8p12*.csv

D374 found the 4 + 4 blocks too small, so step 2 is rerun with 8 shared + 12 private per sensor (32 distinct
dimensions, PCA-32's size); input, encoder, losses and training as D355. Comes before the temporal encoder, so the
two changes can be told apart.

Results (seed 0, test R² of ln h_rel; 4 + 4 in brackets):
- shared 0.53 (0.33), private AE 0.39 (0.15), private UL 0.66 (0.33), shared + private UL 0.79 (0.47); at 10 %
  labels shared + private UL 0.75; untrained encoder of the same size 0.75 (0.57); input mean + SD 0.84. The gain
  is capacity: the trained blocks beat random features of the same size by at most 0.04.
- all blocks at 100 % labels 0.45 (at 10 %: 0.77; load 0.30 vs 0.86): the probe breaks down, MAE worse too (0.56
  vs 0.35). Likely cause (not checked): c and p are linearly near-identical on training sweeps (canonical
  correlation 1.00), so their difference has almost no training variance; the CV picks a small alpha at 100 %
  and the weight on that direction does not transfer to the test sweeps. The information split (unique AE/UL
  negative) is therefore not interpretable from this run.
- separation worse than 4 + 4: c ~ p canonical correlations AE 1.00, 0.97, 0.97, 0.94, ..., UL 1.00, 0.99, 0.99,
  0.96, ...; p_AE ~ p_UL up to 0.88 (private blocks hold shared content); HSIC term 0.048 at the end (4 + 4:
  0.042). Shared aligned (0.98-0.88 over all 8 pairs). RankMe c 2.6 / 2.2 of 8, p 3.4 / 3.4 of 12.
- Reading (Claude): HSIC with one Gaussian kernel over the whole block does not detect a few copied directions
  among many (each direction is a small part of the distance), so the separation term does not act on real data.

## Linear separation term (D376)

    uv run python studies/shared_private/jepa_herning.py wmse 8 12 linsep   # results/jepa_herning_third_wmse_c8p12_linsep*.csv

Adds, per sensor, the sum of squared canonical correlations between c and p over the batch (cross-covariance of the
separately whitened blocks) to HSIC, weight 1; about 0.37 for independent 8 × 12 blocks at batch 256. Blocks and
everything else as D375.

Results (seed 0, test R² of ln h_rel; D375 without the term in brackets):
- separation works: c ~ p test canonical correlations AE 0.29, 0.24, 0.09, ... (1.00, 0.97, ...), UL 0.29, 0.22,
  0.23, ... (1.00, 0.99, ...); `lin` 1.12 at the end (two sensors; ≈ 0.75 expected under independence); RankMe c
  4.8 / 5.5 of 8, p 6.7 / 6.2 of 12 (2.6 / 2.2, 3.4 / 3.4).
- probes: all blocks 0.80 at 100 % labels (0.45, broken), 0.78 at 10 %, 0.23 at 1 %; untrained encoder 0.75 / 0.73 /
  0.37; input mean + SD 0.84 / 0.82 / 0.27. Trained beats untrained by 0.05 at 100 %, loses at 1 %.
- information split now readable: ln h_rel shared 0.49, unique AE 0.04, unique UL 0.14; h_rel shared 0.32, unique AE
  0.06, unique UL 0.26.
- shared alignment weaker: c_AE ~ c_UL 0.94, 0.89, 0.85, 0.72, 0.72, 0.48, 0.31, 0.21 (all 8 ≥ 0.88 before); cross
  loss 1.06 at the end (0.27).
- new problem: the private blocks are correlated across the sensors, p_AE ~ p_UL 0.92, 0.74, 0.59, ...; speed is
  split over c (0.52) and p (0.52; c + p_AE 0.94). Independence of c and p within a sensor does not keep
  cross-sensor content out of p.

## Separation between the private blocks (D377)

    uv run python studies/shared_private/jepa_herning.py wmse 8 12 linsep privsep   # results/..._linsep_privsep*.csv

Adds the same two terms as between c and p (normalised HSIC and the sum of squared canonical correlations, weight 1
each) between p_AE and p_UL, so that what one sensor can predict of the other goes into the shared block; linear
term about 0.56 for independent 12 × 12 blocks at batch 256. Everything else as D376.

Results (seed 0; D376 without the term in brackets):
- private blocks separated: p_AE ~ p_UL 0.24, 0.19, 0.11, ... (0.92, 0.74, 0.59, ...); `lin_pp` 0.51 at the end
  (≈ 0.56 under independence); c ~ p AE 0.44, 0.27, ... (0.29, 0.24), UL 0.29, 0.18, ... (0.29, 0.22).
- blocks now hold distinct conditions (test R², 100 % labels): shared speed 0.87 (0.52), private AE load 0.38 and
  ln h_rel 0.06, private UL temperature 0.58; shared aligned in about 6 of 8 directions (0.95, 0.87, 0.75, 0.73,
  0.71, 0.61, 0.41, 0.00; cf. D374's training CCA, 5th 0.69, 6th 0.62); RankMe c 4.4 / 4.3, p_AE 4.6, p_UL 7.4.
- ln h_rel, all blocks 0.81 / 0.79 / 0.16 at 100 / 10 / 1 % labels (D376: 0.80 / 0.78 / 0.23); untrained encoder
  0.75 / 0.73 / 0.37; input mean + SD 0.84 / 0.82 / 0.27. Split: shared 0.56, unique AE 0.03, unique UL 0.22
  (h_rel: 0.40, 0.05, 0.23).
- Reading (Claude): the decomposition now behaves as designed (speed shared, load AE-specific, temperature
  UL-specific), but the trained encoder adds only 0.06 over random features of the same size, stays below the
  input mean + SD and is worst of all at 1 % labels.

## Nonlinear probe (D378) and temporal encoder (D379)

    uv run python studies/shared_private/jepa_herning.py wmse 8 12 linsep privsep            # D377 again, + LightGBM
    uv run python studies/shared_private/jepa_herning.py wmse 8 12 linsep privsep temporal   # temporal encoder

Every run now also fits LightGBM (library defaults, as D325) next to ridge, and saves the sweep embeddings
(`<stem>_embeddings.npz`). Question of D378: is the front end already the ceiling for the conditions (blocks,
untrained encoder and input mean + SD close under LightGBM)? `temporal` (D379) replaces the per-window MLP with
TS2Vec's official TSEncoder per sensor (1x1 band mixing, 10 dilated conv blocks over the 200 windows); for the
private loss's context pass the target windows are zeroed and flagged in an extra mask channel. Losses, input and
training as D377.

Results (seed 0, test R² of ln h_rel at 100 / 10 % labels; LightGBM at 1 % is a constant prediction, R² -0.004,
since 26 labelled sweeps leave no split with LightGBM's default of 20 sweeps per leaf):
- D378, LightGBM, MLP encoder (D377's configuration): all blocks 0.913 / 0.760, untrained encoder 0.907 / 0.773,
  input mean + SD 0.907 / 0.777, Paper 1's statistics 0.904 / 0.747 (ridge: 0.811, 0.751, 0.840, 0.774 at 100 %).
  Every representation reaches the same ceiling, about 0.91, under a nonlinear probe: the front end (and Paper 1's
  statistics) holds the same information about the film label, and the JEPA neither adds nor loses any; the gap
  under ridge is linear readability. Shared block alone under LightGBM 0.832.
- D379, temporal encoder: ridge all blocks 0.825 (MLP 0.811), untrained temporal encoder 0.818 (untrained MLP
  0.751); LightGBM all blocks 0.888, untrained 0.906. Within-AE separation lost on the evaluated embeddings: c_AE ~
  p_AE test 0.97, 0.94, 0.70 (MLP 0.44, 0.27), although `lin` ended at 1.05 for both sensors in training. Check on
  the saved embeddings: c_AE ~ p_AE is 0.96 on the training sweeps and 0.97 in random batches of 256 too (sum of
  squared canonical correlations 2.81 for AE alone), so the gap is between training mode and evaluation mode. Likely
  cause (not tested): TS2Vec's dropout (0.1, on the encoder's output) adds noise independent between c and p in
  training, which decorrelates low-variance directions after whitening; without dropout at evaluation those
  directions are deterministic and correlated. Shared aligned in about 4 of 8 directions (0.93, 0.85, 0.80, 0.59);
  RankMe c_AE 2.7.

## Dropout off (D380) and the window-level shared block (D381)

    uv run python studies/shared_private/jepa_herning.py wmse 8 12 linsep privsep temporal          # D380
    uv run python studies/shared_private/jepa_herning.py wmse 8 12 linsep privsep temporal window   # D381

D380: TS2Vec's output dropout off in the temporal encoder (D379's files renamed `*_temporal_dropout*`); the
information split now also at 10 % labels. D381: a window block of 4 per window, used as its deviation from the
sweep mean; AE's deviations at t-1..t+1 predict UL's at t (and the reverse) with a learned 1D convolution, W-MSE over
all windows. Judged by window-level test canonical correlations d_AE ~ d_UL (trained vs untrained vs the input's own
deviations) and a probe on the window blocks' SD per sweep, not by the film label (D378).

Results (seed 0):
- D380 (dropout off) restores the separation: c_AE ~ p_AE 0.33, 0.23 (with dropout 0.97, 0.94); RankMe c 6.1 / 6.3.
  ln h_rel ridge at 10 / 100 % labels: all blocks 0.811 / 0.825, untrained 0.815 / 0.818, input mean + SD 0.820 /
  0.840; LightGBM 0.754 / 0.875, 0.808 / 0.906, 0.777 / 0.907. Split ln h_rel at 10 %: shared 0.63, unique AE 0.03,
  unique UL 0.17 (100 %: 0.65, 0.03, 0.16). Shared aligned in about 5 of 8 (0.94, 0.86, 0.83, 0.78, 0.62, ...).
- D381 (window block): window-level test canonical correlations d_AE ~ d_UL trained 0.995, 0.989, 0.985, 0.982;
  untrained 0.32, 0.07; input deviations 0.54, 0.14, 0.09, 0.08. Window loss 1.04 → 0.04. Window blocks' SD per
  sweep: speed 0.73 (ridge). Sweep-level results as D380 (ln h_rel ridge 0.811 / 0.820). The 0.99 is suspected to be
  a position code (D382), not synchronous events.

## Position check for the window block (D382)

    uv run python studies/shared_private/jepa_herning.py wmse 8 12 linsep privsep temporal window

Adds d_AE ~ d_UL with UL from another sweep at the same window index, and the share of d's variance explained by
window position (a planted position code gives 0.89 and 0.89).

Results (seed 0): the window block is a position code. d_AE ~ d_UL trained 0.995, 0.990, 0.987, 0.983 within the
same sweep and 0.995, 0.986, 0.984, 0.980 with UL from another sweep; window position explains 0.990 (AE) and 0.989
(UL) of the test deviations' variance. The code spans the whole sweep (norm of the mean over sweeps about 0.9 at mid
sweep, up to 1.5 for AE and 2.8 for UL at the ends; the sweep-specific part about 0.09). TS2Vec's receptive field
(thousands of windows) reaches the zero padding from every window. The input's own deviations are real coupling:
0.54 within the sweep, 0.04 across sweeps; untrained encoder 0.32 vs 0.06.

## Local receptive field, interior windows (D383)

    uv run python studies/shared_private/jepa_herning.py wmse 8 12 linsep privsep temporal          # depth 3, sweep level
    uv run python studies/shared_private/jepa_herning.py wmse 8 12 linsep privsep temporal window   # + window block

Temporal encoder depth 3 (receptive field ±30 windows); the window block, its loss and its diagnostics use only the
interior windows 30..169, which cannot see the sweep's edges (checked: their outputs move exactly with a shifted
input). Depth-10 runs kept as `*_temporal_depth10*`.

Results (seed 0):
- window block (`... temporal window`): window-level test canonical correlations d_AE ~ d_UL 0.810, 0.764, 0.751,
  0.719 within the same sweep, 0.044, 0.046, 0.021, 0.017 with UL from another sweep; window position explains 0.017
  (AE) and 0.015 (UL) of the deviations' variance: no position code. References on the same interior windows: input
  deviations at lag 0 0.560, 0.149, 0.090, 0.078 (another sweep 0.027); untrained encoder 0.332, 0.032. Window loss
  1.67 → 0.81. Window blocks' SD per sweep: speed 0.36 (ridge), ln h_rel 0.03.
- sweep level with the window block: ln h_rel ridge at 10 / 100 % labels all blocks 0.834 / 0.847, untrained 0.813
  / 0.825, input mean + SD 0.820 / 0.840 (the first run with the trained blocks above the input under ridge, by
  0.01-0.014; one seed); LightGBM 0.765 / 0.899, 0.751 / 0.892, 0.777 / 0.907. Split ln h_rel at 10 %: shared 0.66,
  unique AE 0.02, unique UL 0.16. Separation holds (c ~ p AE 0.33, UL 0.41; p_AE ~ p_UL 0.29).
- depth 3 without the window block (`... temporal`): ln h_rel ridge 0.805 / 0.819, untrained 0.794 / 0.808; AE's c
  and p not separated in one direction (c_AE ~ p_AE 0.94, then 0.21; `lin` 1.84 at the end, about 0.75 expected
  under independence), UL separated (0.37).
- Checks (D384, computed in a Claude Science notebook from the saved test embeddings and the input, not in this
  script): (1) linear CCA between AE and UL input deviations with the same ±30-window context (all bands × 61 lags,
  covariances over the training sweeps' interior windows, ridge 1e-3 relative): test 0.806, 0.756, 0.685, 0.684
  (another sweep ≤ 0.036); lag-0 reproduces 0.560. The window block (0.810, 0.764, 0.751, 0.719) matches it on the
  first two directions and exceeds it by 0.035-0.066 on the third and fourth: mostly linear structure, held in 4
  dimensions instead of 1,647. (2) AE-UL cross-spectrum over the 140 interior windows (14.3 Hz resolution): the
  block's first canonical pair has its cross-power at the lowest bin (14.3 Hz; 66-68 % below 30 Hz above 1000 rpm,
  34 % below 1000 rpm), the same for every speed range; the input's own AE-UL cross-spectrum peaks near 3.8 × shaft
  frequency (43, 86, 171 Hz for median ball-pass-like 32, 89, 158 Hz). So the window block holds slow common
  fluctuations within the sweep (below about 30 Hz, not resolvable further in 70 ms), not the ball-pass modulation.
  Likely reasons (not tested): the ±30-window receptive field smooths, slow components are the most predictable,
  and the predictor's ±1-window lag cannot bridge the AE-UL phase offset of the modulation (D353).
  Correction (same day): the measure in (2) was the magnitude of each sweep's cross-periodogram, which equals the
  product of the two amplitude spectra, so it shows where both series have power, not coupling. Recomputed as
  magnitude-squared coherence over the sweeps of each speed range (|mean A B*|² / (mean |A|² mean |B|²); no
  coupling ≈ 1/n ≈ 0.005): window block 14 Hz 0.49 / 0.74 / 0.76 (<1000 / 1000-2000 / ≥2000 rpm), at the ball-pass
  frequency 0.50 (29 Hz) / 0.25 (86 Hz) / 0.66 (157 Hz), median above 100 Hz 0.01-0.02; input 14 Hz 0.25 / 0.57 /
  0.53, at ball pass 0.31 / 0.18 / 0.20, median above 100 Hz 0.05-0.16. So the block holds mostly slow common
  fluctuations by power, but its ball-pass component is coupled more consistently than the input's (0.66 vs 0.20
  above 2000 rpm); the input's own phase-consistent coupling is strongest at the lowest bin, not at the ball pass.
