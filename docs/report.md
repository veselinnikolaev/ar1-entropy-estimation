# Observation Frequency and Entropy Estimation for a Gaussian AR(1) Process

**Research report**

**Author:** Veselin Petrov Nikolaev  
**Supervisor:** Tatiana Petrova  
**Programme:** BSP3, University of Luxembourg

> **Status.** The estimator implemented in the repository is the formula prescribed for the project in the research notes (Part G, Eq. 34). This revision adds the matched-IID comparison and an IID \(N(0,1)\) sanity check, together with the tests that cover them; the estimator formula and the committed summary CSVs are unchanged.

---

## Abstract

This report studies how the frequency of recorded observations affects nonparametric entropy estimation for a stationary Gaussian AR(1) process. The process is chosen because its marginal distribution is Gaussian with known differential entropy, and because recording every \(k\)-th observation produces another Gaussian AR(1) process with the same marginal distribution. Consequently, the true marginal entropy is constant across all dependence strengths and thinning intervals considered. Any change in estimation error is therefore an estimation effect, not a change in the target quantity.

The implemented estimator is a one-dimensional Kozachenko–Leonenko (KL) nearest-neighbour estimator with \(k_{\mathrm{nn}}=4\), applied to 500 trajectories per cell over grids of \(\phi\in\{0,0.5,0.9,0.99\}\) and \(k\in\{1,2,5,10,20,50\}\). Two designs are compared: a fixed retained sample size of 1,000 points and a fixed simulation length of 20,000 time steps. Independent Gaussian samples of matching retained size provide controls, and three full-grid seeded replications are available.

At fixed retained sample size, thinning substantially reduces both bias and dispersion when dependence is strong: for \(\phi=0.99\), the seed-0 RMSE falls from 0.2735 at \(k=1\) to 0.0398 at \(k=50\), at the cost of increasing the simulated series from 1,000 to 50,000 observations. At fixed simulation length, thinning does not improve RMSE in this grid: the loss of retained observations offsets the reduction in dependence, and for \(\phi=0.99\) the RMSE remains between 0.0501 and 0.0633. These numerical conclusions are conditional on the implemented estimator, which is the formula prescribed in the research notes (Part G, Eq. 34), and on the \(k_{\mathrm{nn}}=4\) neighbourhood size held fixed throughout.

---

## 1. Research question and motivation

The frequency at which a continuous-time or finely sampled process is recorded is a basic experimental design choice. Recording every \(k\)-th observation, or *thinning*, reduces temporal dependence in the retained series, but it also discards data. The central question of this project is:

> When the true marginal entropy is held constant, does recording less frequently improve or worsen nearest-neighbour entropy estimation, and how does the answer depend on the strength of dependence and on what is held fixed?

A controlled Gaussian AR(1) process makes this question answerable. The marginal distribution, and therefore the marginal differential entropy, is known exactly. Thinning preserves the Gaussian marginal distribution while changing the autocorrelation. This separates two effects that are usually confounded in empirical data: the effect of dependence and the effect of sample size.

The target of the experiment is the **marginal** differential entropy \(h(X)\), not the process entropy rate. A one-dimensional estimator applied to scalar observations cannot estimate the entropy rate without a delay embedding. This distinction is important for interpreting the results: the true value of \(h(X)\) does not change when \(\phi\) or \(k\) changes.

---

## 2. Model, stationarity and entropy

### 2.1 Gaussian AR(1) model

The process is

\[
X_t=\phi X_{t-1}+\varepsilon_t,
\qquad
\varepsilon_t\sim\mathcal N(0,s^2),
\qquad
|\phi|<1,
\]

with \(X_0\sim\mathcal N(0,\sigma^2)\) and

\[
s^2=\sigma^2(1-\phi^2).
\]

The intercept is set to zero without loss of generality: a constant shift changes neither the differential entropy nor the autocovariance structure. The implementation in `src/generator.py` initialises \(X_0\) from \(\mathcal N(0,\sigma^2)\) rather than from a fixed value, so the process starts in its stationary distribution and no burn-in period is required.

### 2.2 Preservation of the Gaussian marginal distribution

The marginal distribution remains \(\mathcal N(0,\sigma^2)\) for every \(t\ge 0\). The argument is by induction.

- **Base case.** \(X_0\sim\mathcal N(0,\sigma^2)\) by construction.
- **Inductive step.** Suppose \(X_{t-1}\sim\mathcal N(0,\sigma^2)\). Since \(\varepsilon_t\) is independent of \(X_{t-1}\), the random variable \(X_t=\phi X_{t-1}+\varepsilon_t\) is a linear combination of independent Gaussian variables, hence Gaussian. Its mean is

\[
\mathbb E[X_t]=\phi\,\mathbb E[X_{t-1}]+\mathbb E[\varepsilon_t]=0,
\]

and its variance is

\[
\operatorname{Var}(X_t)
=\phi^2\operatorname{Var}(X_{t-1})+\operatorname{Var}(\varepsilon_t)
=\phi^2\sigma^2+\sigma^2(1-\phi^2)
=\sigma^2.
\]

Therefore \(X_t\sim\mathcal N(0,\sigma^2)\) for all \(t\ge 0\). This is the reason the marginal entropy is known exactly and remains constant as \(\phi\) changes.

### 2.3 Thinning preserves the Gaussian marginal distribution

Let

\[
Y_j=X_{jk},\qquad j=0,1,2,\dots
\]

be the series obtained by retaining every \(k\)-th observation. Unrolling the AR(1) recursion over \(k\) steps gives

\[
X_{t+k}
=\phi^k X_t+\sum_{i=0}^{k-1}\phi^i\varepsilon_{t+k-i}.
\]

Setting \(t=(j-1)k\) yields

\[
Y_j=\phi^k Y_{j-1}+W_j,
\qquad
W_j=\sum_{i=0}^{k-1}\phi^i\varepsilon_{jk-i}.
\]

The innovation \(W_j\) is a linear combination of independent zero-mean Gaussian variables, so it is Gaussian with mean zero. Its variance is

\[
\operatorname{Var}(W_j)
=s^2\sum_{i=0}^{k-1}\phi^{2i}
=\sigma^2(1-\phi^2)\frac{1-\phi^{2k}}{1-\phi^2}
=\sigma^2(1-\phi^{2k}).
\]

Moreover, \(W_j\) depends only on innovations after time \((j-1)k\), while \(Y_{j-1}=X_{(j-1)k}\) depends only on the initial state and earlier innovations. The two are therefore independent. Hence \(Y_j\) is a stationary AR(1) process with autoregressive parameter

\[
\psi=\phi^k
\]

and innovation variance \(\sigma^2(1-\phi^{2k})\). Its marginal distribution is still \(\mathcal N(0,\sigma^2)\). This is the key structural result: **thinning changes dependence but not the marginal law, and therefore not the marginal entropy.** When \(\phi=0\), the thinned series is i.i.d. Gaussian for every \(k\).

### 2.4 Marginal entropy and dependence

For \(X\sim\mathcal N(0,\sigma^2)\), the differential entropy is

\[
h(X)
=-\int_{\mathbb R} f_X(x)\ln f_X(x)\,dx
=\frac12\ln\!\left(2\pi e\sigma^2\right).
\]

With \(\sigma=1\), this is

\[
h(X)=\frac12\ln(2\pi e)\approx 1.41894\ \text{nats}.
\]

The value is independent of \(\phi\) and \(k\). By contrast, the process entropy rate is

\[
h'(X)=\frac12\ln\!\left(2\pi e\sigma^2(1-\phi^2)\right),
\]

which does depend on \(\phi\). The one-dimensional estimator used here targets \(h(X)\), not \(h'(X)\).

The dependence structure is summarised by the autocorrelation and integrated autocorrelation time:

\[
\rho(m)=\phi^{|m|},
\qquad
\rho_Y(m)=\phi^{k|m|},
\]

\[
\tau_{\mathrm{int}}(k)=1+2\sum_{m\ge 1}\phi^{km}
=\frac{1+\phi^k}{1-\phi^k},
\qquad
N_{\mathrm{eff}}(k)=\frac{N}{\tau_{\mathrm{int}}(k)}.
\]

This is the standard integrated autocorrelation time of a stationary sequence [@wolff2004]: the sum of the autocorrelation over all lags, normalised so that independent observations have \(\tau_{\mathrm{int}}=1\). The quantity \(N_{\mathrm{eff}}\) is a useful heuristic for how much independent information a retained sample of size \(N\) contains. It is not an exact finite-sample variance formula for the KL statistic, but it explains the direction of the experimental results.

---

## 3. Experimental design

The full experiment is a crossed grid over dependence strength \(\phi\) and thinning interval \(k\), run under two constraints. Table 1 summarises the design.

**Table 1.** Experimental design. The experiment is a crossed grid over dependence strength \(\phi\) and thinning interval \(k\), run under two constraints.

| Design element | Value |
|---|---|
| Dependence strength | \(\phi\in\{0,0.5,0.9,0.99\}\) |
| Thinning interval | \(k\in\{1,2,5,10,20,50\}\) |
| Marginal scale | \(\sigma=1\) |
| Estimator | one-dimensional KL, \(k_{\mathrm{nn}}=4\) |
| Fixed retained sample size (`fixed_n`) | \(N_{\mathrm{ret}}=1{,}000\), simulate \(L=N_{\mathrm{ret}}k\) |
| Fixed simulation length (`fixed_L`) | \(L=20{,}000\), retain \(N_{\mathrm{ret}}=L/k\) |
| IID control | independent \(\mathcal N(0,1)\) sample of the same retained size, per trajectory |
| Trajectories per cell | \(R=500\) |
| Committed full-grid seeds | 0, 1, 2 |
| Figures in this report | seed 0 |

In the `fixed_n` design, the estimator always sees 1,000 retained points. The simulated series length grows with \(k\): \(L=1{,}000\) at \(k=1\) and \(L=50{,}000\) at \(k=50\). This design isolates the effect of dependence at a fixed estimation sample size, but it does not hold simulation cost fixed.

In the `fixed_L` design, every cell simulates exactly 20,000 time steps. The retained sample size falls as \(k\) grows: \(N_{\mathrm{ret}}=20{,}000\) at \(k=1\), \(10{,}000\) at \(k=2\), \(4{,}000\) at \(k=5\), \(2{,}000\) at \(k=10\), \(1{,}000\) at \(k=20\), and \(400\) at \(k=50\). This design holds the recording window fixed, but the estimator sees fewer observations as thinning becomes more aggressive.

For every AR(1) trajectory, an independent Gaussian sample of the same length is generated and passed through the same estimator. This IID control is not a second target: it is a finite-sample reference for the same \(h(X)\). Because the control distribution does not depend on \(\phi\), the figure code averages the control over \(\phi\) for display.

Three complete full-grid runs are committed, with seeds 0, 1 and 2. Each run contains \(R=500\) trajectories for every design/\(\phi\)/\(k\) cell. The per-cell random-number streams are spawned from `SeedSequence(seed)`, so each run is reproducible and the cells are independent. The figures and tables below use seed 0; seeds 1 and 2 are used as independent replication checks.

For seed 0, every trajectory estimate is stored beside the summary CSV in a compressed NPZ file, together with the retained-sample variance and the Gaussian plug-in error defined in Section 5.5. The summary CSV format is unchanged; the NPZ is an additional audit and resampling input for `src/analysis.py`.

A smaller `quick` output is also present in `results/quick_kl_k4/seed0/`, but it uses \(R=20\), two values of \(\phi\) and two values of \(k\). It is not used for any inferential claim in this report.

---

## 4. Estimation methodology and validation

### 4.1 Estimator definition

The project notes define the estimator in Part G, Eq. (34). The repository implements that formula directly for this project. The one-dimensional Kozachenko–Leonenko form [@kozachenko1987] is the same construction, with the \(k\)-nearest-neighbour convention of Kraskov, Stögbauer and Grassberger [@kraskov2004], specialised to the notes' one-dimensional case.

### 4.2 One-dimensional KL estimator (Eq. 34)

For scalar observations \(Y_1,\dots,Y_N\), the implemented estimator is

\[
\boxed{
\hat h_{\mathrm{KL}}(Y_1,\dots,Y_N)
=
\psi(N)-\psi(k_{\mathrm{nn}})+\ln 2
+\frac{1}{N}\sum_{i=1}^{N}\ln \rho_i
}
\]

where:

- \(N\) is the number of retained scalar observations. The implementation requires \(N>k_{\mathrm{nn}}\).
- \(k_{\mathrm{nn}}\) is the number of nearest neighbours. Eq. (34) is evaluated with the same \(k_{\mathrm{nn}}=4\) for every thinning interval \(k\in\{1,2,5,10,20,50\}\), in both designs and for both the AR(1) and IID series. The value is stored in each run's metadata JSON; nothing in the runner varies it per interval.
- \(\rho_i=\left|Y_i-Y_{(i;k_{\mathrm{nn}})}\right|\) is the Euclidean distance from \(Y_i\) to its \(k_{\mathrm{nn}}\)-th nearest neighbour in the sample, **excluding the point itself**. In one dimension the Euclidean distance is simply the absolute difference.
- \(\psi(z)=\Gamma'(z)/\Gamma(z)\) is the digamma function.
- \(\ln\) is the natural logarithm, so the estimate is in nats.
- The constant \(\ln 2\) is the one-dimensional unit-ball volume term in the KL construction.

The implementation in `src/estimator.py` obtains the distances with

```python
cKDTree(pts).query(pts, k=k_nn + 1)[0][:, -1]
```

The query returns the point itself at distance zero plus the \(k_{\mathrm{nn}}\) nearest neighbours; taking the last column therefore gives the \(k_{\mathrm{nn}}\)-th neighbour distance excluding self. Distances are floored at \(10^{-12}\) before the logarithm to avoid \(\ln 0\) for exact duplicates. The estimator uses only the scalar values, not their time order, and therefore estimates marginal entropy rather than entropy rate.

### 4.3 Error metrics

For trajectory \(r\), let \(\hat h_r\) be the estimate and \(h\) the known marginal entropy. The error is \(e_r=\hat h_r-h\). The reported summaries are

\[
\text{bias}=\frac{1}{R}\sum_{r=1}^{R}e_r,
\qquad
\text{RMSE}=\sqrt{\frac{1}{R}\sum_{r=1}^{R}e_r^2},
\qquad
\text{std}=\sqrt{\frac{1}{R-1}\sum_{r=1}^{R}\left(e_r-\bar e\right)^2}.
\]

The reported std is the sample standard deviation with denominator \(R-1\) (`ddof=1`); bootstrap resamples and the retained-sample variance \(s^2\) of Section 5.5 use the same convention. A negative bias means the estimator underestimates the true entropy. With these conventions \(\text{RMSE}^2=\text{bias}^2+\frac{R-1}{R}\,\text{std}^2\), so \(\text{RMSE}^2=\text{bias}^2+\text{std}^2\) is not an exact identity (the factor is 0.998 at \(R=500\)); no conclusion relies on it. Bias carries the analytic 95% interval

\[
\pm 1.96\,\frac{\text{std}}{\sqrt{R}}.
\]

RMSE and std carry percentile-bootstrap 95% intervals from \(B=2{,}000\) resamples of the 500 trajectory errors with a fixed seed, computed by `src/analysis.py`. They are shown in Figures 1–2 and reported for the key cells in Table 4.

### 4.4 Validation performed

The current test suite passes in full: `uv run pytest -q` reports **all tests pass**. The checks most relevant to this report are:

- A hand-computed \(N=8\), \(k_{\mathrm{nn}}=4\) example checks Eq. (34) term by term, including the \(\ln 2\) volume term and the four nearest-neighbour distances.
- An IID \(N(0,1)\) test with \(n=1000\) recovers \(h=1.41894\) within \(0.01\) nats at the sample size used by the experiment, with a reproducible seed.
- A neighbourhood-size test confirms that every AR(1) and IID estimate in a grid over \(k\in\{1,2,5\}\) and both designs receives the same configured \(k_{\mathrm{nn}}=4\).
- A hand-computed \(N=5\), \(k_{\mathrm{nn}}=1\) example reproduces the formula exactly.
- KD-tree distances match a brute-force nearest-neighbour calculation for \(k_{\mathrm{nn}}\in\{1,3,4\}\).
- On 200,000 i.i.d. Gaussian draws, the estimate is within 0.02 nats of the theoretical entropy for \(\sigma\in\{0.5,1,2\}\).
- Shift invariance and the scale rule \(\hat h(aY)=\hat h(Y)+\ln a\) hold to numerical tolerance.
- The generator reproduces the stationary variance, the lag-1 and lag-5 autocorrelations, and the thinned lag-1 autocorrelation \(\phi^k\).
- The `lfilter` generator equals a plain Python recursion \(X_t=\phi X_{t-1}+\varepsilon_t\) draw-for-draw for \(\phi\in\{0,0.5,-0.9,0.99\}\).
- Thinning returns exactly \(N\) points when \(L=Nk\); the `fixed_L` design rejects a step that does not divide \(L\).
- Invalid generator arguments (\(n<1\), \(|\phi|\ge 1\), \(\sigma\le 0\)) raise `ValueError`, as does non-finite estimator input; duplicated values fall back to the \(10^{-12}\) distance floor instead of producing \(-\infty\).
- The \(\phi=0\) control shows no detectable difference between the AR(1) and IID estimates beyond four standard errors.
- Re-running the grid with the same seed reproduces the same summary table exactly.
- A dummy estimator registered under a test name receives only the retained one-dimensional values and its name is recorded in the results file.
- The bootstrap interval routine returns the stored point estimates, contains them inside its intervals and is reproducible for a fixed seed.

The read-only result validator reports `validated 4 CSV file(s)` and `no findings`; the derived bootstrap and diagnostics tables are excluded from summary validation because they do not carry the summary schema. The two figures are now generated with percentile-bootstrap error bars for RMSE and standard deviation, so they differ from the earlier committed PNGs by design. Regenerating them from `results/full_kl_k4/seed0/full_kl_k4_seed0.csv` and `results/full_kl_k4/seed0/full_kl_k4_seed0_bootstrap.csv` reproduces the current files.

These checks validate the implementation and its IID behaviour. They do not establish that the estimator is unbiased under dependent sampling; that is precisely what the experiments measure.

---

## 5. Results

All values in this section are in nats. The true value is \(h(X)=1.41894\) for every cell. Negative bias means underestimation. Unless stated otherwise, tables use `results/full_kl_k4/seed0/full_kl_k4_seed0.csv` and seed 0; the per-trajectory file `results/full_kl_k4/seed0/full_kl_k4_seed0_trajectories.npz` supplies the bootstrap intervals and the plug-in diagnostic. Figures use the same seed.

### 5.1 Fixed retained sample size

Table 2 reports bias and RMSE for the `fixed_n` design. Each cell is `bias / RMSE`.

**Table 2.** `fixed_n` design, seed 0: bias and RMSE in nats. \(N_{\mathrm{ret}}=1{,}000\) in every cell; the simulated length is \(L=1{,}000k\). Source: `results/full_kl_k4/seed0/full_kl_k4_seed0.csv`.

| \(\phi\) | \(k=1\) | \(k=2\) | \(k=5\) | \(k=10\) | \(k=20\) | \(k=50\) |
|---|---|---|---|---|---|---|
| 0.0 | -0.0016 / 0.0301 | -0.0060 / 0.0314 | -0.0056 / 0.0312 | -0.0047 / 0.0302 | -0.0036 / 0.0305 | -0.0045 / 0.0319 |
| 0.5 | -0.0044 / 0.0360 | -0.0033 / 0.0330 | -0.0050 / 0.0304 | -0.0051 / 0.0319 | -0.0014 / 0.0313 | -0.0020 / 0.0306 |
| 0.9 | -0.0208 / 0.0737 | -0.0097 / 0.0549 | -0.0051 / 0.0379 | 0.0002 / 0.0321 | -0.0040 / 0.0322 | -0.0037 / 0.0307 |
| 0.99 | -0.2090 / 0.2735 | -0.1081 / 0.1737 | -0.0474 / 0.1050 | -0.0223 / 0.0767 | -0.0095 / 0.0552 | -0.0074 / 0.0398 |

The \(\phi=0\) row is the control: the AR(1) process is i.i.d. Gaussian, and bias and RMSE are at the same level as the IID controls (RMSE approximately 0.030–0.032 for \(N=1000\)). At \(\phi=0.5\), dependence is weak after thinning: \(k=1\) is slightly worse (RMSE 0.0360), but from \(k=2\) onward the RMSE is already close to the IID level.

The effect of dependence is much clearer at \(\phi=0.9\) and \(\phi=0.99\). For \(\phi=0.9\), the RMSE falls from 0.0737 at \(k=1\) to 0.0549 at \(k=2\), 0.0379 at \(k=5\), and approximately 0.032 at \(k=10\) and beyond, essentially the IID level. For \(\phi=0.99\), the improvement continues across the whole grid: RMSE 0.2735, 0.1737, 0.1050, 0.0767, 0.0552 and 0.0398 for \(k=1,2,5,10,20,50\). The bias falls from \(-0.2090\) to \(-0.0074\), a reduction of about 28-fold, while RMSE falls about sevenfold.

This improvement is not free. In `fixed_n`, increasing \(k\) from 1 to 50 increases the simulated series length from 1,000 to 50,000. The estimator always sees 1,000 points, but the data-generation cost grows linearly with \(k\).

### 5.2 Fixed simulation length

Table 3 reports the same summaries for the `fixed_L` design. The row labelled \(N_{\mathrm{ret}}\) shows how many observations survive thinning.

**Table 3.** `fixed_L` design, seed 0: bias and RMSE in nats. The total simulated length is \(L=20{,}000\) in every cell; the retained sample size is \(N_{\mathrm{ret}}=L/k\). Source: `results/full_kl_k4/seed0/full_kl_k4_seed0.csv`.

| \(\phi\) | \(k=1\) | \(k=2\) | \(k=5\) | \(k=10\) | \(k=20\) | \(k=50\) |
|---|---|---|---|---|---|---|
| \(N_{\mathrm{ret}}\) | 20,000 | 10,000 | 4,000 | 2,000 | 1,000 | 400 |
| 0.0 | -0.0006 / 0.0070 | -0.0001 / 0.0095 | -0.0004 / 0.0153 | -0.0005 / 0.0227 | -0.0024 / 0.0302 | -0.0051 / 0.0492 |
| 0.5 | 0.0002 / 0.0083 | -0.0004 / 0.0097 | 0.0001 / 0.0142 | -0.0025 / 0.0223 | -0.0005 / 0.0310 | -0.0061 / 0.0508 |
| 0.9 | -0.0022 / 0.0154 | -0.0014 / 0.0158 | -0.0014 / 0.0189 | -0.0001 / 0.0236 | -0.0015 / 0.0306 | -0.0081 / 0.0511 |
| 0.99 | -0.0134 / 0.0501 | -0.0153 / 0.0529 | -0.0195 / 0.0529 | -0.0141 / 0.0554 | -0.0125 / 0.0566 | -0.0131 / 0.0633 |

The \(\phi=0\) row isolates the finite-sample effect. With no dependence, the RMSE rises monotonically from 0.0070 at \(N_{\mathrm{ret}}=20{,}000\) to 0.0492 at \(N_{\mathrm{ret}}=400\). This is the cost of discarding observations.

At \(\phi=0.5\) and \(\phi=0.9\), the AR(1) RMSE is above the matched IID control at small \(k\), but the dominant effect as \(k\) grows is the shrinking retained sample. For \(\phi=0.9\), the AR(1) RMSE is 0.0154 at \(k=1\) versus the \(\phi\)-specific IID control of 0.0068, and 0.0511 at \(k=50\) versus the \(\phi\)-specific IID control of 0.0485. There is no net RMSE improvement from thinning under fixed length.

The \(\phi=0.99\) row is the most important for the research question. Bias remains negative and does not vanish: it is between \(-0.0195\) and \(-0.0125\) across the grid. RMSE is 0.0501 at \(k=1\), 0.0529 at \(k=2\) and \(k=5\), 0.0554 at \(k=10\), 0.0566 at \(k=20\), and 0.0633 at \(k=50\). Thinning reduces the *dependence excess* (the difference between the AR(1) RMSE and the matched IID RMSE): 0.0501 versus the \(\phi\)-specific IID control of 0.0072 at \(k=1\), but 0.0633 versus its 0.0502 at \(k=50\). The IID baseline nevertheless rises so much from the smaller sample that the net RMSE does not improve.

### 5.3 Bootstrap uncertainty

Table 4 reports percentile-bootstrap 95% intervals for RMSE and for the across-trajectory standard deviation in the key cells. The intervals are conditional on the 500 trajectories in seed 0: they describe sampling variability of the reported summaries, not uncertainty about the simulation design or the estimator formula. For \(\phi=0.99\) under `fixed_n`, the RMSE interval at \(k=1\) is \([0.2600,0.2870]\) and at \(k=50\) it is \([0.0375,0.0423]\); the two intervals do not overlap, so the improvement is not a resampling artefact. Under `fixed_L` the \(\phi=0.99\) RMSE intervals overlap across most of the grid, consistent with the absence of a net improvement.

**Table 4.** Key cells, seed 0: RMSE and across-trajectory standard deviation of the error (nats) with percentile-bootstrap 95% intervals (\(B=2{,}000\) resamples, fixed seed). AR(1) trajectories only. Source: `results/full_kl_k4/seed0/full_kl_k4_seed0_bootstrap.csv`.

| Design | \(\phi\) | \(k\) | RMSE | 95% interval | std | 95% interval |
|---|---|---|---|---|---|---|
| fixed_n | 0.90 | 1 | 0.0737 | [0.0696, 0.0780] | 0.0708 | [0.0666, 0.0747] |
|  |  | 2 | 0.0549 | [0.0516, 0.0585] | 0.0541 | [0.0508, 0.0576] |
|  |  | 5 | 0.0379 | [0.0356, 0.0402] | 0.0376 | [0.0353, 0.0399] |
|  |  | 10 | 0.0321 | [0.0300, 0.0342] | 0.0321 | [0.0300, 0.0342] |
|  |  | 20 | 0.0322 | [0.0302, 0.0340] | 0.0320 | [0.0301, 0.0337] |
|  |  | 50 | 0.0307 | [0.0289, 0.0324] | 0.0305 | [0.0288, 0.0322] |
| fixed_n | 0.99 | 1 | 0.2735 | [0.2600, 0.2870] | 0.1765 | [0.1649, 0.1876] |
|  |  | 2 | 0.1737 | [0.1634, 0.1841] | 0.1361 | [0.1272, 0.1447] |
|  |  | 5 | 0.1050 | [0.0983, 0.1116] | 0.0938 | [0.0875, 0.1000] |
|  |  | 10 | 0.0767 | [0.0719, 0.0815] | 0.0734 | [0.0689, 0.0778] |
|  |  | 20 | 0.0552 | [0.0520, 0.0583] | 0.0544 | [0.0512, 0.0575] |
|  |  | 50 | 0.0398 | [0.0375, 0.0423] | 0.0391 | [0.0367, 0.0416] |
| fixed_L | 0.90 | 1 | 0.0154 | [0.0144, 0.0164] | 0.0152 | [0.0143, 0.0162] |
|  |  | 2 | 0.0158 | [0.0148, 0.0168] | 0.0158 | [0.0148, 0.0167] |
|  |  | 5 | 0.0189 | [0.0178, 0.0200] | 0.0188 | [0.0177, 0.0199] |
|  |  | 10 | 0.0236 | [0.0222, 0.0250] | 0.0236 | [0.0222, 0.0250] |
|  |  | 20 | 0.0306 | [0.0288, 0.0324] | 0.0306 | [0.0288, 0.0323] |
|  |  | 50 | 0.0511 | [0.0479, 0.0541] | 0.0505 | [0.0472, 0.0534] |
| fixed_L | 0.99 | 1 | 0.0501 | [0.0471, 0.0532] | 0.0483 | [0.0454, 0.0512] |
|  |  | 2 | 0.0529 | [0.0497, 0.0561] | 0.0507 | [0.0476, 0.0539] |
|  |  | 5 | 0.0529 | [0.0500, 0.0559] | 0.0492 | [0.0459, 0.0524] |
|  |  | 10 | 0.0554 | [0.0518, 0.0592] | 0.0536 | [0.0501, 0.0573] |
|  |  | 20 | 0.0566 | [0.0530, 0.0604] | 0.0553 | [0.0517, 0.0589] |
|  |  | 50 | 0.0633 | [0.0595, 0.0671] | 0.0620 | [0.0582, 0.0657] |

### 5.4 Figures

![Fixed retained sample size: bias, RMSE and standard deviation versus thinning step k for the KL estimator, seed 0, with bootstrap intervals.](../figures/fixed_n_kl.png)

**Figure 1.** `fixed_n` design, seed 0. The three panels show bias with a 95% confidence interval, RMSE on a log scale with percentile-bootstrap 95% intervals, and the standard deviation across trajectories on a log scale with the same bootstrap intervals. Coloured curves are AR(1) trajectories for different \(\phi\); the dashed black curve is the IID control averaged over \(\phi\). The horizontal axis is the thinning step \(k\) on a log scale. Source: `figures/fixed_n_kl.png`, generated from `results/full_kl_k4/seed0/full_kl_k4_seed0.csv` and `results/full_kl_k4/seed0/full_kl_k4_seed0_bootstrap.csv`.

![Fixed simulation length: bias, RMSE and standard deviation versus thinning step k for the KL estimator, seed 0, with bootstrap intervals.](../figures/fixed_L_kl.png)

**Figure 2.** `fixed_L` design, seed 0. The panel structure is the same as Figure 1; RMSE and standard deviation carry percentile-bootstrap 95% intervals. Because the retained sample size falls as \(k\) grows, the IID control rises with \(k\); the AR(1) curves for moderate dependence follow that finite-sample cost rather than improving. Source: `figures/fixed_L_kl.png`, generated from `results/full_kl_k4/seed0/full_kl_k4_seed0.csv` and `results/full_kl_k4/seed0/full_kl_k4_seed0_bootstrap.csv`.

Figure 1 shows the fixed-\(N\) pattern clearly: for \(\phi=0.99\), both bias and RMSE decrease monotonically as \(k\) increases, and the curve moves toward the IID control. The same qualitative pattern is visible for \(\phi=0.9\), but most of the gain is already obtained by \(k=10\). For \(\phi=0\) and \(0.5\), the curves are essentially flat at the IID level.

Figure 2 shows the opposite trade-off. The dashed IID control rises steeply as \(k\) increases because fewer observations are retained. The AR(1) curves for \(\phi=0.5\) and \(0.9\) largely track that finite-sample cost. For \(\phi=0.99\), the AR(1) curve is far above the IID control at \(k=1\), but the gap narrows as dependence is reduced; meanwhile the control itself rises, so the net RMSE does not improve.

### 5.5 Plug-in diagnostic

A simple diagnostic decomposes the mean KL error into a part carried by the retained-sample variance and a remainder. For each trajectory, define

\[
e_{\mathrm{plug}}=\frac12\ln\!\left(2\pi e\,s^2\right)-h,
\]

with \(s^2\) computed from the retained values using `ddof=1`; the summary std uses the same convention. This is the error the Gaussian entropy formula would make if \(s^2\) were plugged in for the unknown variance. It is not the KL estimator and does not use nearest-neighbour distances.

Table 5 reports the decomposition for the `fixed_n` design at \(\phi=0.9\) and \(0.99\). Both shares are ratios to the mean KL error, \(\pi_{\mathrm{plug}}=\bar e_{\mathrm{plug}}/\bar e\) and \(\pi_{\mathrm{res}}=(\bar e-\bar e_{\mathrm{plug}})/\bar e\), so they sum to one by construction. At \(\phi=0.99\), \(k=1\), the plug-in term reproduces about 65% of the mean error (\(\pi_{\mathrm{plug}}=0.65\)) and the residual share is 0.35; at \(k=50\) the split is 0.76 and 0.24. At \(\phi=0.9\), \(k=1\), the split is 0.61 and 0.39. Shares are omitted where \(\bar e\) is within rounding of zero.

The decomposition says that for `fixed_n` at \(\phi=0.99\), most of the negative bias is accounted for by the retained-sample variance falling short of \(\sigma^2\): the Gaussian formula with \(s^2\) plugged in is already negative on average, and its mean error is the larger part of the KL error. The smaller residual may reflect nearest-neighbour clustering, sampling noise and the difference between the Gaussian plug-in functional and the KL functional. This is a decomposition of the mean error into two computable terms, not a causal proof: \(s^2\) is itself depressed by positive autocorrelation, so the two terms are not independent mechanisms. The diagnostic is also restricted to `fixed_n`, where the retained sample size is constant; it does not explain the `fixed_L` pattern, where \(N\) changes with \(k\).

**Table 5.** Gaussian plug-in diagnostic for the `fixed_n` design, seed 0, AR(1) trajectories. Mean KL error \(\bar e\), mean plug-in error \(\bar e_{\mathrm{plug}}\), residual \(\bar e-\bar e_{\mathrm{plug}}\), plug-in share \(\pi_{\mathrm{plug}}=\bar e_{\mathrm{plug}}/\bar e\), and residual share \(\pi_{\mathrm{res}}=(\bar e-\bar e_{\mathrm{plug}})/\bar e\). The two shares sum to one by construction; both are omitted where \(\bar e\) is within rounding of zero. Source: `results/full_kl_k4/seed0/full_kl_k4_seed0_diagnostics.csv`.

| \(\phi\) | \(k\) | \(\bar e\) | \(\bar e_{\mathrm{plug}}\) | residual | \(\pi_{\mathrm{plug}}\) | \(\pi_{\mathrm{res}}\) |
|---|---|---|---|---|---|---|
| 0.90 | 1 | -0.0208 | -0.0127 | -0.0081 | 0.61 | 0.39 |
|  | 2 | -0.0097 | -0.0045 | -0.0053 | 0.46 | 0.54 |
|  | 5 | -0.0051 | -0.0024 | -0.0027 | 0.47 | 0.53 |
|  | 10 | 0.0002 | 0.0008 | -0.0007 | -- | -- |
|  | 20 | -0.0040 | -0.0013 | -0.0027 | 0.32 | 0.68 |
|  | 50 | -0.0037 | -0.0013 | -0.0024 | 0.35 | 0.65 |
| 0.99 | 1 | -0.2090 | -0.1354 | -0.0736 | 0.65 | 0.35 |
|  | 2 | -0.1081 | -0.0662 | -0.0419 | 0.61 | 0.39 |
|  | 5 | -0.0474 | -0.0293 | -0.0181 | 0.62 | 0.38 |
|  | 10 | -0.0223 | -0.0135 | -0.0088 | 0.60 | 0.40 |
|  | 20 | -0.0095 | -0.0058 | -0.0037 | 0.61 | 0.39 |
|  | 50 | -0.0074 | -0.0056 | -0.0018 | 0.76 | 0.24 |

### 5.6 Replication stability

The three full-grid seeds reproduce the same qualitative pattern. For the most extreme cell, `fixed_n` with \(\phi=0.99\) and \(k=1\), the bias across seeds 0, 1 and 2 is \(-0.2090\), \(-0.2124\) and \(-0.2138\), and the RMSE is 0.2735, 0.2848 and 0.2725. At the other end of the same design, \(k=50\), the bias is between \(-0.0074\) and \(-0.0039\) and the RMSE is between 0.0389 and 0.0398. For `fixed_L` at \(\phi=0.99\), the \(k=1\) RMSE is between 0.0483 and 0.0531, and the \(k=50\) RMSE is between 0.0633 and 0.0651. The conclusions are therefore not an artefact of a single seed. Table 6 gives the mean and the min–max range across the three seeds for all key cells.

**Table 6.** Key cells across seeds 0, 1 and 2: mean bias and mean RMSE (nats) with the min–max range over the three seeds. AR(1) trajectories only. Source: `results/full_kl_k4/seed0/full_kl_k4_seed0.csv`, `results/full_kl_k4/seed1/full_kl_k4_seed1.csv` and `results/full_kl_k4/seed2/full_kl_k4_seed2.csv`.

| Design | \(\phi\) | \(k\) | Bias mean | [min, max] | RMSE mean | [min, max] |
|---|---|---|---|---|---|---|
| fixed_n | 0.90 | 1 | -0.0210 | [-0.0215, -0.0207] | 0.0751 | [0.0737, 0.0761] |
|  |  | 2 | -0.0086 | [-0.0097, -0.0080] | 0.0532 | [0.0513, 0.0549] |
|  |  | 5 | -0.0058 | [-0.0061, -0.0051] | 0.0382 | [0.0379, 0.0384] |
|  |  | 10 | -0.0023 | [-0.0039, 0.0002] | 0.0323 | [0.0321, 0.0326] |
|  |  | 20 | -0.0024 | [-0.0040, -0.0010] | 0.0309 | [0.0300, 0.0322] |
|  |  | 50 | -0.0026 | [-0.0037, -0.0016] | 0.0309 | [0.0307, 0.0313] |
| fixed_n | 0.99 | 1 | -0.2117 | [-0.2138, -0.2090] | 0.2769 | [0.2725, 0.2848] |
|  |  | 2 | -0.1118 | [-0.1185, -0.1081] | 0.1779 | [0.1737, 0.1843] |
|  |  | 5 | -0.0487 | [-0.0510, -0.0474] | 0.1069 | [0.1050, 0.1096] |
|  |  | 10 | -0.0205 | [-0.0223, -0.0193] | 0.0745 | [0.0717, 0.0767] |
|  |  | 20 | -0.0094 | [-0.0110, -0.0077] | 0.0554 | [0.0541, 0.0569] |
|  |  | 50 | -0.0062 | [-0.0074, -0.0039] | 0.0394 | [0.0389, 0.0398] |
| fixed_L | 0.90 | 1 | -0.0015 | [-0.0022, -0.0004] | 0.0160 | [0.0154, 0.0165] |
|  |  | 2 | -0.0011 | [-0.0014, -0.0006] | 0.0162 | [0.0158, 0.0168] |
|  |  | 5 | -0.0014 | [-0.0019, -0.0008] | 0.0192 | [0.0189, 0.0197] |
|  |  | 10 | -0.0017 | [-0.0026, -0.0001] | 0.0241 | [0.0236, 0.0246] |
|  |  | 20 | -0.0029 | [-0.0046, -0.0015] | 0.0305 | [0.0296, 0.0312] |
|  |  | 50 | -0.0080 | [-0.0111, -0.0047] | 0.0498 | [0.0480, 0.0511] |
| fixed_L | 0.99 | 1 | -0.0132 | [-0.0146, -0.0117] | 0.0505 | [0.0483, 0.0531] |
|  |  | 2 | -0.0146 | [-0.0155, -0.0130] | 0.0515 | [0.0506, 0.0529] |
|  |  | 5 | -0.0153 | [-0.0195, -0.0100] | 0.0534 | [0.0528, 0.0545] |
|  |  | 10 | -0.0127 | [-0.0141, -0.0113] | 0.0533 | [0.0520, 0.0554] |
|  |  | 20 | -0.0124 | [-0.0130, -0.0116] | 0.0560 | [0.0550, 0.0566] |
|  |  | 50 | -0.0120 | [-0.0137, -0.0093] | 0.0641 | [0.0633, 0.0651] |

### 5.7 Interpretation

Two competing effects are visible in the results.

1. **Dependence inflates error.** Positive autocorrelation makes consecutive observations redundant; at a fixed retained sample size, the retained sample is therefore less informative than an independent sample of the same length. Two consequences are visible. The dispersion across trajectories increases, because the effective amount of independent information is smaller than the nominal sample size. And the retained-sample variance \(s^2\) falls short of \(\sigma^2\) on average, so a Gaussian plug-in already underestimates the entropy: Table 5 attributes about 65% of the mean error at \(\phi=0.99\), \(k=1\), to this term, leaving a smaller residual that is consistent with nearest-neighbour clustering and other finite-sample effects. That split is a decomposition of the mean error, not a causal proof.

2. **Thinning costs observations.** Under `fixed_n`, the retained sample is held at 1,000, so the dependence effect dominates and thinning helps. Under `fixed_L`, the retained sample shrinks as \(k\) grows, so the finite-sample variance rises. Whether thinning helps depends on which constraint is binding.

The effective-sample-size heuristic explains the qualitative pattern. For \(\phi=0.99\) and `fixed_n`, \(\tau_{\mathrm{int}}(1)=199\) gives \(N_{\mathrm{eff}}\approx 5\) out of 1,000 retained points; at \(k=50\), \(\tau_{\mathrm{int}}(50)\approx 4.06\) gives \(N_{\mathrm{eff}}\approx 246\). For `fixed_L` at \(\phi=0.99\), \(N_{\mathrm{eff}}=(L/k)/\tau_{\mathrm{int}}(k)\) is approximately 100 across the whole grid, because the reduction in correlation roughly balances the loss of observations. For \(\phi=0.9\), by contrast, `fixed_L` \(N_{\mathrm{eff}}\) falls from about 1,053 at \(k=1\) to about 396 at \(k=50\). These values are theoretical heuristics computed from the formula in `src/theory.py`; they are not outputs of the KL pipeline.

The central empirical finding is therefore conditional on the design. At a fixed retained sample size, less frequent recording substantially improves estimation for strongly persistent processes, at the cost of a longer simulated series. At a fixed simulation length, less frequent recording does not improve RMSE in this grid: for moderate dependence the loss of observations dominates, and for strong dependence the residual dependence at \(k=50\) (\(\phi^{50}\approx 0.605\)) is still substantial while only 400 observations remain.

Two theoretical expectations follow from Section 2. First, at fixed retained sample size, the only effect of thinning is to reduce dependence, so the estimation error should fall with \(k\) toward the IID level; the results agree for \(\phi=0.9\) and \(0.99\), where both bias and RMSE decrease monotonically and approach the IID control. Second, at fixed simulation length, thinning removes observations and reduces dependence roughly in step, so it should give no net benefit; the results agree, with the \(\phi=0.99\) RMSE staying between 0.0501 and 0.0633 and the moderate-\(\phi\) curves tracking the rising IID baseline. The agreement is qualitative: the grid is coarse and the comparison is made at one estimator setting, \(k_{\mathrm{nn}}=4\).

### 5.8 AR(1) versus matched IID control

Every AR(1) trajectory is paired with an independent Gaussian sample of the same retained size and the same marginal variance \(\sigma^2=1\). Tables 7 and 8 place the AR(1) summaries beside the pooled IID control for each interval, with mean error (bias), RMSE and across-trajectory variability (std). The IID control depends on the retained size but not on \(\phi\) or on dependence, so it is the finite-sample benchmark against which the AR(1) excess is measured. The per-\(\phi\) values quoted in the text below are the individual control draws; the tables pool the four draws, which is why their benchmark differs slightly at the same retained size.

**Table 7.** `fixed_n` design, seed 0: AR(1) and matched IID bias, RMSE and std (nats) by thinning interval. The IID control is pooled over the four per-\(\phi\) control draws (2,000 trajectories per cell), which share retained size \(N_{\mathrm{ret}}=1{,}000\) and marginal variance. Source: `results/full_kl_k4/seed0/full_kl_k4_seed0_trajectories.npz`.

| \(k\) | \(N_{\mathrm{ret}}\) | metric | \(\phi=0\) | \(\phi=0.5\) | \(\phi=0.9\) | \(\phi=0.99\) | IID |
|---|---|---|---|---|---|---|---|
| 1 | 1,000 | bias | -0.0016 | -0.0044 | -0.0208 | -0.2090 | -0.0029 |
| 1 | 1,000 | RMSE | 0.0301 | 0.0360 | 0.0737 | 0.2735 | 0.0312 |
| 1 | 1,000 | std | 0.0301 | 0.0358 | 0.0708 | 0.1765 | 0.0311 |
| 2 | 1,000 | bias | -0.0060 | -0.0033 | -0.0097 | -0.1081 | -0.0027 |
| 2 | 1,000 | RMSE | 0.0314 | 0.0330 | 0.0549 | 0.1737 | 0.0311 |
| 2 | 1,000 | std | 0.0308 | 0.0329 | 0.0541 | 0.1361 | 0.0310 |
| 5 | 1,000 | bias | -0.0056 | -0.0050 | -0.0051 | -0.0474 | -0.0023 |
| 5 | 1,000 | RMSE | 0.0312 | 0.0304 | 0.0379 | 0.1050 | 0.0315 |
| 5 | 1,000 | std | 0.0307 | 0.0300 | 0.0376 | 0.0938 | 0.0314 |
| 10 | 1,000 | bias | -0.0047 | -0.0051 | 0.0002 | -0.0223 | -0.0030 |
| 10 | 1,000 | RMSE | 0.0302 | 0.0319 | 0.0321 | 0.0767 | 0.0310 |
| 10 | 1,000 | std | 0.0299 | 0.0315 | 0.0321 | 0.0734 | 0.0309 |
| 20 | 1,000 | bias | -0.0036 | -0.0014 | -0.0040 | -0.0095 | -0.0032 |
| 20 | 1,000 | RMSE | 0.0305 | 0.0313 | 0.0322 | 0.0552 | 0.0307 |
| 20 | 1,000 | std | 0.0303 | 0.0313 | 0.0320 | 0.0544 | 0.0305 |
| 50 | 1,000 | bias | -0.0045 | -0.0020 | -0.0037 | -0.0074 | -0.0029 |
| 50 | 1,000 | RMSE | 0.0319 | 0.0306 | 0.0307 | 0.0398 | 0.0301 |
| 50 | 1,000 | std | 0.0316 | 0.0305 | 0.0305 | 0.0391 | 0.0299 |

**Table 8.** `fixed_L` design, seed 0: AR(1) and matched IID bias, RMSE and std (nats) by thinning interval. The IID control is pooled over the four per-\(\phi\) control draws, which share \(N_{\mathrm{ret}}=L/k\) and marginal variance. Source: `results/full_kl_k4/seed0/full_kl_k4_seed0_trajectories.npz`.

| \(k\) | \(N_{\mathrm{ret}}\) | metric | \(\phi=0\) | \(\phi=0.5\) | \(\phi=0.9\) | \(\phi=0.99\) | IID |
|---|---|---|---|---|---|---|---|
| 1 | 20,000 | bias | -0.0006 | 0.0002 | -0.0022 | -0.0134 | -0.0001 |
| 1 | 20,000 | RMSE | 0.0070 | 0.0083 | 0.0154 | 0.0501 | 0.0069 |
| 1 | 20,000 | std | 0.0069 | 0.0083 | 0.0152 | 0.0483 | 0.0069 |
| 2 | 10,000 | bias | -0.0001 | -0.0004 | -0.0014 | -0.0153 | -0.0005 |
| 2 | 10,000 | RMSE | 0.0095 | 0.0097 | 0.0158 | 0.0529 | 0.0095 |
| 2 | 10,000 | std | 0.0095 | 0.0097 | 0.0158 | 0.0507 | 0.0095 |
| 5 | 4,000 | bias | -0.0004 | 0.0001 | -0.0014 | -0.0195 | -0.0014 |
| 5 | 4,000 | RMSE | 0.0153 | 0.0142 | 0.0189 | 0.0529 | 0.0155 |
| 5 | 4,000 | std | 0.0153 | 0.0142 | 0.0188 | 0.0492 | 0.0155 |
| 10 | 2,000 | bias | -0.0005 | -0.0025 | -0.0001 | -0.0141 | -0.0003 |
| 10 | 2,000 | RMSE | 0.0227 | 0.0223 | 0.0236 | 0.0554 | 0.0220 |
| 10 | 2,000 | std | 0.0227 | 0.0222 | 0.0236 | 0.0536 | 0.0220 |
| 20 | 1,000 | bias | -0.0024 | -0.0005 | -0.0015 | -0.0125 | -0.0023 |
| 20 | 1,000 | RMSE | 0.0302 | 0.0310 | 0.0306 | 0.0566 | 0.0309 |
| 20 | 1,000 | std | 0.0302 | 0.0310 | 0.0306 | 0.0553 | 0.0309 |
| 50 | 400 | bias | -0.0051 | -0.0061 | -0.0081 | -0.0131 | -0.0031 |
| 50 | 400 | RMSE | 0.0492 | 0.0508 | 0.0511 | 0.0633 | 0.0500 |
| 50 | 400 | std | 0.0489 | 0.0505 | 0.0505 | 0.0620 | 0.0499 |

The tables make the comparison explicit. Under `fixed_n`, the IID control is essentially flat near RMSE \(0.030\)-\(0.032\) at every interval; the \(\phi=0.99\) AR(1) RMSE exceeds it by a factor of about nine at \(k=1\) and converges to it by \(k=50\). Under `fixed_L`, the pooled IID control rises from 0.0069 to 0.0500 as \(N_{\mathrm{ret}}\) falls from 20,000 to 400; the \(\phi=0.99\) AR(1) RMSE tracks that rising benchmark after an early excess, which is why no net improvement appears.

![AR(1) versus matched IID control by thinning interval, seed 0. Rows are the two designs; columns are bias, RMSE and standard deviation. Coloured markers are AR(1) cells for different phi; the heavy dashed black line is the pooled IID control.](../figures/iid_comparison.png)

**Figure 3.** AR(1) versus matched IID control by thinning interval, seed 0. Each panel shows the AR(1) summaries for \(\phi\in\{0,0.5,0.9,0.99\}\) and the pooled IID control (heavy dashed line) at the same retained size and marginal variance. Source: `figures/iid_comparison.png`, generated from `results/full_kl_k4/seed0/full_kl_k4_seed0.csv` by `src/plots.py`.

### 5.9 IID \(N(0,1)\) estimator sanity check

A direct check isolates the estimator from the AR(1) generator. On \(R=500\) independent standard normal samples of size \(n=1000\), with the same \(k_{\mathrm{nn}}=4\) and seeds 0, 1 and 2 used by the main grid, the estimator should recover the known entropy \(h=\tfrac12\ln(2\pi e)=1.41894\) nats. Table 9 reports the average estimate, the bias against theory with a percentile-bootstrap 95% interval, and the number of neighbours used. The results are stored in `results/iid_sanity/iid_sanity_summary.json` and per seed in `results/iid_sanity/seed<seed>/`.

**Table 9.** IID \(N(0,1)\) sanity check: \(n=1000\), \(R=500\), \(k_{\mathrm{nn}}=4\), seeds 0-2. Average estimate, bias (average \(-\) theory) and percentile-bootstrap 95% intervals (\(B=2000\)). Source: `results/iid_sanity/iid_sanity_summary.json`.

| Seed | Average estimate | Bias | 95% CI for average | 95% CI for bias | Neighbours |
|---|---|---|---|---|---|
| 0 | 1.417329 | -0.001610 | [1.414712, 1.420097] | [-0.004226, 0.001158] | 4 |
| 1 | 1.415198 | -0.003740 | [1.412498, 1.417913] | [-0.006441, -0.001026] | 4 |
| 2 | 1.416043 | -0.002895 | [1.413506, 1.418680] | [-0.005433, -0.000259] | 4 |
| Mean over seeds | 1.416190 | -0.002748 | -- | -- | 4 |

For seed 0 the average estimate is **1.41733** against theory **1.41894**, a bias of **-0.00161** with 95% bootstrap interval \([-0.00423, 0.00116]\), using **4** neighbours. The interval includes zero for seed 0, while those for seeds 1 and 2 lie below zero. The mean over the three seeds is 1.41619 (bias \(-0.00275\)). The estimator is therefore close to the standard-normal entropy at the sample size used, with a small negative finite-sample bias consistent with the \(\phi=0\) row of Table 7.

---

## 6. Limitations and remaining gaps

- **One estimator and one neighbourhood size.** All results use \(k_{\mathrm{nn}}=4\), chosen once and held fixed across every interval and both designs. No sensitivity analysis over \(k_{\mathrm{nn}}\) was performed.
- **One-dimensional marginal target.** The estimator targets \(h(X)\), not the entropy rate \(h'(X)\). The results do not answer questions about estimating the entropy rate from dependent observations.
- **Grid coverage.** Only non-negative \(\phi\) values and a coarse grid of \(k\) were studied. Negative autocorrelation, intermediate \(\phi\) values and larger thinning intervals are not covered.
- **No formal tests for differences between cells.** The figures provide 95% confidence intervals for mean bias and percentile-bootstrap intervals for RMSE and standard deviation, but no hypothesis tests compare designs.
- **Trajectory-level storage is limited to seed 0.** The summary CSVs remain the committed result format. Per-trajectory estimates, sample variances and plug-in errors are stored for seed 0 only; seeds 1 and 2 retain summary-level replication checks.
- **Residual dependence at the largest \(k\).** For \(\phi=0.99\), \(k=50\) gives \(\phi^k\approx 0.605\), so the thinned series is still strongly dependent. The grid does not reach an effectively independent sample in that case.
- **The effective-sample-size explanation is heuristic.** \(N_{\mathrm{eff}}=N/\tau_{\mathrm{int}}\) is the usual asymptotic variance factor for a sample mean under an AR(1) model, but the KL estimator is a nonlinear nearest-neighbour statistic. The heuristic explains direction, not exact finite-sample RMSE.
- **No external literature comparison.** This report uses the project brief, research notes and repository outputs. It does not claim a literature benchmark for KL estimation under dependence.

---

## 7. Reproducibility

The repository is `ar1-entropy-estimation`. The reported full runs can be reproduced from the repository root with:

```bash
uv sync
uv run pytest
uv run python -m experiments.run_simulation --estimator kl --k_nn 4 --seed 0
uv run python -m experiments.run_simulation --estimator kl --k_nn 4 --seed 1
uv run python -m experiments.run_simulation --estimator kl --k_nn 4 --seed 2
uv run python -m src.analysis --trajectories results/full_kl_k4/seed0/full_kl_k4_seed0_trajectories.npz
uv run python -m src.plots --pattern "results/full_kl_k4/seed0/full_kl_k4_seed0.csv"
uv run python -m experiments.run_iid_sanity
uv run python -m experiments.run_simulation --validate-results
```

Each results CSV has a same-stem metadata JSON recording the run timestamp, git commit and whether the working tree was dirty, estimator name, estimator parameters, any runner options the estimator ignored, \(k_{\mathrm{nn}}\), seed, \(R\), the \(\phi\) and \(k\) grids, the design sizes, and the Python/NumPy/SciPy/pandas versions. The committed full runs used Python 3.12.14, NumPy 2.5.4, SciPy 1.18.1 and pandas 3.1.1. The seed-0 run also writes a same-stem `_trajectories.npz` file with one row per trajectory; `src/analysis.py` reads it to write `_bootstrap.csv` and `_diagnostics.csv`.

Checks performed for this revision:

- `uv run pytest -q`: 70 tests pass, including the Eq. (34) known-value check, the IID \(N(0,1)\) convergence test and the constant-\(k_{\mathrm{nn}}\) test.
- `uv run python -m experiments.run_simulation --validate-results`: 4 summary CSV files validated, no findings; the derived bootstrap and diagnostics tables are excluded from summary validation, and the new IID sanity outputs are JSON so they do not enter it.
- `uv run python -m experiments.run_iid_sanity`: reproduces Table 9 and writes `results/iid_sanity/iid_sanity_summary.json`.
- Re-running seed 0 reproduced `results/full_kl_k4/seed0/full_kl_k4_seed0.csv` exactly (SHA256 `C7CEFFFC26F6A48F5747D40961FDC004A0C965AD1C72AF6F0668DB7031C5F6DC`) while additionally writing the trajectory file.
- Regenerating the figures from `results/full_kl_k4/seed0/full_kl_k4_seed0.csv` and the bootstrap table reproduces the current PNG files, including the new `iid_comparison.png`.
- The reported tables were read directly from the seed-0 summary, the bootstrap and diagnostics CSVs, the three seed CSVs and the IID sanity JSON; the two share columns of Table 5 are ratios of the three error columns listed in the diagnostics CSV.

This revision added the matched-IID comparison, the IID sanity check and their tests, removed the earlier conditional labelling, and regenerated the figures. The estimator formula and the committed summary values are unchanged.

---

## 8. Conclusion

The experiment provides a clean controlled benchmark for the effect of observation frequency on marginal entropy estimation. Because the Gaussian AR(1) model preserves its marginal distribution under thinning, the true entropy is constant at 1.41894 nats for \(\sigma=1\). The measured differences are therefore estimation errors, not changes in the target.

The main finding is a design-dependent trade-off. At a fixed retained sample size, thinning strongly reduces both bias and dispersion for highly persistent processes: for \(\phi=0.99\), the seed-0 RMSE falls from 0.2735 at \(k=1\) to 0.0398 at \(k=50\), while the simulated series grows from 1,000 to 50,000 observations. At a fixed simulation length, thinning does not improve RMSE in this grid: the loss of retained observations offsets the reduction in dependence, and for \(\phi=0.99\) the RMSE stays between 0.0501 and 0.0633. The IID controls and the three seeded replications support the robustness of these patterns.

The plug-in decomposition of Section 5.5 attributes most of the fixed-\(N\) negative bias under strong dependence to the retained-sample variance falling short of \(\sigma^2\), leaving a smaller residual. That is a decomposition of the mean error, not a causal attribution, and it does not extend to the `fixed_L` design.

These conclusions are conditional on the implemented one-dimensional KL estimator, which is Eq. (34) evaluated with \(k_{\mathrm{nn}}=4\). The IID \(N(0,1)\) check recovers the theoretical entropy to within about 0.003 nats; the residual negative bias is small relative to the RMSE (\(\approx 0.031\)) and is consistent across seeds.

---

## Project sources

- Project brief: `docs/references/entropy_estimation_semester_3.pdf`.
- Research notes, Parts A–G: `docs/references/notes.pdf`.
- Implementation and experimental runner: `src/`, `experiments/`.
- Result summaries and metadata: `results/full_kl_k4/seed0/`, `results/full_kl_k4/seed1/`, `results/full_kl_k4/seed2/`.
- Per-trajectory estimates and derived tables: `results/full_kl_k4/seed0/full_kl_k4_seed0_trajectories.npz`, `results/full_kl_k4/seed0/full_kl_k4_seed0_bootstrap.csv`, `results/full_kl_k4/seed0/full_kl_k4_seed0_diagnostics.csv`.
- IID sanity check: `experiments/run_iid_sanity.py`, `src/iid.py`, `results/iid_sanity/iid_sanity_summary.json`.
- Figures: `figures/fixed_n_kl.png`, `figures/fixed_L_kl.png`, `figures/iid_comparison.png`.

## References

- [@kozachenko1987] L. F. Kozachenko and N. N. Leonenko, “Sample estimate of the entropy of a random vector,” *Problems of Information Transmission*, vol. 23, no. 2, pp. 95–101, 1987. Russian original: *Problemy Peredachi Informatsii*, vol. 23, no. 2, pp. 95–101, 1987.
- [@kraskov2004] A. Kraskov, H. Stögbauer, and P. Grassberger, “Estimating mutual information,” *Physical Review E*, vol. 69, no. 6, art. 066138, 2004, doi:10.1103/PhysRevE.69.066138.
- [@wolff2004] U. Wolff, “Monte Carlo errors with less errors,” *Computer Physics Communications*, vol. 156, no. 2, pp. 143–153, 2004, doi:10.1016/S0010-4655(03)00467-3.
