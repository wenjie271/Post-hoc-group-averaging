# Group averaging of autoregressive surrogates: theory and measurements

This note gives the theory behind the paper's figures and tables and defines every quantity in them.
They are produced in two steps (see the README):

- `python compute.py`: the rollouts (`errors.py`) and their statistics (`errors_statistics.py`);
- `python production.py`: the figures in `pictures/` and the tables in `md/tables.tex`
  (also shown in `notebooks/pictures.ipynb`).

§1–5 are the theory, §6 the statistics, §7 the outputs, §8 the implementation details that matter for them.

## 1. Setting

**Data.** A snapshot $\mathbf{u}$ is a field on a periodic grid $\Omega$ with state variables $c = 1,\dots,s$.
A trajectory is $(\mathbf{u}_t)_{t\ge 0}$, and the true window of $k = 4$ snapshots at step $t$ is
$\mathbf{U}_t = (\mathbf{u}_{t-3},\dots,\mathbf{u}_t)$. $\mu$ is the distribution of trajectories (the test
split), and of the pairs $(\mathbf{U}, \mathbf{u})$ of a window and the true next snapshot.

**Error.** For a prediction $\hat{\mathbf{u}}$ of $\mathbf{u}$, define the inner product and norm

$$
\langle \mathbf{a}, \mathbf{b}\rangle_{\mathbf{u}} = \frac1s \sum_{c} \frac{\frac1{|\Omega|}\sum_{p\in\Omega} a_c(p)\, b_c(p)}{\operatorname{Var}_\Omega(u_c) + \epsilon},
\qquad \ell(\hat{\mathbf{u}}, \mathbf{u}) = \|\hat{\mathbf{u}} - \mathbf{u}\|_{\mathbf{u}}^2 .
$$

$\ell$ is the VMSE of The Well averaged over state variables, and $\mathcal{L}_\text{VRMSE} = \sqrt{\text{VMSE}}$
per state variable (exactly; the result files store VRMSE, and VMSE $=$ VRMSE$^2$). The normalization depends
on $\mathbf{u}$ only, so $\ell(\cdot, \mathbf{u})$ is a quadratic form in $\hat{\mathbf{u}}$. Every identity
below rests on this. VRMSE $= 1$ is the error of predicting the spatial mean of the true field.

**Risk.** $\mathcal{R}(h) = \mathbb E_{\mu}\, \ell(h(\mathbf{U}), \mathbf{u})$ is the one-step risk at the first
predicted snapshot, where the input is the true window. $\mathcal{R}_t(h)$ is the risk of the $t$-th predicted
snapshot of an autoregressive rollout of $h$ from a true window, so $\mathcal{R}_1 = \mathcal{R}$. For a random
model, both include the expectation over its draws.

**Group.** $G$ is a finite group with the normalized Haar (uniform) measure $\lambda$: $D_1$ (one reflection),
$D_4$ (rotations by $90°$ and reflections), or the periodic grid shifts $S^1 \cong \mathbb Z_N$ (one axis) and
$\mathbb T^2 \cong \mathbb Z_N^2$ (both axes). It acts on snapshots by $\psi(g)$: a permutation $\tau_g$ of the
pixels composed with a signed permutation $\pi_g$ of the state variables,

$$
(\psi(g) \mathbf{a})_c(p) = \chi_{g,c}\, a_{\pi_g(c)}\big(\tau_g^{-1} p\big), \qquad \chi_{g,c}\in\{\pm1\}.
$$

Examples: $v_x \mapsto -v_x$ under a reflection of $x$, and $D_{xy} \mapsto -D_{yx}$ under a rotation by $90°$.
$\phi(g)$ applies $\psi(g)$ snapshot by snapshot to windows. The group must map the domain onto itself: shifts
need periodic boundaries, reflections equal boundaries on both sides, rotations a square grid with equal
boundaries (`funcs.symmetry_violations`).

**Lemma 1 (invariant norm).** $\langle \psi(g)\mathbf{a}, \psi(g)\mathbf{b}\rangle_{\psi(g)\mathbf{u}} = \langle \mathbf{a}, \mathbf{b}\rangle_{\mathbf{u}}$.

*Proof.* Reindex $p \to \tau_g p$ and $c \to \pi_g(c)$. Then $\chi^2 = 1$ and
$\operatorname{Var}_\Omega((\psi(g) \mathbf{u})_c) = \operatorname{Var}_\Omega(u_{\pi_g(c)})$. $\square$

**Symmetry of the data.** $G$ is a symmetry of the data if $(\psi(g) \mathbf{u}_t)_t \sim (\mathbf{u}_t)_t$ under
$\mu$ for every $g$. This means the dynamics commute with $\psi(g)$ and the initial states are $G$-invariant in
distribution.

## 2. Models

| symbol | definition | one line |
|---|---|---|
| $M$ | pretrained one-step surrogate | the baseline |
| $T_gM$ | $\psi(g^{-1})\, M(\phi(g)\,\mathbf{U})$ | $M$ evaluated in the frame of $g$ |
| $Q_GM$ | $\mathbb E_{g\sim\lambda}\, T_gM$ | exact group average (Reynolds operator); equivariant, $T_gQ_GM = Q_GM$, $Q_G^2 = Q_G$ |
| $Q_nM$ | $\frac1n\sum_{r=1}^n T_{g_r}M$, $\;g_r \overset{iid}{\sim} \lambda$ | Monte Carlo average over $n$ elements; unbiased for $Q_GM$ |
| $Q_1M$ | $Q_nM$ with $n = 1$ | one random element |
| $T_{\bar g}M$ | $T_gM$ with one $\bar g \sim \lambda$ for the whole rollout | the rollout in one random transformed frame (“fixed $g$”) |
| $\eta$ | $M - Q_GM$ | non-equivariant part of $M$; $\eta_g = T_gM - Q_GM$, $\mathbb E_g \eta_g = 0$ |

In a rollout, $Q_nM$ draws new elements at every step: the draws at different steps are independent.
$T_{\bar g}M$ draws once per rollout. The finite groups are averaged exactly ($Q_GM$); the shift groups with
$n$ random elements ($Q_nM$).

## 3. One-step decomposition

For fixed $(\mathbf{U}, \mathbf{u})$, the **orbit variance** is
$\delta(\mathbf{U},\mathbf{u}) = \mathbb E_g \|T_gM(\mathbf{U}) - Q_GM(\mathbf{U})\|_{\mathbf{u}}^2$.

**Definitions.**

$$
\Delta = \mathbb E_{\mu}\,\delta(\mathbf{U},\mathbf{u}), \qquad
\varepsilon = \frac{\Delta}{\mathcal{R}(M)}, \qquad
\mathcal{A}_1 = \mathcal{R}(M) - \mathcal{R}(Q_GM) - \Delta .
$$

- $\Delta$, the **equivariance error**: the mean orbit variance of $M$, in VMSE units; $\Delta = 0$ iff
  $M = Q_GM$ almost surely.
- $\varepsilon$, the **relative equivariance error**: $\Delta$ relative to the baseline risk.
- $\mathcal{A}_1$, the **one-step asymmetry**: whether the transformed models are as accurate as $M$
  (Proposition 2).

**Proposition 1 (linearity in $1/n$).** For every $(\mathbf{U}, \mathbf{u})$,

$$
\mathbb E_{g_{1:n}}\, \ell(Q_nM(\mathbf{U}), \mathbf{u}) = \ell(Q_GM(\mathbf{U}), \mathbf{u}) + \frac{\delta(\mathbf{U},\mathbf{u})}{n},
\qquad\text{hence}\qquad
\mathbb E\, \mathcal{R}(Q_nM) = \mathcal{R}(Q_GM) + \frac{\Delta}{n}. \tag{1}
$$

Averaging over $n$ random elements removes the orbit variance up to a remainder $\Delta/n$, so the risk falls
linearly in $1/n$ towards that of the exact group average.

*Proof.* The $T_{g_r}M(\mathbf{U})$ are i.i.d. with mean $Q_GM(\mathbf{U})$ and variance $\delta$ in
$\|\cdot\|_{\mathbf{u}}$, so their mean $Q_nM(\mathbf{U})$ has mean $Q_GM(\mathbf{U})$ and variance $\delta/n$.
The bias–variance identity of the quadratic form $\ell(\cdot,\mathbf{u})$ gives the first statement; averaging
over $\mu$ gives the second. $\square$

Remarks:
- (1) is exact at the first predicted snapshot, because the input $\mathbf{U}$ does not depend on $n$. It holds
  for each trajectory, state variable and snapshot of the data separately.
- The linear quantity is VMSE. $\mathcal{L}_\text{VRMSE} = \sqrt{\text{VMSE}}$ is linear in $1/n$ only to first
  order in $\Delta / (n\, \mathcal{R}(Q_GM))$.

**Estimators.** The **spread** of a model is the sample variance of its $n$ predictions, in the norm
$\|\cdot\|_{\mathbf{u}}$:

$$
\hat\delta_n = \frac{1}{n-1}\sum_{r=1}^n \|T_{g_r}M(\mathbf{U}) - Q_nM(\mathbf{U})\|_{\mathbf{u}}^2,
\qquad \mathbb E\,\hat\delta_n = \delta .
$$

For a whole finite group, the code uses the population variance (divided by $|G|$), so $\hat\delta = \delta$
exactly and $Q_nM = Q_GM$. Averaging over trajectories, state variables and seeds gives

$$
\hat\Delta_n = \overline{\hat\delta_n}, \qquad
\widehat{\mathcal{R}}(Q_GM) = \widehat{\mathcal{R}}(Q_nM) - \frac{\hat\Delta_n}{n}, \qquad
\hat{\mathcal{A}}_1 = \widehat{\mathcal{R}}(M) - \widehat{\mathcal{R}}(Q_GM) - \hat\Delta_n .
$$

By (1), $\widehat{\mathcal{R}}(Q_GM)$ is unbiased.

## 4. Symmetry test

By (1) with $n = 1$,

$$
\mathbb E_g\, \mathcal{R}(T_gM) = \mathcal{R}(Q_GM) + \Delta
\qquad\Longrightarrow\qquad
\mathcal{A}_1 = \mathcal{R}(M) - \mathbb E_g\, \mathcal{R}(T_gM). \tag{2}
$$

**Proposition 2.** If $G$ is a symmetry of the data, then $\mathcal{R}(T_gM) = \mathcal{R}(M)$ for all $g$. Hence
$\mathcal{A}_1 = 0$ and

$$
\mathcal{R}(M) - \mathcal{R}(Q_GM) = \Delta . \tag{3}
$$

*Proof.* By Lemma 1, $\ell(T_gM(\mathbf{U}), \mathbf{u}) = \ell\big(M(\phi(g)\mathbf{U}), \psi(g) \mathbf{u}\big)$. Since
$(\phi(g)\mathbf{U}, \psi(g)\mathbf{u}) \sim (\mathbf{U}, \mathbf{u})$, the expectations agree. $\square$

Consequences:
- For a symmetry, the one-step gain of the exact average equals the equivariance error. In general it is
  $\mathcal{R}(M) - \mathcal{R}(Q_GM) = \Delta + \mathcal{A}_1$.
- If $\mathcal{A}_1 < 0$, the transformed models are worse than $M$: $g$ is not a symmetry of the data, or $M$
  has adapted to an asymmetry of the data (e.g. a test set built from few initial conditions in fixed
  orientations). The gain shrinks to $\Delta + \mathcal{A}_1$ and can become a loss.
- The **relative asymmetry** $\mathcal{A}_1 / \mathcal{R}(M) = 1 - \mathbb E_g\, \mathcal{R}(T_gM)/\mathcal{R}(M)$ is
  the relative change of the risk in a transformed frame; $0$ for a symmetry. Unlike $\mathcal{A}_1/\Delta$, it
  does not inflate when $M$ is nearly equivariant ($\Delta \ll \mathcal{R}(M)$).
- The **recovered fraction** $(\mathcal{R}(M) - \mathcal{R}(Q_GM))/\Delta = 1 + \mathcal{A}_1/\Delta$ is $1$ for a
  symmetry.
- Propositions 2 and 3 use only the $G$-invariance of the loss. They hold for any such loss, e.g.
  $\mathcal{L}_\text{VRMSE}$ averaged over state variables; (1), $\Delta$ and (5) need VMSE.
- Zero asymmetry does not prove a symmetry of the data: an exactly equivariant $M$ has $\mathcal{A}_1 = 0$ for
  any $\mu$.

## 5. Rollouts

Let $\hat{\mathbf{u}}_t(h)$ be the $t$-th predicted snapshot of the rollout of $h$ from $\mathbf{U}_0$, and
$\mathcal{R}_t(h) = \mathbb E\,\ell(\hat{\mathbf{u}}_t(h), \mathbf{u}_t)$.

**Proposition 3 (fixed element).** If $G$ is a symmetry of the data, then $\mathcal{R}_t(T_gM) = \mathcal{R}_t(M)$
for all $t$ and $g$. In particular, $T_{\bar g}M$ has the risk of the baseline at every snapshot.

*Proof.* $T_gM \circ T_gM = \psi^{-1} M \phi\, \psi^{-1} M \phi = \psi^{-1} (M\circ M) \phi$, and likewise for
windows. So $\hat{\mathbf{u}}_t(T_gM)(\mathbf{U}_0) = \psi(g)^{-1}\, \hat{\mathbf{u}}_t(M)(\phi(g)\mathbf{U}_0)$:
the rollout in a fixed frame is the baseline rollout of the transformed initial condition. Lemma 1 and the
invariance of $\mu$ conclude as in Proposition 2. $\square$

Consequently, any gain of $Q_nM$ (fresh draws) over the baseline beyond step $1$ comes from redrawing the
elements, not from transforming the input.

**Proposition 4 (rollout, fresh draws).** Write the rollout of $Q_nM$ as that of $Q_GM$ perturbed at each step
$m$ by $\bar\xi_m = \frac1n\sum_r \eta_{g_{m,r}}(\hat{\mathbf{U}}_m)$, with draws that are independent across steps.
Each $\bar\xi_m$ is a mean of $n$ i.i.d. zero-mean terms, so its $q$-th cumulant is $O(n^{1-q})$. If
$\ell(\hat{\mathbf{u}}_t, \mathbf{u}_t)$ is a smooth function of $(\bar\xi_m)_{m<t}$, a second-order expansion around
the rollout $\bar{\mathbf{u}}_t$ of $Q_GM$ gives

$$
\mathbb E\,\ell(\hat{\mathbf{u}}_t(Q_nM), \mathbf{u}_t) = \ell(\bar{\mathbf{u}}_t, \mathbf{u}_t) + \frac{B_t}{n} + O(n^{-2}), \tag{4}
$$

with the following terms.
- $\Pi_{t,m} = J_{t-1}\cdots J_{m+1}$ is the product of the Jacobians $J_i = D(Q_GM)(\bar{\mathbf{U}}_i)$.
- $\Sigma(\mathbf{U}) = \operatorname{Cov}_g\, T_gM(\mathbf{U})$ is the per-element orbit covariance.
- To first order in the dynamics,

$$
B_t = \sum_{m<t} \operatorname{tr}_{\mathbf{u}}\!\big(\Pi_{t,m}\, \Sigma(\bar{\mathbf{U}}_m)\, \Pi_{t,m}^\top\big) + (\text{curvature terms } \propto \operatorname{tr}(D^2 Q_GM\, \Sigma)).
$$

Hence $\mathbb E\,\text{VMSE}_t(Q_nM)$ is linear in $1/n$ at every snapshot, up to $O(n^{-2})$:
- At $t = 1$, $\ell$ is exactly quadratic in $\bar\xi_0$, so $B_1 = \Delta$ and (4) reduces to (1).
- For $t > 1$, the slope $B_t$ collects the orbit variance injected at all earlier steps and propagated by
  $\Pi$, so it exceeds the spread $\Delta_t$ at step $t$ when errors accumulate.

**Coherent vs incoherent accumulation.** To first order, the deviation from the rollout of $Q_GM$ is
$\mathbf{d}_t = \sum_{m<t} \Pi_{t,m}\, \mathbf{e}_m$, with

$$
\mathbf{e}_m = \begin{cases} \eta(\bar{\mathbf{U}}_m) & M:\ \text{deterministic}\\ \eta_{\bar g}(\bar{\mathbf{U}}_m) & T_{\bar g}M:\ \text{one } \bar g \text{ for all } m\\ \bar\xi_m & Q_nM:\ \text{independent across } m,\ \mathbb E\,\bar\xi_m = 0 . \end{cases}
$$

The expected error contribution is $\mathbb E\|\mathbf{d}_t\|^2 + 2\,\mathbb E\langle \bar{\mathbf{u}}_t - \mathbf{u}_t, \mathbf{d}_t\rangle$.
- For $M$ and $T_{\bar g}M$ it contains the cross terms $\sum_{m\ne i} \langle \Pi_{t,m} \mathbf{e}_m, \Pi_{t,i} \mathbf{e}_i\rangle$
  and the coupling to the bias $\bar{\mathbf{u}}_t - \mathbf{u}_t$. Both are coherent and can grow like $t^2$
  (the same error repeats at every step).
- For $Q_nM$ both vanish in expectation, leaving the diagonal sum $\frac1n \sum_m \mathbb E\|\Pi_{t,m}\,\eta_g(\bar{\mathbf{U}}_m)\|^2$,
  a random walk.

So redrawing ($n = 1$) removes the coherent part, and $n > 1$ scales the remaining incoherent part by $1/n$.
This is why most of the gain is already obtained at $n = 1$.

**Decomposition of the gain.** Telescoping over $M \to T_{\bar g}M \to Q_1M \to Q_nM$,

$$
\mathcal{R}_t(M) - \mathcal{R}_t(Q_nM) = \mathcal{A}_t + \mathcal{D}_t + \mathcal{V}_t, \qquad
\begin{aligned}
\mathcal{A}_t &= \mathcal{R}_t(M) - \mathcal{R}_t(T_{\bar g}M) && \text{asymmetry},\\
\mathcal{D}_t &= \mathcal{R}_t(T_{\bar g}M) - \mathcal{R}_t(Q_1M) && \text{redrawing},\\
\mathcal{V}_t &= \mathcal{R}_t(Q_1M) - \mathcal{R}_t(Q_nM) && \text{variance reduction}.
\end{aligned} \tag{5}
$$

- $\mathcal{A}_t$: the change in risk when the model runs in a fixed transformed frame $\bar g$. At $t = 1$ it
  is $\mathcal{A}_1$ of §3 by (2), since both $T_{\bar g}M$ and $Q_1M$ are $T_gM$ with $g \sim \lambda$. For a
  symmetry, $\mathcal{A}_t = 0$ for all $t$ (Proposition 3).
- $\mathcal{D}_t$: the gain from drawing a new element at every step instead of keeping one fixed.
  $\mathcal{D}_1 = 0$; for $t > 1$ it is the coherent part of the accumulation that fresh draws remove.
- $\mathcal{V}_t$: the gain from averaging $n$ elements instead of one at every step.
  $\mathcal{V}_t = (1 - \tfrac1n) B_t + O(n^{-2})$ by (4), and $\mathcal{V}_1 = (1 - \tfrac1n)\Delta$.

At $t = 1$, (5) reads $\mathcal{R}(M) - \mathcal{R}(Q_nM) = \mathcal{A}_1 + (1 - \tfrac1n)\Delta$. For a symmetry,
the one-step gain is pure variance reduction; the symmetry enters only through $\mathcal{A}_1 = 0$ ($T_gM$ is as
accurate as $M$). Each term of (5) is measured as a paired difference of two rollouts (§7.4).

## 6. Statistical inference

- **Sample.** The trajectories $a = 1,\dots,N$ of the test split. The gray_scott trajectories that converge to a
  spatially uniform state (32–39, 71) are excluded, because $\operatorname{Var}_\Omega(u_c) \to 0$ makes $\ell$
  undefined. All others are used.
- **Seeds.** $n_\mathrm{seed} = 5$ seeds $0,\dots,4$; a seed fixes all random group elements of all rollouts.
  Within a seed and trajectory, $T_{\bar g}M$ takes the first element of $Q_1M$ as $\bar g$ (§8): still
  $\bar g \sim \lambda$, and the two runs coincide at $t = 1$, so $\mathcal{D}_1 = 0$ holds run by run and the
  one-step asymmetry of the shift groups comes from the runs of the VRMSE table. Different seeds, and the runs
  $Q_nM$ for different $n$, are independent draws; seeds of different models are paired by index.
- **Table entries.** $v_a$: the $\mathcal{L}_\text{VRMSE}$ of trajectory $a$, averaged over state variables, at a
  predicted snapshot or summed over the first 15. The entry is the mean over trajectories and seeds. The $\pm$
  below a random model is the standard deviation over the seeds of the trajectory mean: the Monte Carlo
  variability of the drawn elements (how much the entry would change with another draw), not the variability
  between trajectories, and not a significance statement.
- **Paired sign-flip test** of $\mathcal{A} = 0$, two-sided. $d_a$: the measured difference on trajectory $a$,
  seeds averaged. $H_0$: the $d_a$ are symmetric about $0$ (for skewed $d_a$ this is stronger than "mean $0$",
  and $p$ is then somewhat optimistic). The p-value is the fraction of sign patterns with
  $|\frac1N\sum_a \pm d_a| \ge |\bar d|$: exact (all $2^N$ patterns) for $N \le 16$, otherwise
  $m_\mathrm{perm} = 20\,000$ random patterns with $p = (1 + \#\{\ge\})/(1 + m_\mathrm{perm})$. It assumes only
  independent trajectories.
- **Multiplicity.** Holm correction per dataset, over the tests of the asymmetry table for that dataset: the
  one-step test of every group and the rollout test of every shift group, at every start. Each dataset asks its
  own question ("is $G$ a symmetry of these data?"); the family is what the table reports.
- **Smallest attainable p.** With $N = 9$ trajectories (turbulent_radiative_layer_2D) the exact test gives at
  least $2/2^9 \approx 0.004$, so about $0.016$ after Holm over its 4 tests. With $20\,000$ random patterns, $p$ is at
  least $1/20\,001$ before the correction; a table value equal to $m/20\,001$ ($m$ tests) means "at most this".

## 7. The production outputs

All means are over the trajectories of the test split (excluded ones left out) and, for random models, over
the 5 seeds. Figures in `pictures/`, tables in `md/tables.tex`; the functions are in `production.py`, the numbers
in `the_well_errors/statistics.json` (`errors_statistics.py`), the layout in `args.py`.

### 7.1 Snapshots (`active_matter_snapshots.png`, `gray_scott_snapshots.png`)

The concentration field (first state variable) of one test trajectory (5) at four times $t$ (frame start
$+\,t$; active_matter start 40, $t = 5, 10, 15, 20$; gray_scott start 50, $t = 5, 50, 200, 400$). Rows: the
baseline $M$; the averaged model $Q_1M$ for $\mathbb T^2$ ("Equivariant", the elements of seed 0); the
simulation. Each column uses the color range of the simulation.

### 7.2 VRMSE vs $t$ (`active_matter_losses.png`, `gray_scott_losses.png`)

$\mathcal{L}_\text{VRMSE}$ of the first state variable vs the time index $t$ of the rollout from start 50
($t = 0,\dots,3$: the input window), mean over trajectories and seeds: baseline, $Q_GM$ for $D_4$ and $Q_1M$ for
$\mathbb{T}^2$. Grey dashed line at 1: the error of predicting the spatial mean.

### 7.3 VMSE vs $1/n$ (`gray_scott_vmse_vs_n.png`, start 50, $\mathbb{T}^2$)

The test of (1) at the first predicted snapshot, mean VMSE over trajectories, state variables and seeds.
- **Points** $\mathcal{R}(Q_nM)$ for $n = 1, 2, 4, 8, 16$.
- **Line** $\mathcal{R}(Q_GM) + \Delta/n$: intercept the mean over $n \ge 2$ of $\text{VMSE}(Q_nM) - \hat\Delta_n/n$,
  slope the mean of $\hat\Delta_n$. Both come from the spreads, not from a fit to the points, and $n = 1$ is not
  used: the points lying on the line is the test.
- **Baseline** $\mathcal{R}(M)$ at $1/n = 1$: off the line by $\mathcal{A}_1$, by (2) ($Q_1M$ is on it in
  expectation always).

### 7.4 Split of the gain (`gray_scott_gain_split.png`, start 50, $\mathbb{T}^2$, $n = 16$)

$\mathcal{A}_t$, $\mathcal{D}_t$, $\mathcal{V}_t$ of (5) and the total vs the predicted snapshot $t$, in VMSE (the
only metric in which the terms add up exactly), mean over trajectories and state variables. Each term is the
difference of two measured rollouts ($M$; $T_{\bar g}M$; $Q_1M$; $Q_{16}M$), seed by seed (the baseline has one
seed). Band: $\pm$ one standard deviation over the seeds. $\mathcal{D}_1 = 0$ exactly (§6).

### 7.5 VRMSE table (Table `table`)

- **Entry:** $\mathcal{L}_\text{VRMSE}$ at the predicted snapshot of the column, averaged over state variables,
  trajectories and seeds. **Rollout:** the sum over the first 15 predicted snapshots. Means of VRMSE, not of
  VMSE, so the entries are not $\sqrt{\mathcal{R}}$.
- **Models:** baseline $M$; the finite group ($D_4$, $D_1$) as $Q_GM$; the shift group ($\mathbb{T}^2$, $S^1$) as
  $Q_1M$, and for turbulent_radiative_layer_2D also $Q_8M$.
- **$\pm$** below the random models: standard deviation over the seeds (§6).
- **Bold:** the lowest value per column and start at the 3 shown decimals (ties all bold).

### 7.6 Asymmetry table (Table `asymmetry_table`)

Is the group a symmetry of the data? One row per dataset, start and group of the VRMSE table.
- **$\mathcal{A}_1/\mathcal{R}(M)$** in VMSE at the first predicted snapshot. Finite groups:
  $\mathcal{R}(M) - \mathcal{R}(Q_GM) - \hat\Delta$ (exact orbit). Shift groups: $\mathcal{R}(M) - \mathcal{R}(Q_1M)$
  from the runs of the VRMSE table, which at the first snapshot is $T_{\bar g}M$ with the same $\bar g$.
- **Rollout:** $\bigl(\sum_t \text{VRMSE}_t(M) - \sum_t \text{VRMSE}_t(T_{\bar g}M)\bigr) / \sum_t \text{VRMSE}_t(M)$
  over the first 15 predicted snapshots, the metric of the VRMSE table (Proposition 3 holds for any invariant
  loss). Shift groups only: the finite groups were not run with a fixed element.
- **$p$:** the sign-flip test of §6 of $\mathcal{A} = 0$ on the per-trajectory differences, Holm-corrected per
  dataset.
- Reading: values close to $0$ mean no measurable asymmetry, whatever $p$ says; a value far from $0$ with small
  $p$ means the symmetry is broken (for the data, or for the model's training data); far from $0$ with large $p$:
  probably broken, but not enough trajectories to show it.

## 8. Implementation details

- **Group action on physical fields.** Rotations and reflections act on the physical (unnormalized) fields:
  normalized $\to$ physical $\to$ transform $\to$ normalized. The per-channel normalization of The Well is not
  symmetric in general (active_matter: $D_{xy}$ has a nonzero mean that a reflection flips; $v_x$ and $v_y$ have
  different standard deviations, which a rotation swaps), so transforming the normalized fields would not be
  the true symmetry. Shifts commute with the normalization and are applied directly. With this, the fixed-element
  identity of Proposition 3 holds numerically to $10^{-7}$–$10^{-5}$.
- **Random elements** (`errors.rollout_rng`). The generator of a rollout depends only on (seed, trajectory,
  start, op), so results do not depend on which other runs were done. $T_{\bar g}M$ uses the generator of
  $Q_1M$; its one draw is the first draw of $Q_1M$ (§6). The snapshot figures use the generators of seed 0.
- **Spread.** Stored for every rollout, frame and state variable: the variance of the $n$ predictions around
  their mean, averaged over space and divided by the spatial variance of the true snapshot (VMSE units);
  divided by $n - 1$ for random elements, by $n$ for a whole group; NaN for $n = 1$ and the input frames. At the
  first predicted snapshot it is $\hat\delta_n$ of §3.
- **Rollout lengths.** The table horizon plus a margin (active_matter 25, gray_scott 60, rayleigh_benard 30,
  turbulent_radiative_layer_2D 25 predicted frames); 410 for the gray_scott models of §7.2.
- **Hardware.** The result files record the GPU that computed them. Most were computed on an H200, the
  fixed-element runs $T_{\bar g}M$ on an RTX 4070 (both with TF32). Recomputing a file on other hardware changes
  the errors by about $10^{-3}$ relative (rollout sums by about $0.1\,\%$), from floating-point rounding.
