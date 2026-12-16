# Test-time Lorentz group averaging for a driven covariant double well

A Lorentz-equivariant chaotic system, a dataset generated from it, one next-step network $f$
trained on it, and four test-time predictors built from $f$. Settings: `config.py`; results:
`docs/table.tex` and `pictures/`.

## 1. System

Metric $\eta=\mathrm{diag}(-1,+1)$ ($d=1$ spatial dimension), $A\cdot B=-A^0B^0+A^1B^1$. State as
a function of the invariant parameter $\tau$ (Stueckelberg–Horwitz–Piron mechanics: no mass
shell, $m^2=-P\cdot P$ is dynamical, $dt/d\tau$ may change sign):

$$
X^\mu=(t,x),\qquad P^\mu=(e,p),\qquad \phi=\Omega\tau+\phi_0 .
$$

Generator and equations of motion ($\sigma=X\cdot X$):

$$
K=\frac{P\cdot P}{2M}-\frac{\lambda}{4}\left(\sigma+b^2\right)^2+\kappa\,\sigma\cos\Omega\tau,
$$

$$
\dot X^\mu=\frac{P^\mu}{M},\qquad \dot P^\mu=\Phi\,X^\mu,\qquad
\Phi=\lambda\left(\sigma+b^2\right)-2\kappa\cos\phi .
$$

The force is a Lorentz scalar times a Lorentz vector. The minus sign of the quartic term is
required: $P\cdot P$ is indefinite, so the effective potential in the timelike region is $-V$,
with wells on $X\cdot X=-b^2$. The charges $M^{\mu\nu}=X^\mu P^\nu-X^\nu P^\mu$ are conserved
($L=M^{01}$ at $d=1$); $K$ is not ($\partial_\tau K\ne0$), which permits chaos.

## 2. Data sector and reduced dynamics

$$
\mathcal N_0=\{L=0\}:\qquad X^\mu=\rho\,n^\mu,\quad P^\mu=\varpi\,n^\mu,\quad
n^\mu=(\cosh\chi_0,\sinh\chi_0).
$$

$\mathcal N_0$ is invariant under the flow and under $O(1,1)$; the rapidity $\chi_0$ is constant.
The dynamics reduces exactly to a parametrically driven Duffing double well,

$$
\dot\rho=\frac{\varpi}{M},\qquad
\dot\varpi=\left[\lambda\left(b^2-\rho^2\right)-2\kappa\cos(\Omega\tau+\phi_0)\right]\rho ,
$$

with wells at $\rho=\pm b$ (future / past light cone) and barrier height $\lambda b^4/4$.
$M=b=\lambda=\Omega=1$, $\kappa=0.3$: finite-time Lyapunov exponent median $0.15$ (Lyapunov time
$\approx65$ model steps), $7\%$ of the trajectories regular.

## 3. Symmetry

$$
O(1,1)=\{g\,B(\xi):\ \xi\in\mathbb R,\ g\in\mathcal S\},\qquad
B(\xi)=\begin{pmatrix}\cosh\xi&\sinh\xi\\ \sinh\xi&\cosh\xi\end{pmatrix},\qquad
\mathcal S=\{\mathrm{diag}(\pm1,\pm1)\}=\{I,P,T,PT\}.
$$

$\Gamma_\Lambda(X,P,\phi)=(\Lambda X,\Lambda P,\phi)$ commutes with the one-step map,
$\Gamma_\Lambda^{-1}F_{\Delta\tau}\Gamma_\Lambda=F_{\Delta\tau}$. On $\mathcal N_0$, $B(\xi)$
shifts $\chi_0$ by $\xi$, $P$ flips $\chi_0$, $PT$ flips $\rho$.

## 4. Data (`scripts/step1_generate.py`)

| quantity | value |
|---|---|
| initial condition | $X=0$, $P=m_0\,n(\chi_0)$, $m_0\sim\mathrm{Rayleigh}(0.5)$, $\chi_0\sim\mathcal N(0,0.8^2)$ (cap $\lvert\chi_0\rvert\le4$), $\phi_0\sim\mathcal U(0,2\pi)$ |
| integration | RK4 on $(\rho,\varpi)$, $\Delta\tau=0.005$, burn-in 30, recorded span 150, float64 |
| sampling | $\Delta\tau_s=0.1$ per model step, 1500 samples per trajectory |
| trajectories | 2000, split by trajectory 1400 / 300 / 300, seed 666 |
| stored state | $u=(t,x,e,p,\cos\phi,\sin\phi)$ |

The reduced system is integrated and boosted out, $u=(\rho n,\varpi n,\cos\phi,\sin\phi)$; the
ill-conditioned inversion to $(\rho,\varpi)$ is never used and $(\rho,\varpi)$ never reaches
the network.

## 5. Network and training (`scripts/step2_compute.py`, part 1)

A window of $k=8$ states predicts the increment of $(X,P)$; the phase is advanced
analytically. One normalization scalar per Lorentz block (it commutes with the group action):

$$
(X,P)_{n+1}=(X,P)_n+\mathrm{diag}(s_{\Delta X},s_{\Delta P})\,
f_\theta\!\left(\tfrac{X}{s_X},\tfrac{P}{s_P},\cos\phi,\sin\phi\right)_{n-7..n},\qquad
\phi_{n+1}=\phi_n+\Omega\Delta\tau_s .
$$

$f_\theta$: MLP $48\to128\to128\to128\to4$, ReLU (39 812 parameters); MSE on the normalized
increment; AdamW, learning rate $2\times10^{-3}$ after a linear warm-up of $10^3$ steps, cosine
decay to 0, batch 1024, 100 epochs, seed 666; the state with the lowest validation loss is kept
(validation loss $7.6\times10^{-6}$). Group elements always act on the physical window, before
normalization.

## 6. Test-time predictors

Gaussian averages use Gauss–Hermite nodes $(\xi_j,w_j)$ of $\mathcal N(0,s^2)$ (deterministic).
$L_u=B(-\hat\chi_u)$ is the boost to the rest frame of the window's least-squares ray
($\tanh\hat\chi_u=\sum_i(t_ix_i+e_ip_i)/\sum_i(t_i^2+e_i^2)$, exact on $\mathcal N_0$,
$\hat\chi_{B(\xi)u}=\hat\chi_u+\xi$).

| | name | predictor | calls of $f$ |
|---|---|---|---|
| M | Baseline | $f(u)$ | 1 |
| V | Boosts | $\sum_{j=1}^{8}w_j\,B(\xi_j)^{-1}f(B(\xi_j)u)$, $s=\xi$ | 8 |
| S | Inversions | $\frac14\sum_{g\in\mathcal S}g^{-1}f(gu)$ | 4 |
| R | Extended frame | $L_u^{-1}\sum_{g\in\mathcal S}\sum_{j=1}^{4}\frac{w_j}{4}(gB(\zeta_j))^{-1}f(gB(\zeta_j)L_uu)$, $s=\sigma$ | 16 |

V is not equivariant (boosts have no normalizable Haar measure, so $\xi$ is a choice). S is an
exact average over a finite group. R canonicalizes the boost and averages over signs and boosts
in the rest frame: frame averaging (Puny et al. 2022) with frame $\{(gL_u)^{-1}\}$, extended by
the Gauss–Hermite boosts; it is exactly $O(1,1)$-equivariant on $\mathcal N_0$ for any $f$.
$\xi\in\{0.1,\dots,0.5\}$ and $\sigma\in\{0,0.2,0.4,0.6\}$ are chosen on the validation split
(lowest mean error over 75 steps): $\xi=0.3$, $\sigma=0.4$.

## 7. Error and evaluation (`scripts/step2_compute.py`, part 2)

Every predictor is rolled out autoregressively from the true seed window of each of the 300
test trajectories; all trajectories enter every result. The error figure and the table use
$\tau\le10$ (100 steps), within which no rollout diverges; the phase portrait shows test
trajectory 283 for $\tau\le15$ ($\omega\equiv\varpi$ on its axis). The error is
measured in the rest frame of the **true** trajectory, $\tilde u=L_{\rm true}u$:

$$
d(\tau)=\sqrt{\Delta\tilde\rho^2+\Delta\tilde\varpi^2+\lVert\Delta(\tilde x_\perp,\tilde p_\perp)\rVert^2},\qquad
d(\Lambda u^{\rm pred},\Lambda u^{\rm true})=d(u^{\rm pred},u^{\rm true})\ \ \forall\Lambda\in O(1,1).
$$

$d$ is linear in the state, so it stays defined when a rollout leaves the light cone; a Euclidean
distance on $(t,x,e,p)$ would weight each trajectory by $\sim e^{\lvert\chi_0\rvert}$. The table
reports the test-set mean of $d$ after $n=1,10,100$ steps and the rollout loss
$\sum_{n=1}^{15}d_n$; the error figure is the same mean against $\tau$, so column $n$ is the curve
at $\tau=0.1\,n$.

## 8. Significance (`scripts/step2_compute.py`, part 3)

The dataset and the network are fixed and every predictor is deterministic, so the only source
of chance is the sampling of the test initial conditions. For $X\in\{V,S,R\}$, column $c$ and
test trajectory $i$, $\Delta_{X,i,c}=e_{X,i,c}-e_{M,i,c}$, with statistic
$T=\frac1N\sum_i\Delta_{X,i,c}$ (the difference of two table entries). $H_0$: each $\Delta_i$ is
symmetric about 0. Two-sided sign-flip permutation test with $B=2\times10^4$ random patterns
$\varepsilon^{(b)}\in\{\pm1\}^N$ (seed 0):

$$
p=\frac{1+\#\{b:\lvert T^{(b)}\rvert\ge\lvert T\rvert\}}{1+B},\qquad
T^{(b)}=\frac1N\sum_i\varepsilon^{(b)}_i\Delta_{X,i,c}.
$$

Holm correction over the $m=12$ tests ($\tilde p_{(j)}=\max_{k\le j}\min(1,(m-k+1)p_{(k)})$). The
smallest attainable adjusted value is $m/(1+B)\approx0.0006$; a reported $0.0006$ means
$p\le0.0006$. All 12 tests reject $H_0$ at $\alpha=0.05$; all values are at the floor except Boosts
after 100 steps ($p=0.0265$, heavy tails: one trajectory carries a difference of $+4.7$).

## 9. Equivariance error against training-set size

With $T_gf(U)=g^{-1}f(gU)$, $Q_{\mathcal S}f=\frac14\sum_{g\in\mathcal S}T_gf$ (the predictor S),
one-step squared error $R(h)$ in the true rest frame, averaged over all test windows:

$$
\Delta_{\rm eq}=\Big\langle\tfrac14\textstyle\sum_g\lVert T_gf-Q_{\mathcal S}f\rVert^2\Big\rangle,\qquad
A_1=R(f)-\tfrac14\textstyle\sum_gR(T_gf),\qquad
R(f)-R(Q_{\mathcal S}f)=\Delta_{\rm eq}+A_1\ \ \text{(exact)}.
$$

35 networks ($n\in\{25,\dots,1400\}$ nested training subsets, 5 seeds, equal step budget of
204 000 steps; the run $n=1400$ with the original order reproduces $f$ bit for bit).
$\Delta_{\rm eq}$ falls by a factor 45 from $n=25$ to 1400, but 85–96% of it comes from the 6 test
trajectories with $\lvert\chi\rvert>2$; on the other 294 it saturates at
$\Delta_\infty=2.2\,[1.6,3.7]\times10^{-6}$ from $n\approx200$. $\Delta_{\rm eq}/R(f)$ stays at
0.6–0.9, and the gain of S grows from 48% to 78% of $R(f)$. The code of this study is not part of
this repository.

## 10. $d+1$ dimensions

The code is dimension-generic (`Config.D`): $\eta=\mathrm{diag}(-1,+1,\dots,+1)$, the equations
verbatim, $\mathcal N_0=\{M^{\mu\nu}=0\}$, on which the reduced dynamics is identical for every
$d$. The group is $O(d,1)$; S and R average over the $2^{d+1}$ sign matrices (the four component
representatives suffice only at $d=1$), V and R over $n^d$ Gauss–Hermite boosts. The rapidity
direction is drawn uniformly on $S^{d-1}$.

## 11. Verification (`tests/test_pipeline.py`, at $d=1,2,3$)

Equivariance of the integrator per component; conservation of $M^{\mu\nu}$; data on
$\mathcal N_0$; reduced and physical integration agree; chaos at $\kappa=0.3$ and none at
$\kappa=0$; boundedness; RK4 order; sampler; FTLE; config; group axioms; dimension
independence; invariance of $d$; exact equivariance of R; training round trip; permutation test
against exact enumeration and Holm against hand values.
