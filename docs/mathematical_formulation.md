# Mathematical Formulation

**Status:** Phase 1 deliverable D, issue 7 (2026-11-24). M3b: structural-basis aerodynamic matrix §3.9b and structural-case definitions §1.6 (`verification_logs/M3b_verification_report.md`). Issue 6 (2026-11-24). §4 completed for the 3-D modal problem in M6 (`verification_logs/M6_verification_report.md`): dimensional audit §4.1a, k-interpolation §4.2a, matched-point conventions §4.3 (OI-13), initialisation by density continuation §4.4a, k-method labels §4.6b; §4.1 unit corrected (Q in m). Issue 5: §3.8–3.9 implemented, corrected and verified in M5 (`verification_logs/M5_verification_report.md`; units erratum for Q_hh; IPS-R baseline). Earlier changes in issue 4:
* §2 verified and amended in M2; §2.6–2.8 and §4.6a added in M2b.
* §3 verified, corrected and extended in M4 (`verification_logs/M4_verification_report.md`): sign convention of Eqs. 3.2–3.4 corrected, quartic integration made the baseline, §3.10–3.12 added.
**Purpose:** fix the governing equations, units, normalisation and sign conventions *before* any code is written. Every implementation module must cite the equation numbers used here.

---

## 0. Global conventions ❄

| Item | Convention |
|---|---|
| Unit system | **SI internally** (m, kg, s, N, Pa, rad). Imperial values are converted once, on input, by `tools/` scripts using the factors in `tools/build_benchmark_register.py`. Original-unit values are never edited. |
| Axes | x streamwise aft, y spanwise outboard (right wing), z up; origin at root LE. Matches TM-100492. |
| Displacement sign | Out-of-plane displacement w(x,y,t) positive **+z (up)**. *Theodorsen's h is positive down*; the typical-section module converts explicitly (§2). |
| Pitch | α positive nose-up (LE up). |
| Time dependence | Harmonic quantities x(t) = Re{x̂ e^{iωt}}, ω > 0. For p–k, x(t) = x̂ e^{pt}, with dimensional p = ω(γ + i), equivalently s = p. |
| Reduced frequency | **k = ω b_ref / V**, dimensionless. b_ref = b_s = 0.9165 ft = **0.279349 m** (TN D-1616 Fig. 1 root semichord, used in the flutter-speed index; verified in M1 to reproduce all printed indices). This is distinct from the geometric FE root semichord c_r/2 = 0.278892 m, which is used for geometry only. PanelAero's dimensional k_PA = ω/V = k / b_ref. Every function signature states which k it expects. |
| Dynamic pressure | q∞ = ½ ρ V². |
| Damping output | Report both γ = Re(p)/Im(p) and g = 2γ (the V–g equivalent). Flutter: g crosses 0 from negative to positive. |
| Matrices | Structural DOF set "a", aerodynamic boxes set "j" (receiving ¾-chord), "l" (sending ¼-chord), modal set "h". Q_jj: AIC; S, D: integration and differentiation matrices; G: spline. |

---

## 1. Structural dynamics (CalculiX → modal model)

### 1.1 FE equations

$$\mathbf M_{aa}\ddot{\mathbf u}_a + \mathbf K_{aa}\mathbf u_a = \mathbf f_a \tag{1.1}$$

M_aa is in kg (translational DOF) and kg·m² (rotational DOF); K_aa is in N/m and N·m/rad.

Real eigenproblem (CalculiX `*FREQUENCY`):

$$(\mathbf K_{aa} - \omega_i^2 \mathbf M_{aa})\boldsymbol\phi_i = 0 \tag{1.2}$$

### 1.2 Modal normalisation ❄

**Project standard: unit modal mass in SI**, Φᵀ M Φ = I [kg] with φ dimensionless (m per unit generalized coordinate). Hence Φᵀ K Φ = diag(ω_i²) [N/m].

CalculiX normalises eigenvectors to unit modal mass by default. This must be verified numerically for every run (check |ΦᵀMΦ − I|_max < 10⁻⁸).

**Conversion of TM-100492 tables (confirmed in M1, OI-03 closed).** The source states ΦᵀMΦ = I in lbf·s²/in, with deflections regarded as dimensionless (modal coordinate ξ in inches). Reconstruction gives 0.94–1.035. The conversion is:

$$\boldsymbol\phi_{SI} = \boldsymbol\phi_{TM}/\sqrt{175.1268},\qquad \theta_{SI}\,[\mathrm{rad/m}] = \theta_{TM}\,[\mathrm{rad/in}]/(0.0254\sqrt{175.1268}) \quad(\text{1 lbf·s}^2/\text{in} = 175.1268\ \text{kg})$$

Mass unit: **1 slug = 1/12 lbf·s²/in** (the Phase-1 error used ×32.174/12).

**Rotation columns (OI-04 closed):**
* the TM column printed "dz/dx" is θx = +∂w/∂y;
* the TM column printed "dz/dy" is θy = −∂w/∂x (right-hand rotations about +x and +y);
* so ∂w/∂x = −θy and ∂w/∂y = +θx.

The frozen SI files in `data/processed/modal_reference_v1.0` already contain dw/dx and dw/dy.

Because the true EAL mass matrix is unpublished, imported shapes are still **re-normalised** with the project mass matrix in any FE comparison:

$$\boldsymbol\phi_i \leftarrow \boldsymbol\phi_i / \sqrt{\boldsymbol\phi_i^T\mathbf M\boldsymbol\phi_i}$$

The original scale factor is reported as a diagnostic.

### 1.3 Modal model

$$\mathbf M_{hh}\ddot{\boldsymbol\xi}+\mathbf B_{hh}\dot{\boldsymbol\xi}+\mathbf K_{hh}\boldsymbol\xi = \mathbf f_h,\qquad \mathbf u_a=\boldsymbol\Phi_{ah}\boldsymbol\xi \tag{1.3}$$

* M_hh = I, K_hh = diag(ω_i²).
* For the "measured-frequency" variant (Yates recommendation), ω_i is replaced by 2πf_i,meas for i = 1–4. **The substitution is recorded in the output metadata.**

### 1.4 Structural damping ❄

Source damping is hysteretic g ("structural damping", TP-20230010473 eq. B6: stiffness × (1 + ig)). It is implemented in two consistent forms.

**k-method:** K_hh → diag(ω_i²(1 + i g_i)).

**p–k method:** an equivalent viscous form evaluated at the natural frequency,

$$B_{hh,ii} = g_i\,\omega_i\,M_{hh,ii} \tag{1.4}$$

This equals the hysteretic dissipation per cycle at ω = ω_i and corresponds to ζ_i = g_i/2.

The Nastran-style alternative, B = (g/ω)K evaluated at the iterated ω, is a documented option for comparison. The baseline uses g = 0, with g = 0.02 as a sensitivity case (register D01).

### 1.5 Modal correlation

**MAC** between modes φ_A and φ_B, sampled on a common point set:

$$\mathrm{MAC}(A_i,B_j)=\frac{|\boldsymbol\phi_{A,i}^H\boldsymbol\phi_{B,j}|^2}{(\boldsymbol\phi_{A,i}^H\boldsymbol\phi_{A,i})(\boldsymbol\phi_{B,j}^H\boldsymbol\phi_{B,j})} \tag{1.5}$$

Computed on z-displacements at the 121 TM-100492 joints (free joints only, constrained rows excluded). Optionally a mass-weighted variant (Φ_Aᵀ M Φ_B) is also reported.

Frequency error: ε_i = (f_i − f_i,ref)/f_i,ref.

Supplementary checks:
* Cross-orthogonality Φ_Aᵀ M Φ_B, which needs a common mass matrix.
* Node-line comparison against TN D-1616 Fig. 6, qualitative only.

---

### 1.6 Structural cases and diagnostic substitutions (M3b)

| Case | Mode shapes | Frequencies | Status |
|---|---|---|---|
| R | TM-100492 Table 4 (EAL FE, CAL) | published FE | M6 baseline |
| A | CalculiX S8R Model A0 (published constants) | its own | independent reconstruction |
| B | CalculiX C3D20R Model B0 (E_L, G from the measured EI/GJ) | its own | experimentally informed, not calibrated |
| diag | any mixture (e.g. R frequencies with A shapes) | substituted | mathematical sensitivity only |

**Mixed bases.**
* A full-basis frequency swap keeps each basis M-orthonormal with respect to its own mass matrix.
* Replacing individual mode shapes mixes bases that are not mutually orthogonal under any single mass matrix. Such cases are flagged, and the off-diagonal generalized masses under the common M_L are reported.
* In every case the flutter equations assume M_hh = I and K_hh = diag(ω²).

## 2. Typical section with Theodorsen aerodynamics (verification model)

### 2.1 Variables

| Symbol | Meaning |
|---|---|
| b | semichord [m] |
| a | elastic-axis position aft of midchord, in semichords |
| x_α | c.g. aft of EA, in semichords |
| r_α | radius of gyration about EA, in semichords |
| m | mass per unit span [kg/m] |
| μ = m/(πρb²) | mass ratio (note: differs from TN D-1616 μ̄) |
| ω_h, ω_α | uncoupled plunge and pitch frequencies [rad/s] |
| h | plunge, **positive down** (Theodorsen; internally h_up = −h) |
| α | pitch, positive nose-up |

### 2.2 Structural equations (per unit span)

$$\begin{bmatrix} m & m x_\alpha b\\ m x_\alpha b & m r_\alpha^2 b^2\end{bmatrix}\begin{Bmatrix}\ddot h\\ \ddot\alpha\end{Bmatrix}+\begin{bmatrix} m\omega_h^2(1+ig_h) & 0\\ 0 & m r_\alpha^2b^2\omega_\alpha^2(1+ig_\alpha)\end{bmatrix}\begin{Bmatrix}h\\ \alpha\end{Bmatrix}=\begin{Bmatrix}-L\\ M_{EA}\end{Bmatrix} \tag{2.1}$$

* Bending–torsion **inertial** coupling enters through x_α. Elastic coupling vanishes because the springs act at the EA (Gennaretti §2.2 shows the general form with x_E ≠ 0).
* L is positive up; M_EA is positive nose-up.

### 2.3 Theodorsen loads (Gennaretti Eqs. 2.12–2.23; NACA 496 Eqs. XVIII–XX)

$$L = \pi\rho b^2(\ddot h + V\dot\alpha - ba\ddot\alpha) + 2\pi\rho V b\,C(k)\,[\dot h + V\alpha + b(\tfrac12-a)\dot\alpha] \tag{2.2}$$

$$M_{EA} = \pi\rho b^2[ba\ddot h - Vb(\tfrac12-a)\dot\alpha - b^2(\tfrac18+a^2)\ddot\alpha] + 2\pi\rho V b^2(a+\tfrac12)C(k)[\dot h + V\alpha + b(\tfrac12-a)\dot\alpha] \tag{2.3}$$

$$C(k)=F+iG=\frac{H_1^{(2)}(k)}{H_1^{(2)}(k)+iH_0^{(2)}(k)},\quad k=\omega b/V \tag{2.4}$$

* The first bracket in each equation is **non-circulatory** (apparent mass and inertia); the C(k) term is **circulatory** (wake).
* C(k) is evaluated with `scipy.special.hankel2` (`theodorsen.py`). k = 0 returns exactly 1. For 0 < k < 10⁻¹⁰ the series C ≈ 1 − (π/2)k + ik(ln(k/2) + γ_E) is used. The large-k behaviour is C ≈ ½ − i/(8k) + 1/(16k²).
* Verified in M2:
  * against Bessel functions by direct quadrature (10⁻¹⁰);
  * against the modified-Bessel form K₁(ik)/(K₀(ik)+K₁(ik)) (10⁻¹²);
  * against both limits;
  * against NACA 496 Table II, with documented source errors SA-02 (OI-22).
  * Values: C(0.1) = 0.83192 − 0.17230i, C(1) = 0.53943 − 0.10027i.

**M2 verification of Eqs. 2.1–2.3 (done):**
* The equations were checked against the page images of NACA 496 pp. 8–10 (Eqs. XVIII, XX, A, C; reproduced in TP-2015-218765 App. A, PDF pp. 39–41).
  * NACA's force P acts in the +h (down) direction, P = −L.
  * κ = πρb²/M.
* The aerodynamic matrix Q(k) (f = q∞ Q q, `aero_2d.py`) was additionally compared element by element with the nondimensional coefficients of the published Matlab code (TP-2015-218765 App. B), to 10⁻¹².
* Mandatory checks, all passing:
  1. The quasi-steady limit gives lift slope 2π acting at the ¼-chord.
  2. Aerodynamic damping of pure plunge is positive (Im Q_hh < 0 for all k > 0).
  3. Divergence: **q_D = K_α/(4πb²(½ + a))** per unit span (a > −½). Issue 1 stated 2π, which was wrong (OI-23); the corrected value is verified exactly.

The convention transform q_project = T q_Theodorsen, T = diag(−1, 1), is implemented once (`typical_section.convention_transform`). Flutter results are invariant to it (tested).

### 2.4 Flutter problem (harmonic form)

$$\left[-\omega^2(\mathbf M_s+\mathbf M_a(k)) + \mathbf K_s(1+i g)\right]\hat{\mathbf x}=0 \tag{2.5}$$

where M_a(k) collects all aerodynamic terms divided by −ω², written in terms of k.
* **k-method:** solve for λ = (1 + ig)/ω² at fixed k; V = ωb/k.
* **p–k method:** §4.

### 2.5 Verification cases (detailed in roadmap V1)

1. **Analytical:** uncoupled frequencies; zero-airspeed eigenvalues; divergence speed; quasi-steady flutter boundary (closed form).
2. **Self-consistency:** k-method V_f equals p–k V_f at the g = 0 crossing to < 0.1%; time-domain state-space (rational C(k), Gennaretti eq. 2.45, 2 lag states) gives a V_f close to exact, with the difference attributable to the rational fit.
3. **Published, 2-DOF (numeric):** NASA TP-2015-218765 Table CI. The NACA 496 standard case (κ = 0.1, a = −0.4, x_α = 0.2, r_α² = 0.25, ω_α = 100 rad/s, ω_h = 50 rad/s, b = 1 ft) gives V_f = 173.26 ft/s and k_f = 0.4355.
   * Criterion: within 0.1%. Regression tolerance: half a unit of the printed last digit.
   * **M2 result:** 173.26235 ft/s and 0.4355362, the same from all three paths to 10⁻¹⁰.
4. **Published, 3-DOF:** NASA TP-20230010473 3-DOF cases (Theodorsen–Garrick biplane, e.g. Fig. 3 damping-variation case), DIG targets with tolerance set by the symbol size. A 2-DOF reduction is verified internally by making the aileron rigid (ω_β → ∞) and comparing with the independent 2-DOF code.

---

### 2.6 Three-DOF section (M2b; NACA 496 pp. 5, 8–10; NACA 741 via TP-20230010473 App. B)

**DOFs and structure.** q = [h, α, β], where β is the aileron rotation about the hinge c. NACA 496 p. 9 gives

M_s = [[M, S_α, S_β], [S_α, I_α, I_β + b(c−a)S_β], [S_β, I_β + b(c−a)S_β, I_β]] and K_s = diag(C_h, C_α, C_β),

with x_β = S_β/(Mb) and r_β² = I_β/(Mb²), reduced by the **total** mass M.

**Aerodynamics.** Eqs. XVIII–XX use T₁–T₁₄ (NACA 496 p. 5). They are written in split form

f = A q̈ + B(V)q̇ + K(V)q + d(V)C[w], with the ¾-chord downwash w = Vα + ḣ + b(½−a)α̇ + T₁₀Vβ/π + bT₁₁β̇/(2π)

(`aero_3dof.py`).
* The full nondimensional 3×3 matrix agrees with Perry's published coefficients (TP-2015-218765 App. B) to 10⁻¹¹.
* The (h, α) block equals §2.3.

**NACA 741 additions:**
* structural damping multiplies each stiffness by (1 + ig_j);
* the partial-span coefficient ξ multiplies the complete (α, β) and (h, β) entries (inertia and aerodynamics).

### 2.7 Finite-state time-domain model (M2b, V1 item 6)

**Rational approximation.** Ĉ(s̄) = c₀ + Σ r_j/(s̄ + β_j), with s̄ = pb/V. Two forms are documented in `data/raw/rational_theodorsen_approximations.csv`:
* RA1: Jones's approximation of the Wagner function (Gennaretti §2.9, p. 39);
* RA2: least squares, N = 2 (Gennaretti Eq. 2.46, p. 46).

**Lag states.** (b/V)ẏ_j = r_j w − β_j y_j. The state z = [q, q̇, y] obeys

(M_s − A)q̈ = −(K_s − K − c₀ d w₀ᵀ)q − (B_s − B − c₀ d w₁ᵀ)q̇ + d Σ y_j  (`time_domain.py`).

**Relation to the frequency-domain model.** On s = iω it is identical to the frequency-domain model with C → Ĉ(ik) (tested). Therefore:
* V_f(time domain) = V_f(p–k with Ĉ);
* the V_f difference from exact C is the approximation error;
* damping differences away from g = 0 measure the p–k approximation.

### 2.8 Verification cases added in M2b
* TP-2015-218765 Table DI (3-DOF) and Table DIII (aileron subcases): numeric, CAL.
* NACA 741 Fig. 3 (structural damping) as recomputed in TP-20230010473: DIG, tolerance 0.012 in v/(bω_α).

## 3. Doublet Lattice Method (frequency-domain, subsonic, linear potential flow)

### 3.1 Distinction from other vortex methods

| Method | Physics | Use here |
|---|---|---|
| Steady VLM | Horseshoe vortices, steady boundary condition, Prandtl–Glauert | Steady part of AIC; verification of lift slope, span loading |
| DLM | Acceleration-potential doublets, oscillatory Kernel function (Küssner/Landahl), compressible subsonic, harmonic motion, wake implicit in kernel | Unsteady AIC Q_jj(M,k) |
| Time-domain UVLM | Discrete shed wake convected in time, usually incompressible | **Not used** (outside scope) |

### 3.2 Discretisation

* Planar lifting surface at z = 0 (the zero-thickness mean surface of a symmetric wing at α = 0).
* Trapezoidal boxes with streamwise side edges, n_x chordwise × n_y spanwise.
* Spanwise strip edges are aligned in y (DLR guideline), and every strip covers the full chord.

Per box:
* **sending point l**: ¼-chord midspan (doublet line ¼-chord, P1 inner, P3 outer);
* **receiving point j**: ¾-chord midspan;
* **normal n_j** = +z (all panels defined left-to-right so that N_z > 0);
* area A_j and chord l_j.

**Root boundary condition: symmetry plane** (image wing, consistent with the wall mount and Stanford & Jacobson). Implemented by mirroring the mesh in y. The PanelAero `mirror_aerogrid_xz` offset_l issue must be avoided or worked around (OI-14).

### 3.3 AIC relation

$$\Delta\mathbf c_{p,j} = \mathbf Q_{jj}(M,k)\,\mathbf w_j,\qquad \mathbf Q_{jj} = -\left(\mathbf A^{VLM}_{jj}(M)+\mathbf A^{DLM}_{jj}(M,k)\right)^{-1} \tag{3.1}$$

* w_j is the dimensionless **normalwash** at the ¾-chord points (velocity normal to the box divided by V).
* Δc_p is the lifting pressure coefficient on box j.
* Q_jj is complex, n_j × n_j, dimensionless.

**Sign convention (fixed in M4 by derivation and tests V3-T1/T4; `aero3d/aic.py`):**
* **Δc_p = c_p,lower − c_p,upper**, positive along the panel normal +n (+z, lift positive).
* **A_jj** maps Δc_p to the *induced* normal velocity at the ¾-chord points: w_ind/V = A_jj Δc_p (positive along +n).
* **w_j is the downwash** (positive when the flow relative to the surface goes along −n, i.e. +α for a nose-up plate): w_j = −w_ind,j/V.
* Hence Δc_p = Q_jj w_j with **Q_jj = −A_jj⁻¹** (DLR Eq. 2.13).
* This is PanelAero's convention; the own implementation reproduces its reference AICs to 10⁻¹⁵.
* The planar DLM uses only P₁ (the T₂ ∝ z̄ term vanishes).

### 3.4 Normalwash from structural motion

For a box whose surface moves by w_s(x, y, t) = ŵ_s e^{iωt} (positive +z), the boundary condition of zero normal relative velocity gives the required induced normalwash:

$$\frac{w_{ind,j}}{V} = \frac{\partial \hat w_s}{\partial x}\Big|_j + i\frac{\omega}{V}\hat w_s\Big|_j,\qquad w_j = -\frac{w_{ind,j}}{V} = -\Big(\theta_j + i\frac{k}{b_{ref}}\hat w_{s,j}\Big) \tag{3.2}$$

**M4 correction:** issue 1 equated the left-hand side with the downwash w_j of §3.3. The flow-tangency condition gives the induced (upwash) velocity, and the downwash is its negative. It is implemented in `aero3d/loads.downwash`. In matrix form, using the sign of §3.3:

$$\mathbf w_j = -(\mathbf D^1_{jk} + i k\,\mathbf D^2_{jk})\,\mathbf u_k \tag{3.3}$$

* u_k are aerodynamic-grid displacements and slopes: plunge at the ¾-chord point and slope ∂w/∂x.
* D¹ is the slope (steady) part, dimensionless.
* D² = (1/b_ref) × [plunge-selection], in 1/m, so that ik D² is dimensionless.

Check: for a rigid plate pitching by α (nose-up), w_s = −(x − x_p)α, so ∂w_s/∂x = −α and w_j = +α.
* The resulting Δc_p is positive on every box (tests V3-T1 and V3-T4 pass).
* Plunge at k > 0 gives Im(F) < 0, i.e. positive aerodynamic damping (tested for M = 0 and 0.678, k = 0.05–1).
* The 2-D limit reproduces Theodorsen's signs and phases for lift and moment in plunge and pitch (M4 §6).

### 3.5 Aerodynamic loads and integration

Box force (normal, +z) at the ¼-chord point l of box j:

$$F_j = q_\infty A_j\,\Delta c_{p,j} \;\Rightarrow\; \mathbf F_k = q_\infty\,\mathbf S_{kj}\,\Delta\mathbf c_{p,j} \tag{3.4}$$

S_kj maps box pressure to a force at the ¼-chord point. Equivalently it is a force plus a moment about the ¾-chord point in the u_k (plunge, slope) DOF set. It has units of m² for the force rows and m³ for the moment rows.

### 3.6 Subsonic compressibility

* Prandtl–Glauert scaling in VLM (x/β, β = √(1 − M²)).
* The compressible Kernel in DLM (M enters the kernel explicitly).
* Valid for M < 1, linear and inviscid. It does not represent shocks, so it is not valid for transonic dips.

### 3.7 Parabolic vs quartic integration

* **Quartic** (Rodden 1998; 5 points, Desmarais integrals): **AGARD baseline (M4 decision, 2026-11-24).** Reason, from the M4 evidence:
  * Desmarais |ΔI₁| ≤ 1.2×10⁻⁴ vs Laschka ≤ 4×10⁻³ against quadrature;
  * the spanwise integration is within 10⁻³ of brute-force quadrature (parabolic: 3×10⁻²);
  * the steady-kernel lift agrees with the VLM to ≤ 0.15% at M 0.678 on the 45°-swept wing (parabolic: 0.75–1.3%).
* **Parabolic** (Rodden 1971; 3 points, Laschka): cross-check.
  * On AGARD 16 × 32 the GAF-like difference is ≤ 0.3% for k ≤ 0.21 (all subsonic flutter k), 0.58% at (M 0.678, k 0.3) and 0.66–0.9% at k 0.5–1.
  * The issue-1 criterion (< 0.5% for k ≤ 0.3) is therefore **not met** at (0.678, 0.3) (OI-30).
* Panel aspect ratio ≤ 3 is required (DLR guideline < 3–4). Adequacy is demonstrated by convergence (§3.9, M4 §8), not by rules of thumb.

**Box-size guideline for AGARD.** The flutter k_s is ≤ 0.21 (subsonic points). At k_max = 1.0, the shed-wake wavelength is 2πb_ref/k ≈ 1.76 m, which is much longer than any box. Accuracy is therefore governed mainly by chordwise pressure-gradient resolution (LE singularity), not by wavelength. Convergence is still demonstrated (§3.9).

### 3.8 Structural–aerodynamic interpolation (spline)

$$\mathbf u_k = \mathbf G_{ka}\,\mathbf u_a, \qquad \mathbf F_a = \mathbf G_{ka}^T\,\mathbf F_k \tag{3.5}$$

Using the **same** G for displacements and its **transpose** for forces guarantees virtual-work equivalence: δu_aᵀ F_a = δu_kᵀ F_k.

**Implemented in M5 (`src/agard_flutter/coupling/`):**
* **Baseline: slope-augmented infinite plate spline "IPS-R".**
  * The IPS passes through the 121 TM joints plus virtual points just outside every free edge (LE, TE, tip).
  * The virtual points carry the first-order Taylor extrapolation w ± δ·dw/dx (LE/TE) and w + δ·dw/dy (tip), using the published FE rotations; δ = 0.25 × the joint spacing.
  * The operator acts on the extended structural vector [w; dw/dx; dw/dy] (3 × 121) and reproduces linear fields exactly.
  * Reason: with deflections only, the interpolants cannot recover the edge slopes. Against the independent FE rotations, the plain-IPS slope error is 4–20% for modes 1–4 (concentrated on the edges); IPS-R gives 2–10%.
* **Sensitivity variants:**
  * plain IPS on w;
  * a two-stage cubic spline on the structured 11 × 11 joint grid (exact for separable cubics);
  * IPS-R with δ = 0.1;
  * plain IPS without the constrained root joints (boundary-condition sensitivity).
* **Root boundary condition:** joints 3–9 (w = 0) are spline points. The root corners are free, and no extra clamp is imposed.

Originally planned (issue 1): **Infinite Plate Spline (IPS, Harder & Desmarais)** on z-displacements of the structural surface nodes (or the 121 TM joints).
* Slopes ∂w/∂x at the ¾-chord points are obtained by analytic differentiation of the spline. Finite differences are not used.
* Alternative, for verification: a Hermite-type fit through w and the TM rotation columns, using ∂w/∂x = −θy and ∂w/∂y = +θx (OI-04 closed); or direct FE shape-function interpolation from the CalculiX mesh.

Interpolation verification:
1. Rigid-body heave and pitch reproduced exactly.
2. Analytic test fields such as w = x² + xy reproduced with known error.
3. Total-force and moment conservation (Σ F_a = Σ F_k; moment about any point).
4. Virtual-work identity to machine precision.

### 3.9 Generalized aerodynamic forces

$$\mathbf Q_{hh}(M,k) = \boldsymbol\Phi_{kh}^T\,\mathbf S_{kj}\,\mathbf Q_{jj}(M,k)\,(\mathbf D^1_{jk}+ik\mathbf D^2_{jk})\,\boldsymbol\Phi_{kh},\qquad \boldsymbol\Phi_{kh}=\mathbf G_{ka}\boldsymbol\Phi_{ah} \tag{3.6}$$

**As implemented (M5, `coupling/gaf.py`), with one interpolant H (operators H_j, H_xj at the ¾-chord points and H_l at the ¼-chord load points, all from the same spline):**

$$\mathbf W_j = -\Big(\mathbf H_{xj} + i\frac{k}{b_{ref}}\mathbf H_j\Big)\boldsymbol\Phi_s,\quad \mathbf A(M,k)\,\Delta\mathbf C_p = -\mathbf W_j,\quad \mathbf F_l = \mathrm{diag}(A_p)\,\Delta\mathbf C_p,\quad \mathbf Q_{hh} = (\mathbf H_l\boldsymbol\Phi_s)^T\mathbf F_l = \boldsymbol\Phi_s^T(\mathbf H_l^T\mathbf F_l) \tag{3.6a}$$

* **Row i** = receiving (virtual) mode; **column j** = excitation mode. Q_ij is the work of the loads of mode j on the displacements of mode i, per unit q∞ and per unit ξ_j.
* **Forces** return to the structure only through H_lᵀ, the transpose of the displacement map at the load points. Virtual work δw_sᵀF_s = (H_lδw_s)ᵀF_l holds identically (verified to 10⁻¹²).
* **Signs:** Re Q_ii > 0 acts as negative stiffness; Im Q_ii < 0 is positive aerodynamic damping (e^{+iωt}). The half model is wall-mounted, so loads are integrated over the physical half wing only.

$$\mathbf f_h = q_\infty\,\mathbf Q_{hh}(M,k)\,\boldsymbol\xi \tag{3.7}$$

| Quantity | Dimensions (n_h modes, n_j boxes) | Units |
|---|---|---|
| Φ_kh (plunge rows) | 2n_j × n_h | m per unit ξ |
| D¹, ikD² | n_j × 2n_j | –, 1/m |
| Q_jj | n_j × n_j | – |
| S_kj | 2n_j × n_j | m², m³ |
| Q_hh | n_h × n_h complex | **m** (M5 erratum: issue 1 stated m²; with φ [m/m], A_p [m²] and Δc_p per unit ξ [1/m], Q_ij = Σφ_i A Δc_p,j is in m, consistent with the dimensional check below) |
| q∞ Q_hh ξ | n_h | N (generalized force) |

**Dimensional check:** with M_hh = I [kg] and ξ [m], q∞Q_hh [Pa·m = N/m] matches K_hh [N/m]. ✓ (Verified numerically in M5 through the mode-scaling identity Q(ΦS) = S Q(Φ) S and invariant flutter-matrix eigenvalues.)

**GAF convergence:**
* Refine (n_x, n_y) over at least 3 levels, for example 8×16, 12×24, 16×32 and 24×48.
* Require |ΔQ_hh,ij| / max|Q_hh| < 1% between the last two levels for k ∈ {0, 0.05, 0.1, 0.2, 0.5, 1.0} and M ∈ {0.499, 0.678, 0.901}.
* Require the flutter-speed change between the last two levels to be < 0.5%.

### 3.9b Structural-basis aerodynamic matrix (M3b)

Eq. 3.6a is linear in the structural vector Φ_s. Collecting everything that does not depend on the modes:

$$\mathbf Q_{hh}(M,k)=\boldsymbol\Phi_s^T\,\mathbf Q_{ss}(M,k)\,\boldsymbol\Phi_s,\qquad
\mathbf Q_{ss}=\mathbf H_l^T\,\mathrm{diag}(A_p n_z)\,\mathbf A(M,k)^{-1}\Big(\mathbf H_{xj}+i\frac{k}{b_{ref}}\mathbf H_j\Big) \tag{3.6b}$$

**Dimensions.**
* Q_ss is n_s × n_s: 363 × 363 for IPS-R (structural vector [w; ∂w/∂x; ∂w/∂y] at the 121 joints), 121 × 121 for plain IPS.
* With Φ_s dimensionless (m/m) and slopes in 1/m, Q_ss has units m² per unit w-component, and Q_hh is in m as before.

**Scope of validity.**
* Q_ss depends on the aerodynamic mesh, the DLM method, M, k, the joint coordinates, the constraint flags (which select the IPS-R virtual edge points) and the interpolation method. It does **not** depend on the modes.
* Every modal set given at the same 121 joints with the same constraint flags therefore has its exact GAF from one Q_ss: the TM modes, the CalculiX modes, and crossed or redistributed variants.
* Checked:
  * Φ_Rᵀ Q_ss Φ_R equals the frozen M6 dense tables to 10⁻¹⁵;
  * the direct M5 evaluation is matched for arbitrary non-modal shapes (unit test).

**Basis changes.**
* Φ → ΦS gives Q → SᵀQS (signs, scaling).
* GAFs of two different modal bases are compared either after sign alignment (S = diag(±1) from the MAC pairing), or in a common basis: with C = (Φ_Rᵀ M_L Φ_R)⁻¹ Φ_Rᵀ M_L Φ_X (common joint-lumped mass M_L), Q_R expressed in the X basis is CᵀQ_R C.
* Raw entries of differently normalised bases are never compared directly.

---

### 3.10 Implementation and reduced frequency (M4, `src/agard_flutter/aero3d/`)

* **Reduced frequency:** the kernel uses k_d = ω/V [1/m] (DLR Eq. 2.1). The project k = ωb_ref/V is converted **once** in `aic.k_dimensional` (k_d = k/b_ref). The Nastran k_N = ωc_ref/(2V) is converted by `aic.k_from_nastran`.
  * Test: AIC(mesh·s, k, b_ref·s) = AIC(mesh, k, b_ref), and AIC depends only on k/b_ref.
* **VLM:** vector Biot–Savart horseshoes (bound segment P1→P3, semi-infinite legs along +x), Prandtl–Glauert x → x/β, and Γ/V = Δc_p A/(2b) with the physical panel chord (DLR Eqs. 2.4–2.13).
* **DLM:** unsteady increment D(M, k) with the steady kernel parts subtracted (DLR Eqs. 2.14–2.66), so A_jj(M, k) = A_VLM(M) + D(M, k).
* **Symmetry plane:** image panels (mirror in y = 0, re-ordered left-to-right) with Δc_p,image = ±Δc_p. The PanelAero `mirror_aerogrid_xz` offset issue (OI-14) is not inherited.
* **Solution:** Δc_p by LU solve of A Δc_p = −w; Q = −A⁻¹ is formed explicitly only for inspection. Condition numbers on AGARD meshes are O(10)–O(10²).

### 3.11 Zero-frequency relationship between VLM and DLM

* With the steady kernel parts subtracted, D(M, k) → 0 linearly in k (verified: ‖A(k) − A_VLM‖/‖A_VLM‖ ∝ k down to 10⁻⁸). The unsteady AIC therefore equals the VLM AIC at k = 0 by construction.
* Independently, the DLM's **own** steady kernel (steady = 'kernel', no VLM) reproduces the VLM lift.
  * Compressibility enters the kernel through β in R and u₁, and the VLM through geometric stretching.
  * AGARD lift agrees to ≤ 0.15% (quartic) and ≤ 1.3% (parabolic) at M 0–0.678.
  * This verifies the Mach dependence and the equivalence statement of DLR Sect. 2.1.

### 3.12 Reduced-frequency range for AGARD (M4 §9)
* Subsonic validation points: k_f = 0.208 (M 0.499) and 0.136 (M 0.678), derived (k = ω b_s / V) from the measured flutter points of NASA TN D-1616 (Yates, Land, Foughner 1963), Table II.
* The measured modes 1–4 (9.6–98.5 Hz; NASA TN D-1616, reproduced in NASA TM-100492) give k = 0.07–1.0 at V_f, and 0.05–2.0 over 0.5–1.5 V_f (derived).
* **k-table:** {0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0}, to be densified at k ≤ 0.3 for the p–k interpolation in M6. This matches the 0–2.0 range used by Stanford & Jacobson.

---

## 4. p–k method

### 4.1 Governing equation

Using Hassig's p–k approximation, the aerodynamic matrix is evaluated at k = ω b_ref/V and its imaginary part acts as damping:

$$\left[\mathbf M_{hh}p^2 + \left(\mathbf B_{hh} - \frac{q_\infty b_{ref}}{V\,k}\mathbf Q^I_{hh}(M,k)\right)p + \left(\mathbf K_{hh} - q_\infty \mathbf Q^R_{hh}(M,k)\right)\right]\boldsymbol\xi = 0 \tag{4.1}$$

| Term | Meaning | Units |
|---|---|---|
| p | complex eigenvalue, p = ω(γ + i) | 1/s |
| M_hh, B_hh, K_hh | modal mass, viscous-equivalent damping (Eq. 1.4), stiffness | kg, kg/s, N/m |
| q∞ = ½ρV² | dynamic pressure at the matched point | Pa |
| Q^R, Q^I | Re and Im of Q_hh(M,k) | **m** (M6 correction: issue 1–5 stated m² here; see §3.9 and §4.1a) |
| q∞ b_ref Q^I/(Vk) = q∞ Q^I/ω | aerodynamic damping | kg/s |

Derivation of the damping term: for harmonic motion i Q^I_hh ξ ≡ (b_ref/V)·(Q^I/k)·ξ̇ (corrected in M18.0: an extra factor k stood on the left-hand side; Eq. 4.1 and the code were always correct). This uses the identity ω = kV/b_ref, so i Q^I = Q^I (iω)/ω.

### 4.1a Dimensional audit of the assembled modal equation (M6)

Generalized coordinates ξ [m]; mode shapes φ dimensionless (m of displacement per m of ξ); slopes ∂φ/∂x [1/m]; unit modal mass Φᵀ M Φ = I [kg].

| Term of Eq. 4.1 (per unit ξ) | Expression | Units | Equals |
|---|---|---|---|
| inertia | M_hh p² | kg · s⁻² | N/m |
| viscous structural damping | B_hh p, B_ii = g ω_i | kg s⁻¹ · s⁻¹ | N/m |
| stiffness | K_hh = diag(ω_i²) (× 1 kg) | kg s⁻² | N/m |
| aerodynamic stiffness | q∞ Q^R | Pa · m | N/m |
| aerodynamic damping | (q∞ b_ref/(V k)) Q^I p = (q∞/ω) Q^I p | Pa · m · s · s⁻¹ | N/m |
| k-method, Eq. 4.2 | ρ b_ref² Q/(2k²) vs M_hh | kg m⁻³ · m² · m | kg |
| generalized force, Eq. 3.7 | q∞ Q ξ | Pa · m · m | N |

**Why Q is in metres.**
* The normalwash per unit ξ_j is W = −(∂φ_j/∂x + i(k/b_ref)φ_j) [1/m]. This is dimensionless downwash per metre of ξ_j.
* The AIC is dimensionless, so Δc_p per unit ξ_j is in 1/m.
* The panel force per q∞ is A_p Δc_p [m² · 1/m = m].
* The virtual work on mode i uses the dimensionless φ_i: Q_ij = Σ φ_i A_p Δc_p,j [m].
* Hence q∞ Q_ij ξ_j is a force [N], the generalized force conjugate to ξ_i [m] (work in J).

The statement holds **only** with this normalisation. If φ carried units (e.g. modal coordinates dimensionless and φ in m), Q would be in m³ and q∞Q in N·m. The project fixes φ dimensionless through the unit-modal-mass convention (§1.2).

**Numerical verification (tests `tests/unit/test_flutter3d.py`):**
* the full equation re-expressed in millimetres gives V_f × 1000 with ω and k unchanged (1e-9), whereas a dimensionally wrong Q (m² scaling) changes the solution;
* mode-scaling invariance of the flutter point (1e-10);
* ρ = 0 eigenvalues equal i ω_i (1e-10).

### 4.2 Algorithm (per velocity V, per mode r)

1. Start with k⁽⁰⁾ = ω_r b_ref/V (the structural frequency of mode r).
2. Interpolate Q_hh(M, k) from the tabulated k-set. **The interpolation scheme is fixed:** cubic spline on Re and Im separately, in k, with tabulated points including k = 0 and a dense set at k ≤ 0.3.
3. Solve the 2n_h first-order state-space eigenproblem

   $$\begin{bmatrix}0 & \mathbf I\\ -\mathbf M^{-1}\mathbf K_{eff} & -\mathbf M^{-1}\mathbf B_{eff}\end{bmatrix}$$

   Select the root p_r tracked as mode r (§4.4).
4. Update k = Im(p_r) b_ref / V.
5. Repeat until |Δk| ≤ tol_abs + tol_rel·k. Non-convergence is reported, never silently accepted.
   * **M2 implementation (`pk_solver.py`):**
     * Defaults: tol_abs = 10⁻¹², tol_rel = 10⁻¹¹, at most 200 iterations.
     * Under-relaxation is applied when |Δk| stops contracting. If the iteration still fails, a Brent solve of Im p(k)·b/V − k = 0 is used.
     * Root selection is by mass-weighted MAC and eigenvalue proximity to the previous velocity's converged root (kept fixed during the iteration).
     * The convergence study is in M2 §8. Tolerances of 10⁻⁶/10⁻⁵ give V_f to about 10⁻⁸ relative for the typical section.
6. Output, per V and mode r:
   * f = Im(p)/2π;
   * γ = Re(p)/Im(p) and g = 2γ;
   * k;
   * the eigenvector.

Real (non-oscillatory) roots, divergence-type with Im(p) → 0, are flagged and treated separately (k → 0 limit, Q(0) from the steady VLM). M2 flags them (`oscillatory = False`) and excludes them from damping output. The static k = 0 branch was still open at the time of writing (OI-24, since CLOSED in M2b §6); its current treatment is §4.6a below (exact static criterion; divergence speeds by a sampled sign-change search of det(K − qQ(0)), `stability.divergence_speeds`).

### 4.2a Interpolation of Q_hh(M, k) in k (M6, `coupling/gaf_interp.py`)

* Re Q and Im Q of each entry are interpolated with the same scheme on the same nodes: linear, PCHIP, or cubic not-a-knot.
* **Low-k treatment `klnk`:** on 0 < k < k₁, Im Q = a k + b k ln k is fitted exactly through k₁ and k₂ (Im Q(0) = 0 built in). This is the 3-D analogue of Theodorsen's G(k) ~ k ln k, which no polynomial in k can follow.
* **No extrapolation:** k > k_max raises an error. The p–k sweep therefore starts at V_start = 1.15 ω_max b_ref/k_max.
* **Selection rule (pre-registered, `docs/m6_preregistration.md`):** minimum held-out error against DLM points computed independently between the M5 nodes. The selected scheme and its errors are in M6 report §5.

The issue-1 text of §4.2 step 2 ("cubic spline … fixed") is superseded by this rule.

### 4.3 Matched-point analysis (AGARD)

**M6 resolution of OI-13.** V = M a and q = ½ρV². Three conventions are distinguished, and every result states which one it uses:

| Convention | Held constant | Swept | Output | Use |
|---|---|---|---|---|
| fixed_M_rho | M (Q at the test M), ρ = ρ_test | V | V_f, ω_f, q_f = ½ρ_testV_f², FSI | **primary** (benchmark_definition §5); implied a_f = V_f/M is reported against a_test = V_test/M |
| fixed_M_V (matched V) | M, V = M a_test | ρ | ρ_f, q_f = ½ρ_fV_test² | TDT procedure (flutter is reached by raising stagnation pressure at constant Mach); boundary ρ_f(V) frozen before comparison |
| fixed_rho_sweep | ρ, Q at one M | V | V–g diagrams | diagnostic only; not a physical M(V) path |

Tabulated M, V, ρ and q are never combined independently. q is always ½ρV² of the quantities actually used. Tabulated q enters only the comparison (OI-01 band).

Original issue-1 text, kept for reference:

* For each test point, fix M and ρ (EXP), sweep V, and find V_f where g crosses zero.
* Because M is fixed while V varies, the analysis is **not** a matched point except at V = M·a∞. A matched-point iteration is therefore added: recompute a∞ = V_f/M and repeat until consistent.
* Alternatively, report the "fixed M, fixed ρ" result together with the implied a∞ against the tunnel speed of sound V_test/M_test (1056–1134 ft/s for model 3).
* **Primary output:** V_f, ω_f, flutter-speed index V_f/(b_s ω_α √μ̄), ratio ω_f/ω_α and q_f, each compared with Table II.

### 4.4a Initial roots by density continuation (M6)

When the first velocity of a sweep is already strongly aeroelastic, in-vacuo mode shapes are poor references. At M 0.499 with 6 modes, V_start = 141.5 m/s gave a selection MAC of 0.72 for the torsion root.

The roots at V_start are therefore obtained by continuation in density at fixed V_start:
* ρ goes from 0 to ρ_test in 20 steps, with bisection when the MAC falls below 0.9;
* this starts from the in-vacuo modes and keeps k inside the tabulated range;
* the minimum step MAC on AGARD is 0.998.

They are passed to `pk_sweep(initial=…)`. The default behaviour of `pk_sweep` is unchanged.

### 4.4 Mode tracking

* Track roots between velocity steps by maximum eigenvector correlation (complex MAC between consecutive eigenvectors), with proximity in p as a tiebreaker.
  * M2 uses the **mass-weighted** MAC |aᴴMb|²/((aᴴMa)(bᴴMb)), which is independent of DOF units.
  * Branches are assigned by the Hungarian algorithm on the cost (1 − MAC) + ½|Δp|/|p|.
  * A step is bisected when the selection MAC is below 0.9, a solve fails, or two roots select the same eigenvalue.
* Velocity step refinement is automatic where the MAC drops below 0.9 or roots cross.
* Never sort by frequency alone; frequency coalescence is exactly where sorting fails.

### 4.5 Flutter detection

* Bracket the sign change of g for each tracked mode and refine by Brent's method on V, with tolerance 10⁻⁴ V.
* Report all crossings, including hump modes and re-stabilisation (TP-20230010473 shows these exist).
* **Numerically neutral roots (M3b, 2026-11-24).** A bracket is skipped if max(|g_a|, |g_b|) ≤ g_noise = 10⁻⁹. Such a root is reported as an `inert_branch` if |g| ≤ g_noise at every oscillatory point of the sweep.
  * Reason: a purely in-plane mode (CalculiX mode 6, w ≈ 10⁻¹¹) has no aerodynamic coupling, so its g is round-off (±10⁻¹⁴). Brent bracketing on that noise fails or reports spurious crossings.
  * Effect on verified cases: none. Every M2/M6 root has |g| ≫ 10⁻⁹ away from its crossings, and M6 is reproduced exactly.

### 4.6 k-method (V–g) for comparison

$$\left[\mathbf K_{hh}^{-1}\left(\mathbf M_{hh} + \frac{\rho b_{ref}^2}{2k^2}\mathbf Q_{hh}(M,k)\right)\right]\boldsymbol\xi = \lambda\,\boldsymbol\xi,\quad \lambda=\frac{1+ig}{\omega^2} \tag{4.2}$$

This gives ω = 1/√Re λ, g = Im λ/Re λ and V = ωb_ref/k. The required damping g is **artificial** except at g = 0, so subcritical k-method damping is not physical (Gennaretti §2.8). p–k and k-method flutter points must coincide to < 0.1%. This is a mandatory consistency check (V7).

**Sign check of Eq. 4.2:**
* Aerodynamic force f_h = +q∞Q_hh ξ on the right-hand side.
* Hence −ω²Mξ + K(1 + ig)ξ − q∞Qξ = 0.
* Substitute q∞ = ½ρω²b²/k² and divide by ω².
* This gives K(1 + ig)/ω² ξ = (M + ρb²Q/(2k²))ξ ✓.

### 4.6a Root classification and stability assessment (M2b, `stability.py`)
* **Four classes:** stable or unstable × oscillatory or non-oscillatory. A root is non-oscillatory if |Im p| ≤ 10⁻⁹|p|.
* g and f are defined **only** for oscillatory roots; they are NaN otherwise and are never plotted.
* **Assessment at each V:**
  * tracked p–k roots;
  * all real roots of the p–k problem at k → 0;
  * the exact static criterion: eigenvalues of K⁻¹(K − qQ(0)).
* **Divergence:** det(K − qQ(0)) = 0.
* **p–k limitation (OI-27):** strongly damped roots can appear as spurious real roots, or the p–k branch can fold (no consistent k). The solver reports a fold explicitly.

### 4.6b k-method onset/recovery labels (M6)

Along a k-method branch V(k) = ω(k)b/k need not be monotonic. On the AGARD torsion branch at M 0.678, V decreases with decreasing k near the neutral point. The k-method "onset/recovery" label, defined along increasing V of a branch, is then ambiguous.

* The **neutral point** (V, ω, k) is unaffected: it equals the p–k point to 10⁻¹⁴.
* The physical direction is always taken from p–k.
* The k-method counterpart is paired by eigenvector MAC and V, regardless of its label.

### 4.7 Outputs and plots

* V–g and V–f diagrams per mode.
* Root locus in the p-plane.
* k vs V.
* The flutter eigenvector, shown as the complex mode shape on the planform with amplitude and phase.
* GAF Nyquist plots Q_ij(k), cf. Stanford & Jacobson Figs. 4–5.

---

## 5. Similarity parameters and output metrics

| Quantity | Definition | Note |
|---|---|---|
| μ̄ | m̄/(ρ v), v = π s (c_r² + c_r c_t + c_t²)/12 (frustum, Fig. 1 dims: 4.6034 ft³ = 0.130354 m³) | TN D-1616 definition |
| Flutter-speed index | V_f/(b_s ω_α √μ̄), b_s = 0.279349 m, ω_α = 239.3 rad/s (model 3) | Preferred comparison metric (TM-100492) |
| Frequency ratio | ω_f/ω_α | |
| k_s | ω_f b_s/V_f | |
| Error metrics | ε_V = (V_f,calc − V_f,exp)/V_f,exp, same for index, q, ω | Report signed |

## 6. Assumptions list (ASM)

1. Linear structure; small displacements; plate kinematics adequate for modes 1–5.
2. Linear, inviscid, subsonic, zero-thickness aerodynamics with a flat wake in the mean plane.
3. Symmetry plane at the root, neglecting the wall boundary layer (δ* ≤ 0.8 in per TM-100492).
4. Tunnel-wall interference neglected (16-ft TDT; semispan 2.5 ft).
5. No static aeroelastic preload (symmetric wing, zero lift).
6. Damping as in §1.4.
7. Freon effects irrelevant (air data only).
