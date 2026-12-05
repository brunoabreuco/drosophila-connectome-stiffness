# Numerical Stiffness in Biological Neural Networks: The *Drosophila melanogaster* Connectome

> *Rigidez numérica em redes neurais biológicas — o conectoma da Drosophila melanogaster como estudo de caso*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/brunoabreuco/drosophila-connectome-stiffness/blob/main/drosophila_connectome_stiffness.ipynb)

**Course:** Numerical Calculus (*Cálculo Numérico*) — ICT / UNIFESP  
**Repository:** `drosophila-connectome-stiffness`

## Authors

- Bruno de Abreu Correia
- Felipe Scarpin Mesquita
- Guilherme Pombo Takayama Augusto
- Júlia Cristina Perroni de Martini Pereira

## Objectives

This project investigates numerical stiffness arising in biological neural networks using real synaptic connectivity data from the *Drosophila melanogaster* central brain (`hemibrain:v1.2.1` via NeuPrint):

- **(a) ODE System Construction:** Build the linear system of Ordinary Differential Equations (ODEs) $\frac{d\mathbf{x}}{dt} = A\mathbf{x}$ from real synaptic connectivity data.
- **(b) Spectral & Conditioning Analysis:** Relate the eigenvalues and condition number $\kappa_2(A)$ of the system matrix to numerical stiffness (stiffness ratio $S(A)$ and critical explicit time step $h_{\text{crit}}$).
- **(c) Explicit vs. Implicit Integrators:** Compare explicit (Explicit Euler, RK4) and implicit (Implicit Euler, Implicit Trapezoidal / Crank–Nicolson) integration methods in terms of stability, error, and computational cost.
- **(d) Analytical Validation:** Validate the numerical integrators against the exact analytical solution (matrix exponential `scipy.linalg.expm`) on a reduced linear subsystem ($N = 20$).
- **(e) Synthetic Network Control:** Compare the numerical stiffness of the biological connectome against synthetic Erdős–Rényi control networks of matching size, edge count, and total synaptic weight.

## Key Results

- **Connectome Subnetworks (`PB`, Protocerebral Bridge):** Extracted the main subnetwork ($N = 120$, $7,392$ directed connections, $109,886$ synapses) and reduced validation subsystem ($N = 20$) from `hemibrain:v1.2.1`. Synaptic in-degrees exhibit a $285.2\times$ disparity between the top integrator hub `LPsP` ($d_{\max} = 3,708$) and peripheral neuron `OA-VPM3` ($d_{\min} = 13$).
- **Spectral Stiffness & Conditioning ($N = 120$):** Gershgorin disks and eigenvalue analysis yield stiffness ratio $S(A) = 3,722.86$ and condition number $\kappa_2(A) = 8,159.90$, restricting explicit methods to sub-millisecond steps ($h_{\text{crit, EE}} = 0.537\text{ ms}$, $h_{\text{crit, RK4}} = 0.748\text{ ms}$).
- **Analytical Validation ($N = 20$):** All four custom-implemented integrators match the exact solution $e^{At}\mathbf{x}_0$ (`scipy.linalg.expm`) and achieve their theoretical convergence orders $p = 1, 1, 2, 4$ (empirical slopes $1.00$, $1.00$, $2.00$, and $4.03$) down to `float64` machine precision.
- **Stability & LU Speedup ($N = 120$, $T = 1\text{ s}$):** Explicit integrators blow up for $h > h_{\text{crit}}$, whereas $A$-stable implicit methods remain stable across all tested step sizes and outperform explicit schemes for steps above the explicit stability barrier ($h > h_{\text{crit}}$). Pre-factoring $PM = LU$ outside the time loop yields roughly a $7.5\times$–$13\times$ speedup over per-step `np.linalg.solve` (timings depend on hardware and run, while errors are deterministic), enabling Crank–Nicolson at $h = 10.0\text{ ms}$ to integrate the slow regime up to $T = 1\text{ s}$ in $5.49\text{ ms}$ ($18.8\times$ faster than RK4 at $h = 0.50\text{ ms}$, $103.18\text{ ms}$) with final error $E_\infty(1.0\text{ s}) = 6.33 \times 10^{-7}$ (while incurring a larger $10\text{ ms}$ transient error: $E_\infty(10\text{ ms}) = 5.09 \times 10^{-2}$ for CN vs. $1.01 \times 10^{-7}$ for RK4).
- **Erdős–Rényi Synthetic Controls ($N = 120$, 10 seeds):** Preserving $M = 7,392$ edges and $\sum W_{ij} = 109,886$, replacing the real topology with shuffled-weight random graphs ($G_{\text{ER-shuf}}$) drops $S(A)$ from $3,722.86$ to $1,393.66$ and $\kappa_2(A)$ from $8,159.90$ to $1,487.79$, whereas also uniformizing edge weights ($G_{\text{ER-unif}}$) yields a much smaller additional drop to $1,128.98$ and $1,160.99$ (total reductions of $3.30\times$ and $7.03\times$), indicating that most of the stiffness and conditioning is associated with biological hubs and directed structure. At $h = 1.00\text{ ms}$, $10/10$ random controls remain stable while the real connectome explodes.

## Project Structure

```text
drosophila-connectome-stiffness/
├── drosophila_connectome_stiffness.ipynb   # End-to-end Google Colab notebook (Parts 1–5)
├── src/                                    # Core Python modules
│   ├── connectome.py                       # NeuPrint API client, matrix builder, Fig. 1
│   ├── spectral.py                         # Eigenvalues, Gershgorin disks, conditioning, Fig. 2 / Table 2
│   ├── integrators.py                      # Hand-written integrators & expm validation, Fig. 3 / Table 3
│   ├── benchmarks.py                       # Stability & LU cost benchmarks, Figs. 4–5 / Table 4
│   └── erdos_renyi.py                      # Synthetic Erdős–Rényi controls, Fig. 6 / Table 5
├── scripts/                                # CLI scripts to reproduce each stage
│   ├── extract_connectome.py               # Part 1: Connectome extraction & Fig. 1
│   ├── spectral_analysis.py                # Part 2: Spectral analysis & Fig. 2 / Table 2
│   ├── validate_integrators.py             # Part 3: Analytical validation (N=20) & Fig. 3 / Table 3
│   ├── benchmark_stability.py              # Part 4: Stability & cost (N=120) & Figs. 4–5 / Table 4
│   └── erdos_renyi_control.py              # Part 5: Erdős–Rényi control & Fig. 6 / Table 5
├── data/                                   # Extracted connectome CSVs (W_real_N120, W_real_N20, neurons_N120)
├── results/
│   ├── figures/                            # Generated 300 DPI PNG figures (fig1–fig6)
│   └── tables/                             # Generated CSV & LaTeX tables (tab2–tab5)
├── report/                                 # LaTeX report source (main.tex, referencias.bib, figures)
├── .github/workflows/compile-report.yml    # GitHub Actions CI workflow to compile the PDF report
├── requirements.txt                        # Python dependencies
├── .gitignore
└── README.md
```

## Setup & Execution

### Option 1: Google Colab
Click the **Open in Colab** badge at the top of this page to run `drosophila_connectome_stiffness.ipynb` directly in your browser.

### Option 2: Local Execution

1. Install Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. *(Optional)* Only needed if re-fetching raw connectivity from NeuPrint instead of using the cached CSVs in `data/`: store your NeuPrint API token in a local `.env` file (ignored by Git):

   ```env
   NEUPRINT_TOKEN=your_token_here
   ```

3. Run the reproduction scripts from the repository root:

   ```bash
   python scripts/extract_connectome.py
   python scripts/spectral_analysis.py
   python scripts/validate_integrators.py
   python scripts/benchmark_stability.py
   python scripts/erdos_renyi_control.py
   ```

### Compiled PDF Report (GitHub Actions)
The LaTeX report (`report/main.tex`) is compiled automatically by `.github/workflows/compile-report.yml`. The compiled PDF (`relatorio-calculo-numerico-pdf`) is available as a downloadable build artifact in the **Actions** tab on GitHub.
