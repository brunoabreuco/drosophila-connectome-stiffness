"""
Módulo de integradores numéricos de EDOs implementados à mão (explícitos e implícitos)
e validação analítica via exponencial de matriz (scipy.linalg.expm) no subsistema N = 20.

Pares de métodos validados:
  - Par de 1ª ordem  : Euler Explícito vs. Euler Implícito (O(h^1))
  - Par de ordem sup.: Trapézio Implícito / Crank-Nicolson (O(h^2)) vs. RK4 Explícito (O(h^4))

Projeto Final de Cálculo Numérico — ICT / UNIFESP.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import expm, lu_factor, lu_solve


DEFAULT_VALIDATION_STEP_SIZES: Tuple[float, ...] = (
    5.0e-4,
    2.5e-4,
    1.0e-4,
    5.0e-5,
    2.5e-5,
    1.0e-5,
    5.0e-6,
    2.5e-6,
)


def build_initial_condition(n: int, seed: int = 42) -> np.ndarray:
    """
    Gera a condição inicial padrão reprodutível x0 in R^n:
    vetor aleatório positivo fixo (seed = 42) normalizado na norma Euclidiana (||x0||_2 = 1).
    """
    rng = np.random.default_rng(seed)
    raw = rng.random(n, dtype=np.float64)
    norm_2 = float(np.linalg.norm(raw, ord=2))
    if norm_2 <= 0.0:
        raise ValueError("Generated initial condition vector has zero norm.")
    return raw / norm_2


# =============================================================================
# 1. MÉTODOS EXPLÍCITOS (IMPLEMENTADOS À MÃO)
# =============================================================================


def explicit_euler(
    A: np.ndarray,
    x0: np.ndarray,
    h: float,
    n_steps: int,
    overflow_threshold: float = 1.0e100,
) -> np.ndarray:
    """
    Método de Euler Explícito (1ª ordem, condicionalmente estável):
        x_{k+1} = x_k + h * (A @ x_k)

    Retorna matriz X de dimensão (n_steps + 1, N). Caso ocorra explosão numérica
    por violação do limite de estabilidade (h > h_crit), interrompe o laço e
    preenche os passos subsequentes com NaN.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    x0_arr = np.asarray(x0, dtype=np.float64)
    n = x0_arr.shape[0]

    trajectory = np.zeros((n_steps + 1, n), dtype=np.float64)
    trajectory[0] = x0_arr.copy()

    for k in range(n_steps):
        next_state = trajectory[k] + h * (A_arr @ trajectory[k])
        trajectory[k + 1] = next_state
        if (not np.all(np.isfinite(next_state))) or (
            float(np.max(np.abs(next_state))) > overflow_threshold
        ):
            if k + 2 <= n_steps:
                trajectory[k + 2 :] = np.nan
            break

    return trajectory


def explicit_rk4(
    A: np.ndarray,
    x0: np.ndarray,
    h: float,
    n_steps: int,
    overflow_threshold: float = 1.0e100,
) -> np.ndarray:
    """
    Método de Runge-Kutta Clássico de 4ª Ordem — RK4 Explícito (4ª ordem, condicionalmente estável):
        k1 = A @ x_k
        k2 = A @ (x_k + (h/2) * k1)
        k3 = A @ (x_k + (h/2) * k2)
        k4 = A @ (x_k + h * k3)
        x_{k+1} = x_k + (h/6) * (k1 + 2*k2 + 2*k3 + k4)

    Retorna matriz X de dimensão (n_steps + 1, N).
    """
    A_arr = np.asarray(A, dtype=np.float64)
    x0_arr = np.asarray(x0, dtype=np.float64)
    n = x0_arr.shape[0]

    trajectory = np.zeros((n_steps + 1, n), dtype=np.float64)
    trajectory[0] = x0_arr.copy()
    half_h = 0.5 * h
    sixth_h = h / 6.0

    for k in range(n_steps):
        xk = trajectory[k]
        k1 = A_arr @ xk
        k2 = A_arr @ (xk + half_h * k1)
        k3 = A_arr @ (xk + half_h * k2)
        k4 = A_arr @ (xk + h * k3)
        next_state = xk + sixth_h * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        trajectory[k + 1] = next_state

        if (not np.all(np.isfinite(next_state))) or (
            float(np.max(np.abs(next_state))) > overflow_threshold
        ):
            if k + 2 <= n_steps:
                trajectory[k + 2 :] = np.nan
            break

    return trajectory


# =============================================================================
# 2. MÉTODOS IMPLÍCITOS (IMPLEMENTADOS À MÃO COM SOLVER LINEAR DE BIBLIOTECA)
# =============================================================================


def implicit_euler(
    A: np.ndarray,
    x0: np.ndarray,
    h: float,
    n_steps: int,
    use_lu_cache: bool = True,
) -> np.ndarray:
    """
    Método de Euler Implícito / Backward Euler (1ª ordem, A-estável e L-estável):
        (I - h * A) @ x_{k+1} = x_k

    Parâmetros:
    -----------
    use_lu_cache : bool (padrão = True)
        - True : Fatora M = I - h*A uma única vez antes do laço via scipy.linalg.lu_factor
                 (O(N^3)) e resolve apenas sistemas triangulares via lu_solve (O(K N^2)).
        - False: Resolve o sistema linear completo do zero a cada passo via np.linalg.solve
                 (O(K N^3)).
    """
    A_arr = np.asarray(A, dtype=np.float64)
    x0_arr = np.asarray(x0, dtype=np.float64)
    n = x0_arr.shape[0]

    trajectory = np.zeros((n_steps + 1, n), dtype=np.float64)
    trajectory[0] = x0_arr.copy()
    system_matrix = np.eye(n, dtype=np.float64) - h * A_arr

    if use_lu_cache:
        lu_decomp = lu_factor(system_matrix)
        for k in range(n_steps):
            trajectory[k + 1] = lu_solve(lu_decomp, trajectory[k])
    else:
        for k in range(n_steps):
            trajectory[k + 1] = np.linalg.solve(system_matrix, trajectory[k])

    return trajectory


def implicit_trapezoidal(
    A: np.ndarray,
    x0: np.ndarray,
    h: float,
    n_steps: int,
    use_lu_cache: bool = True,
) -> np.ndarray:
    """
    Regra do Trapézio Implícita / Método de Crank-Nicolson (2ª ordem, A-estável):
        (I - (h/2) * A) @ x_{k+1} = (I + (h/2) * A) @ x_k

    Parâmetros:
    -----------
    use_lu_cache : bool (padrão = True)
        - True : Pré-fatora M_lhs = I - (h/2)*A uma única vez via scipy.linalg.lu_factor.
        - False: Resolve M_lhs @ x_{k+1} = M_rhs @ x_k a cada passo via np.linalg.solve.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    x0_arr = np.asarray(x0, dtype=np.float64)
    n = x0_arr.shape[0]

    trajectory = np.zeros((n_steps + 1, n), dtype=np.float64)
    trajectory[0] = x0_arr.copy()
    identity = np.eye(n, dtype=np.float64)
    half_h_A = 0.5 * h * A_arr
    lhs_matrix = identity - half_h_A
    rhs_matrix = identity + half_h_A

    if use_lu_cache:
        lu_decomp = lu_factor(lhs_matrix)
        for k in range(n_steps):
            rhs_vec = rhs_matrix @ trajectory[k]
            trajectory[k + 1] = lu_solve(lu_decomp, rhs_vec)
    else:
        for k in range(n_steps):
            rhs_vec = rhs_matrix @ trajectory[k]
            trajectory[k + 1] = np.linalg.solve(lhs_matrix, rhs_vec)

    return trajectory


# =============================================================================
# 3. SOLUÇÃO ANALÍTICA EXATA VIA EXPONENCIAL DE MATRIZ (OBJETIVO D)
# =============================================================================


def exact_matrix_exponential(
    A: np.ndarray,
    x0: np.ndarray,
    t: float,
) -> np.ndarray:
    """
    Calcula a solução analítica de referência do PVI linear dx/dt = A x no instante t:
        x_exact(t) = expm(A * t) @ x0
    utilizando scipy.linalg.expm (escalonamento e quadratura com aproximação de Padé).
    """
    A_arr = np.asarray(A, dtype=np.float64)
    x0_arr = np.asarray(x0, dtype=np.float64)
    if t == 0.0:
        return x0_arr.copy()
    return expm(A_arr * float(t)) @ x0_arr


def exact_trajectory_grid(
    A: np.ndarray,
    x0: np.ndarray,
    t_grid: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """
    Avalia a solução analítica exata x_exact(t) = expm(A * t) @ x0 ao longo de um
    vetor de instantes de tempo t_grid.
    """
    t_arr = np.asarray(t_grid, dtype=np.float64)
    x0_arr = np.asarray(x0, dtype=np.float64)
    out = np.zeros((len(t_arr), len(x0_arr)), dtype=np.float64)
    for idx, t_val in enumerate(t_arr):
        out[idx] = exact_matrix_exponential(A, x0_arr, float(t_val))
    return out


# =============================================================================
# 4. VALIDAÇÃO DE CONVERGÊNCIA E ESTIMAÇÃO DE ORDEM EMPÍRICA EM N = 20
# =============================================================================


def estimate_convergence_order(
    step_sizes: Sequence[float] | np.ndarray,
    errors: Sequence[float] | np.ndarray,
    roundoff_floor: float = 5.0e-15,
) -> Dict[str, Any]:
    """
    Estima a ordem empírica de convergência p_emp via regressão linear de mínimos
    quadrados em escala log-log:
        log10(E(h)) = p_emp * log10(h) + c
    excluindo pontos onde o erro já atingiu o piso de arredondamento IEEE 754 float64.
    """
    h_arr = np.asarray(step_sizes, dtype=np.float64)
    e_arr = np.asarray(errors, dtype=np.float64)
    mask = np.isfinite(e_arr) & (e_arr > roundoff_floor)
    if int(np.sum(mask)) < 2:
        mask = np.isfinite(e_arr) & (e_arr > 0.0)

    log_h = np.log10(h_arr[mask])
    log_e = np.log10(e_arr[mask])
    slope, intercept = np.polyfit(log_h, log_e, 1)

    pred = slope * log_h + intercept
    ss_res = float(np.sum((log_e - pred) ** 2))
    ss_tot = float(np.sum((log_e - np.mean(log_e)) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0

    return {
        "p_emp": float(slope),
        "intercept_log10": float(intercept),
        "r_squared": float(r_squared),
        "n_points_used": int(np.sum(mask)),
        "mask_used": mask.tolist(),
    }


def run_convergence_validation(
    A: np.ndarray,
    x0: np.ndarray,
    t_final: float = 0.01,
    step_sizes: Optional[Sequence[float]] = None,
    roundoff_floor: float = 5.0e-15,
) -> Dict[str, Any]:
    """
    Executa o estudo sistemático de convergência no subsistema N = 20 até o horizonte
    transiente T = t_final (padrão: T = 0.01 s = 10 ms), comparando os 4 integradores
    contra a solução analítica exata x_exact(T) = expm(A * T) @ x0.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    x0_arr = np.asarray(x0, dtype=np.float64)
    h_list = (
        [float(h) for h in step_sizes]
        if step_sizes is not None
        else [float(h) for h in DEFAULT_VALIDATION_STEP_SIZES]
    )

    x_exact = exact_matrix_exponential(A_arr, x0_arr, t_final)
    norm_exact_inf = float(np.linalg.norm(x_exact, ord=np.inf))
    norm_exact_2 = float(np.linalg.norm(x_exact, ord=2))

    # Limites críticos de estabilidade espectral para referência
    eigs = np.linalg.eigvals(A_arr)
    re_vals = np.real(eigs)
    mod_vals = np.abs(eigs)
    h_crit_ee = float(np.min(-2.0 * re_vals / (mod_vals ** 2)))

    method_keys = [
        "explicit_euler",
        "implicit_euler",
        "implicit_trapezoidal",
        "explicit_rk4",
    ]
    theoretical_orders = {
        "explicit_euler": 1,
        "implicit_euler": 1,
        "implicit_trapezoidal": 2,
        "explicit_rk4": 4,
    }
    method_labels_pt = {
        "explicit_euler": "Euler Explícito",
        "implicit_euler": "Euler Implícito",
        "implicit_trapezoidal": "Trapézio Implícito (Crank-Nicolson)",
        "explicit_rk4": "Runge-Kutta 4ª Ordem (RK4)",
    }

    errors_inf: Dict[str, List[float]] = {k: [] for k in method_keys}
    errors_2: Dict[str, List[float]] = {k: [] for k in method_keys}
    errors_rel_inf: Dict[str, List[float]] = {k: [] for k in method_keys}
    errors_rel_2: Dict[str, List[float]] = {k: [] for k in method_keys}
    lu_vs_solve_diffs: Dict[str, List[float]] = {
        "implicit_euler": [],
        "implicit_trapezoidal": [],
    }
    n_steps_list: List[int] = []
    per_step_records: List[Dict[str, Any]] = []

    for h in h_list:
        n_steps = int(round(t_final / h))
        h_eff = t_final / float(n_steps)
        n_steps_list.append(n_steps)

        traj_ee = explicit_euler(A_arr, x0_arr, h_eff, n_steps)
        traj_ie_lu = implicit_euler(A_arr, x0_arr, h_eff, n_steps, use_lu_cache=True)
        traj_ie_sv = implicit_euler(A_arr, x0_arr, h_eff, n_steps, use_lu_cache=False)
        traj_cn_lu = implicit_trapezoidal(
            A_arr, x0_arr, h_eff, n_steps, use_lu_cache=True
        )
        traj_cn_sv = implicit_trapezoidal(
            A_arr, x0_arr, h_eff, n_steps, use_lu_cache=False
        )
        traj_rk4 = explicit_rk4(A_arr, x0_arr, h_eff, n_steps)

        finals = {
            "explicit_euler": traj_ee[-1],
            "implicit_euler": traj_ie_lu[-1],
            "implicit_trapezoidal": traj_cn_lu[-1],
            "explicit_rk4": traj_rk4[-1],
        }

        diff_ie = float(np.max(np.abs(traj_ie_lu[-1] - traj_ie_sv[-1])))
        diff_cn = float(np.max(np.abs(traj_cn_lu[-1] - traj_cn_sv[-1])))
        lu_vs_solve_diffs["implicit_euler"].append(diff_ie)
        lu_vs_solve_diffs["implicit_trapezoidal"].append(diff_cn)

        record: Dict[str, Any] = {
            "h_s": h_eff,
            "h_ms": h_eff * 1000.0,
            "n_steps": n_steps,
            "diff_ie_lu_vs_solve": diff_ie,
            "diff_cn_lu_vs_solve": diff_cn,
        }

        for mkey, x_num in finals.items():
            diff_vec = x_num - x_exact
            e_inf = float(np.linalg.norm(diff_vec, ord=np.inf))
            e_2 = float(np.linalg.norm(diff_vec, ord=2))
            e_rel_inf = e_inf / norm_exact_inf
            e_rel_2 = e_2 / norm_exact_2

            errors_inf[mkey].append(e_inf)
            errors_2[mkey].append(e_2)
            errors_rel_inf[mkey].append(e_rel_inf)
            errors_rel_2[mkey].append(e_rel_2)

            record[f"{mkey}_err_inf"] = e_inf
            record[f"{mkey}_err_2"] = e_2
            record[f"{mkey}_err_rel_inf"] = e_rel_inf
            record[f"{mkey}_err_rel_2"] = e_rel_2

        per_step_records.append(record)

    convergence_fits_inf: Dict[str, Dict[str, Any]] = {}
    convergence_fits_rel_2: Dict[str, Dict[str, Any]] = {}
    for mkey in method_keys:
        convergence_fits_inf[mkey] = estimate_convergence_order(
            h_list, errors_inf[mkey], roundoff_floor=roundoff_floor
        )
        convergence_fits_rel_2[mkey] = estimate_convergence_order(
            h_list, errors_rel_2[mkey], roundoff_floor=roundoff_floor
        )

    return {
        "N": int(A_arr.shape[0]),
        "t_final_s": float(t_final),
        "t_final_ms": float(t_final * 1000.0),
        "h_crit_euler_s": h_crit_ee,
        "h_crit_euler_ms": h_crit_ee * 1000.0,
        "step_sizes_s": h_list,
        "step_sizes_ms": [h * 1000.0 for h in h_list],
        "n_steps_list": n_steps_list,
        "x_exact_final": x_exact,
        "norm_exact_inf": norm_exact_inf,
        "norm_exact_2": norm_exact_2,
        "method_keys": method_keys,
        "theoretical_orders": theoretical_orders,
        "method_labels_pt": method_labels_pt,
        "errors_inf": errors_inf,
        "errors_2": errors_2,
        "errors_rel_inf": errors_rel_inf,
        "errors_rel_2": errors_rel_2,
        "lu_vs_solve_diffs": lu_vs_solve_diffs,
        "convergence_fits_inf": convergence_fits_inf,
        "convergence_fits_rel_2": convergence_fits_rel_2,
        "records": per_step_records,
        "roundoff_floor": roundoff_floor,
    }


def export_convergence_tables(
    conv_data: Dict[str, Any],
    csv_path: str | Path = "results/tables/tab3_analytical_validation.csv",
    tex_path: str | Path = "results/tables/tab3_analytical_validation.tex",
) -> Tuple[Path, Path]:
    """
    Exporta a Tabela 3 de validação analítica e ordem de convergência em N = 20
    nos formatos CSV e LaTeX.
    """
    out_csv = Path(csv_path)
    out_tex = Path(tex_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_tex.parent.mkdir(parents=True, exist_ok=True)

    records = conv_data["records"]
    fits_inf = conv_data["convergence_fits_inf"]
    fits_rel2 = conv_data["convergence_fits_rel_2"]

    fieldnames = [
        "h_s",
        "h_ms",
        "n_steps",
        "explicit_euler_err_inf",
        "explicit_euler_err_rel_2",
        "implicit_euler_err_inf",
        "implicit_euler_err_rel_2",
        "implicit_trapezoidal_err_inf",
        "implicit_trapezoidal_err_rel_2",
        "explicit_rk4_err_inf",
        "explicit_rk4_err_rel_2",
        "diff_ie_lu_vs_solve",
        "diff_cn_lu_vs_solve",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec[k] for k in fieldnames})

    def _fmt_sci_tex(val: float) -> str:
        if val == 0.0:
            return "$0$"
        exp = int(np.floor(np.log10(abs(val))))
        mant = val / (10.0 ** exp)
        mant_str = f"{mant:.2f}".replace(".", ",")
        return f"${mant_str} \\times 10^{{{exp}}}$"

    tex_lines = [
        "% Tabela gerada automaticamente por scripts/validate_integrators.py",
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Validação analítica no subsistema reduzido ($N = 20$, $T = 10\\,\\text{ms}$, $\\epsilon = 1{,}0\\,\\text{s}^{-1}$): erro absoluto máximo $E_\\infty(h) = \\|\\mathbf{x}_K - e^{AT}\\mathbf{x}_0\\|_\\infty$, erro relativo Euclidiano $E_{\\text{rel},2}(h)$ e ordem empírica de convergência $p_{\\text{emp}}$ obtida via regressão linear log-log.}",
        "\\label{tab:validacao_analitica_N20}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.8pt}",
        "\\begin{tabular}{@{}ccccccccc@{}}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{\\textbf{Par de 1ª Ordem ($\\mathcal{O}(h^1)$)}} & \\multicolumn{2}{c}{\\textbf{Par de Ordem Superior ($\\mathcal{O}(h^2)$ vs. $\\mathcal{O}(h^4)$)}} & \\multicolumn{3}{c}{\\textbf{Erro Relativo $E_{\\text{rel},2}(h)$}} \\\\",
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(l){7-9}",
        "\\textbf{Passo $h$ (s)} & \\textbf{Passos $K$} & \\textbf{Euler Expl. ($E_\\infty$)} & \\textbf{Euler Impl. ($E_\\infty$)} & \\textbf{Trapézio / CN ($E_\\infty$)} & \\textbf{RK4 Expl. ($E_\\infty$)} & \\textbf{Euler Expl.} & \\textbf{Trapézio / CN} & \\textbf{RK4 Expl.} \\\\",
        "\\midrule",
    ]

    for rec in records:
        h_str = _fmt_sci_tex(rec["h_s"])
        k_str = f"{rec['n_steps']}"
        ee_inf = _fmt_sci_tex(rec["explicit_euler_err_inf"])
        ie_inf = _fmt_sci_tex(rec["implicit_euler_err_inf"])
        cn_inf = _fmt_sci_tex(rec["implicit_trapezoidal_err_inf"])
        rk4_inf = _fmt_sci_tex(rec["explicit_rk4_err_inf"])
        ee_rel2 = _fmt_sci_tex(rec["explicit_euler_err_rel_2"])
        cn_rel2 = _fmt_sci_tex(rec["implicit_trapezoidal_err_rel_2"])
        rk4_rel2 = _fmt_sci_tex(rec["explicit_rk4_err_rel_2"])
        tex_lines.append(
            f"{h_str} & {k_str} & {ee_inf} & {ie_inf} & {cn_inf} & {rk4_inf} & "
            f"{ee_rel2} & {cn_rel2} & {rk4_rel2} \\\\"
        )

    p_ee = f"{fits_inf['explicit_euler']['p_emp']:.2f}".replace(".", ",")
    p_ie = f"{fits_inf['implicit_euler']['p_emp']:.2f}".replace(".", ",")
    p_cn = f"{fits_inf['implicit_trapezoidal']['p_emp']:.2f}".replace(".", ",")
    p_rk4 = f"{fits_inf['explicit_rk4']['p_emp']:.2f}".replace(".", ",")

    p_ee_r2 = f"{fits_rel2['explicit_euler']['p_emp']:.2f}".replace(".", ",")
    p_cn_r2 = f"{fits_rel2['implicit_trapezoidal']['p_emp']:.2f}".replace(".", ",")
    p_rk4_r2 = f"{fits_rel2['explicit_rk4']['p_emp']:.2f}".replace(".", ",")

    tex_lines.extend(
        [
            "\\midrule",
            f"\\textbf{{Ordem teórica $p_{{\\text{{teo}}}}$}} & --- & $1{{,}}00$ & $1{{,}}00$ & $2{{,}}00$ & $4{{,}}00$ & $1{{,}}00$ & $2{{,}}00$ & $4{{,}}00$ \\\\",
            f"\\textbf{{Ordem empírica $p_{{\\text{{emp}}}}$}} & --- & $\\mathbf{{{p_ee}}}$ & $\\mathbf{{{p_ie}}}$ & $\\mathbf{{{p_cn}}}$ & $\\mathbf{{{p_rk4}}}^*$ & $\\mathbf{{{p_ee_r2}}}$ & $\\mathbf{{{p_cn_r2}}}$ & $\\mathbf{{{p_rk4_r2}}}^*$ \\\\",
            "\\bottomrule",
            "\\multicolumn{9}{@{}l}{\\scriptsize $^*$Regressão log-log do RK4 calculada para $E_\\infty(h) > 5 \\times 10^{-15}$ (antes do patamar de precisão de máquina IEEE 754 \\texttt{float64}).}\\\\",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    out_tex.write_text("\n".join(tex_lines), encoding="utf-8")

    return out_csv, out_tex


# =============================================================================
# 5. VISUALIZAÇÃO DE ALTA RESOLUÇÃO (FIGURA 3 — 300 DPI)
# =============================================================================


def plot_analytical_validation(
    conv_data: Dict[str, Any],
    A: np.ndarray,
    x0: np.ndarray,
    neurons: Optional[List[Dict[str, Any]]] = None,
    save_paths: Optional[Sequence[str | Path] | str | Path] = None,
    show: bool = False,
) -> List[Path]:
    """
    Gera a Figura 3 (300 DPI, qualidade de publicação em português):
      - Painel (a): Trajetórias temporais x_i(t) em N = 20 (t in [0, 10] ms) comparando
                    a solução analítica exata x_exact(t) = expm(A*t) @ x0 (curvas contínuas)
                    com os pontos discretos dos 4 métodos numéricos (h = 0,25 ms) para
                    o mega-hub rápido LPsP (índice 0, d_in = 1321) e neurônios Delta7
                    mais lentos (índice 19, d_in = 328; e índice 17, d_in = 258), incluindo
                    inset de zoom no transiente rápido inicial (0 a 2,0 ms).
      - Painel (b): Gráfico Log-Log do erro absoluto máximo E_inf(h) vs. passo h (s),
                    verificando as ordens assintóticas p = 1 (Euler Explícito e Implícito),
                    p = 2 (Trapézio Implícito / Crank-Nicolson) e p = 4 (RK4 Explícito)
                    até o piso de precisão de máquina IEEE 754 float64 (~10^-15).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if save_paths is None:
        target_paths: List[Path] = [
            Path("results/figures/fig3_analytical_validation_N20.png"),
            Path("report/fig3_analytical_validation_N20.png"),
        ]
    elif isinstance(save_paths, (str, Path)):
        target_paths = [Path(save_paths)]
    else:
        target_paths = [Path(p) for p in save_paths]

    A_arr = np.asarray(A, dtype=np.float64)
    x0_arr = np.asarray(x0, dtype=np.float64)
    t_final = float(conv_data["t_final_s"])

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.2,
            "axes.labelsize": 10.3,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 6.4), gridspec_kw={"width_ratios": [1.08, 1.12]}
    )
    fig.subplots_adjust(wspace=0.25, top=0.81, bottom=0.13, left=0.06, right=0.97)

    # =========================================================================
    # Painel (a): Trajetórias Temporais x_i(t) — Exata (expm) vs. 4 Integradores
    # =========================================================================
    t_fine = np.linspace(0.0, t_final, 401)
    x_exact_fine = exact_trajectory_grid(A_arr, x0_arr, t_fine)
    t_fine_ms = t_fine * 1000.0

    h_demo = 2.5e-4  # 0,25 ms (40 passos em 10 ms)
    n_steps_demo = int(round(t_final / h_demo))
    t_demo_ms = np.linspace(0.0, t_final * 1000.0, n_steps_demo + 1)

    traj_ee = explicit_euler(A_arr, x0_arr, h_demo, n_steps_demo)
    traj_ie = implicit_euler(A_arr, x0_arr, h_demo, n_steps_demo, use_lu_cache=True)
    traj_cn = implicit_trapezoidal(A_arr, x0_arr, h_demo, n_steps_demo, use_lu_cache=True)
    traj_rk4 = explicit_rk4(A_arr, x0_arr, h_demo, n_steps_demo)

    # Neurônios representativos:
    # idx 0 : Mega-hub rápido LPsP(PB13)_L (d_in = 1321 em N=20, tau_min = 0,75 ms)
    # idx 19: Neurônio lento Delta7(PB15)_L1L9R8_R (d_in = 328 em N=20)
    # idx 17: Neurônio lento Delta7(PB15)_L2R7_R (d_in = 258 em N=20, maior excursão ascendente)
    neuron_specs = [
        {
            "idx": 0,
            "color": "#d62728",
            "label": "Mega-hub rápido LPsP (índice 0, $d_{\\mathrm{in}}=1321$)",
        },
        {
            "idx": 19,
            "color": "#1f77b4",
            "label": "Neurônio $\\Delta 7$ lento (índice 19, $d_{\\mathrm{in}}=328$)",
        },
        {
            "idx": 17,
            "color": "#2ca02c",
            "label": "Neurônio $\\Delta 7$ periférico (índice 17, $d_{\\mathrm{in}}=258$)",
        },
    ]

    # Subamostragem de marcadores para leitura limpa ao longo de [0, 10] ms
    idx_ee = np.arange(0, n_steps_demo + 1, 2)
    idx_ie = np.arange(1, n_steps_demo + 1, 2)
    idx_cn = np.arange(0, n_steps_demo + 1, 3)
    idx_rk4 = np.arange(0, n_steps_demo + 1, 4)

    for spec in neuron_specs:
        n_idx = spec["idx"]
        col = spec["color"]
        ax1.plot(
            t_fine_ms,
            x_exact_fine[:, n_idx],
            color=col,
            linestyle="-",
            linewidth=2.2,
            label=spec["label"],
            zorder=3,
        )
        ax1.scatter(
            t_demo_ms[idx_ee],
            traj_ee[idx_ee, n_idx],
            marker="o",
            s=26,
            facecolor="none",
            edgecolor=col,
            linewidth=1.15,
            zorder=5,
        )
        ax1.scatter(
            t_demo_ms[idx_ie],
            traj_ie[idx_ie, n_idx],
            marker="s",
            s=24,
            facecolor="none",
            edgecolor=col,
            linewidth=1.1,
            zorder=5,
        )
        ax1.scatter(
            t_demo_ms[idx_cn],
            traj_cn[idx_cn, n_idx],
            marker="^",
            s=28,
            facecolor=col,
            edgecolor="white",
            linewidth=0.45,
            alpha=0.88,
            zorder=6,
        )
        ax1.scatter(
            t_demo_ms[idx_rk4],
            traj_rk4[idx_rk4, n_idx],
            marker="x",
            s=32,
            color="#111111",
            linewidth=1.1,
            zorder=7,
        )

    # Linha assintótica do modo lento de consenso
    consensus_val = float(np.mean(x_exact_fine[-1, :]))
    ax1.axhline(
        consensus_val,
        color="#666666",
        linestyle=":",
        linewidth=1.1,
        alpha=0.85,
        zorder=2,
    )
    ax1.annotate(
        "Modo lento de consenso\n($\\lambda_{20} = -1,0\\,\\mathrm{s}^{-1}$)",
        xy=(4.6, consensus_val),
        xytext=(2.35, 0.168),
        fontsize=7.6,
        color="#444444",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f7f7f7", edgecolor="#bbbbbb", alpha=0.94),
        zorder=8,
    )

    ax1.annotate(
        "Decaimento rápido do Hub LPsP\n"
        "$\\tau_{\\min} = 0,75\\,\\mathrm{ms}$ ($|\\mathrm{Re}(\\lambda_1)| = 1335,8\\,\\mathrm{s}^{-1}$)",
        xy=(0.65, float(exact_matrix_exponential(A_arr, x0_arr, 0.00065)[0])),
        xytext=(0.75, 0.305),
        fontsize=7.6,
        fontweight="bold",
        color="#7f0000",
        arrowprops=dict(arrowstyle="->", color="#7f0000", lw=1.15),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#fff5f0", edgecolor="#d62728", alpha=0.94),
        zorder=8,
    )

    ax1.set_xlim(-0.25, 10.35)
    ax1.set_ylim(0.005, 0.368)
    ax1.set_title(
        "(a) Trajetórias $x_i(t)$ em $N = 20$: Exata ($e^{At}\\mathbf{x}_0$) vs. Métodos ($h = 0,25\\,\\mathrm{ms}$)",
        fontweight="bold",
        pad=14,
    )
    ax1.set_xlabel("Tempo $t$ [$\\mathrm{ms}$]")
    ax1.set_ylabel("Atividade neural normalizada $x_i(t)$")
    ax1.grid(True, linestyle=":", alpha=0.45)

    # Legenda combinada (curvas de neurônios + símbolos dos 4 métodos) posicionada no canto inferior direito livre
    method_handles = [
        Line2D([0], [0], color="#444444", lw=2.2, label="Exata: $\\mathbf{x}(t) = e^{At}\\mathbf{x}_0$ (Padé)"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=5.3, markerfacecolor="none", markeredgecolor="#333333", label="Euler Explícito ($h=0,25\\,\\mathrm{ms}$)"),
        Line2D([0], [0], marker="s", linestyle="None", markersize=5.1, markerfacecolor="none", markeredgecolor="#333333", label="Euler Implícito (LU)"),
        Line2D([0], [0], marker="^", linestyle="None", markersize=5.6, markerfacecolor="#333333", markeredgecolor="white", label="Trapézio / Crank-Nicolson"),
        Line2D([0], [0], marker="x", linestyle="None", markersize=5.8, color="#111111", label="RK4 Explícito"),
    ]
    neuron_handles = [
        Line2D([0], [0], color=s["color"], lw=2.2, label=s["label"])
        for s in neuron_specs
    ]
    ax1.legend(
        handles=neuron_handles + method_handles,
        loc="lower right",
        fontsize=6.85,
        framealpha=0.95,
        ncol=1,
        borderpad=0.32,
        handletextpad=0.38,
        labelspacing=0.30,
    )

    # Inset no Painel (a): Posicionado no quadrante superior direito livre (y > 0,23, t in [5, 10] ms)
    ax1_inset = ax1.inset_axes([0.56, 0.64, 0.40, 0.30])
    ax1_inset.set_zorder(10)
    h_zoom = 5.0e-4  # 0,50 ms para destacar a diferença de truncamento de 1ª ordem
    n_zoom = 3       # até 1,5 ms
    t_zoom_ms = np.linspace(0.0, n_zoom * h_zoom * 1000.0, n_zoom + 1)
    t_zoom_fine = np.linspace(0.0, n_zoom * h_zoom, 100)
    x_zoom_exact = exact_trajectory_grid(A_arr, x0_arr, t_zoom_fine)[:, 0]

    z_ee = explicit_euler(A_arr, x0_arr, h_zoom, n_zoom)[:, 0]
    z_ie = implicit_euler(A_arr, x0_arr, h_zoom, n_zoom)[:, 0]
    z_cn = implicit_trapezoidal(A_arr, x0_arr, h_zoom, n_zoom)[:, 0]
    z_rk4 = explicit_rk4(A_arr, x0_arr, h_zoom, n_zoom)[:, 0]

    ax1_inset.plot(t_zoom_fine * 1000.0, x_zoom_exact, color="#111111", lw=1.7, label="Exata")
    ax1_inset.plot(t_zoom_ms, z_ee, "--o", color="#d62728", markersize=3.8, lw=1.0, label="Euler Expl.")
    ax1_inset.plot(t_zoom_ms, z_ie, "--s", color="#1f77b4", markersize=3.6, lw=1.0, label="Euler Impl.")
    ax1_inset.plot(t_zoom_ms, z_cn, ":^", color="#ff7f0e", markersize=3.8, lw=1.0, label="Trapézio")
    ax1_inset.plot(t_zoom_ms, z_rk4, "x", color="#2ca02c", markersize=4.5, mew=1.2, label="RK4")
    ax1_inset.set_xlim(-0.06, 1.56)
    ax1_inset.set_ylim(0.203, 0.276)
    ax1_inset.set_title("Zoom Hub LPsP ($h = 0,50\\,\\mathrm{ms}$)", fontsize=6.7, fontweight="bold", pad=2.5)
    ax1_inset.set_xlabel("$t$ [$\\mathrm{ms}$]", fontsize=6.1, labelpad=1)
    ax1_inset.set_ylabel("$x_0(t)$", fontsize=6.1, labelpad=1)
    ax1_inset.tick_params(labelsize=5.8)
    ax1_inset.grid(True, linestyle=":", alpha=0.45)
    ax1_inset.text(
        0.36,
        0.247,
        "EE subestima / EI superestima\n(simetria $\\pm \\frac{1}{2}h^2 A^2\\mathbf{x}$)",
        fontsize=5.5,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#fffef0", edgecolor="#cccccc", alpha=0.94),
    )

    # =========================================================================
    # Painel (b): Gráfico Log-Log de Convergência E_inf(h) vs. Passo h
    # =========================================================================
    h_arr = np.asarray(conv_data["step_sizes_s"], dtype=np.float64)
    errs_inf = conv_data["errors_inf"]
    fits_inf = conv_data["convergence_fits_inf"]

    p_ee = fits_inf["explicit_euler"]["p_emp"]
    p_ie = fits_inf["implicit_euler"]["p_emp"]
    p_cn = fits_inf["implicit_trapezoidal"]["p_emp"]
    p_rk4 = fits_inf["explicit_rk4"]["p_emp"]

    # Guias teóricas de inclinação O(h^1), O(h^2) e O(h^4)
    h_guide = np.geomspace(h_arr.min(), h_arr.max(), 100)
    c1_ref = errs_inf["explicit_euler"][0] * 1.60 / (h_arr[0] ** 1)
    c2_ref = errs_inf["implicit_trapezoidal"][0] * 1.70 / (h_arr[0] ** 2)
    c4_ref = errs_inf["explicit_rk4"][0] * 2.05 / (h_arr[0] ** 4)

    ax2.plot(
        h_guide,
        c1_ref * (h_guide ** 1),
        linestyle="--",
        color="#888888",
        linewidth=1.0,
        alpha=0.75,
        label="Referência teórica $\\mathcal{O}(h^1),\\, \\mathcal{O}(h^2),\\, \\mathcal{O}(h^4)$",
        zorder=1,
    )
    ax2.plot(
        h_guide,
        c2_ref * (h_guide ** 2),
        linestyle="--",
        color="#888888",
        linewidth=1.0,
        alpha=0.75,
        zorder=1,
    )
    ax2.plot(
        h_guide,
        np.maximum(c4_ref * (h_guide ** 4), 1.0e-16),
        linestyle="--",
        color="#888888",
        linewidth=1.0,
        alpha=0.75,
        zorder=1,
    )

    # Curvas de erro dos 4 integradores
    ax2.plot(
        h_arr,
        errs_inf["explicit_euler"],
        "-o",
        color="#d62728",
        linewidth=2.0,
        markersize=6.3,
        markerfacecolor="#d62728",
        markeredgecolor="white",
        markeredgewidth=0.6,
        label=f"Euler Explícito ($p_{{\\mathrm{{emp}}}} = {p_ee:.2f}$, $p_{{\\mathrm{{teo}}}} = 1$)".replace(".", ","),
        zorder=5,
    )
    ax2.plot(
        h_arr,
        errs_inf["implicit_euler"],
        "--s",
        color="#1f77b4",
        linewidth=1.9,
        markersize=6.0,
        markerfacecolor="none",
        markeredgecolor="#1f77b4",
        markeredgewidth=1.4,
        label=f"Euler Implícito ($p_{{\\mathrm{{emp}}}} = {p_ie:.2f}$, $p_{{\\mathrm{{teo}}}} = 1$)".replace(".", ","),
        zorder=6,
    )
    ax2.plot(
        h_arr,
        errs_inf["implicit_trapezoidal"],
        "-^",
        color="#ff7f0e",
        linewidth=2.1,
        markersize=6.6,
        markerfacecolor="#ff7f0e",
        markeredgecolor="white",
        markeredgewidth=0.5,
        label=f"Trapézio Implícito / CN ($p_{{\\mathrm{{emp}}}} = {p_cn:.2f}$, $p_{{\\mathrm{{teo}}}} = 2$)".replace(".", ","),
        zorder=5,
    )
    ax2.plot(
        h_arr,
        errs_inf["explicit_rk4"],
        "-D",
        color="#2ca02c",
        linewidth=2.1,
        markersize=6.0,
        markerfacecolor="#2ca02c",
        markeredgecolor="white",
        markeredgewidth=0.5,
        label=f"RK4 Explícito ($p_{{\\mathrm{{emp}}}} = {p_rk4:.2f}$, $p_{{\\mathrm{{teo}}}} = 4$)".replace(".", ","),
        zorder=5,
    )

    # Linha horizontal do piso de arredondamento IEEE 754 float64
    mach_floor = 1.0e-15
    ax2.axhline(
        mach_floor,
        color="#444444",
        linestyle=":",
        linewidth=1.2,
        alpha=0.85,
        zorder=2,
    )
    ax2.fill_between(
        [1.0e-6, 3.0e-3],
        5.0e-18,
        2.8e-15,
        color="#eeeeee",
        alpha=0.55,
        zorder=0,
    )
    ax2.text(
        1.15e-3,
        1.35e-15,
        "Piso IEEE 754 float64 ($\\sim 10^{-15}$)",
        fontsize=7.5,
        color="#333333",
        fontweight="bold",
        ha="right",
    )

    # Linha vertical do passo crítico de estabilidade do Euler Explícito em N=20
    h_crit_ee = float(conv_data["h_crit_euler_s"])
    ax2.axvline(
        h_crit_ee,
        color="#b30000",
        linestyle="-.",
        linewidth=1.35,
        alpha=0.85,
        zorder=3,
    )
    ax2.text(
        h_crit_ee * 0.88,
        2.5e-11,
        f"$h_{{\\mathrm{{crit, EE}}}} = {h_crit_ee*1000.0:.3f}\\,\\mathrm{{ms}}$\n(limite explícito $N=20$)".replace(".", ","),
        rotation=90,
        va="bottom",
        ha="right",
        fontsize=7.6,
        fontweight="bold",
        color="#990000",
    )

    # Rótulos das inclinações teóricas posicionados acima das respectivas retas
    ax2.text(
        2.2e-4,
        3.5e-3,
        "Inclinação $p = 1$ ($\\mathcal{O}(h^1)$)",
        fontsize=7.6,
        fontweight="bold",
        color="#7f2704",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88),
    )
    ax2.text(
        1.05e-4,
        3.4e-5,
        "Inclinação $p = 2$ ($\\mathcal{O}(h^2)$)",
        fontsize=7.6,
        fontweight="bold",
        color="#a63603",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88),
    )
    ax2.text(
        5.6e-5,
        3.5e-9,
        "Inclinação $p = 4$ ($\\mathcal{O}(h^4)$)",
        fontsize=7.6,
        fontweight="bold",
        color="#005a32",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88),
    )

    # Anotação do patamar de precisão de máquina no RK4 (posicionada no vão livre à esquerda)
    ax2.annotate(
        "Patamar de precisão de máquina\n"
        f"RK4 atinge $E_\\infty = {errs_inf['explicit_rk4'][-1]:.2e}$\n"
        f"em $h = {h_arr[-1]*1000.0:.4f}\\,\\mathrm{{ms}}$ ($K = {conv_data['n_steps_list'][-1]}$)".replace(".", ","),
        xy=(h_arr[-1], errs_inf["explicit_rk4"][-1]),
        xytext=(2.1e-6, 2.2e-12),
        fontsize=7.3,
        color="#00441b",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#00441b", lw=1.15),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f7fcf5", edgecolor="#2ca02c", alpha=0.94),
        zorder=8,
    )

    # Caixa de síntese da equivalência LU vs solve e simetria de 1ª ordem (no quadrante inferior direito livre)
    max_lu_diff = max(
        max(conv_data["lu_vs_solve_diffs"]["implicit_euler"]),
        max(conv_data["lu_vs_solve_diffs"]["implicit_trapezoidal"]),
    )
    ax2.text(
        0.38,
        0.13,
        "Validação dos Solvers Implícitos:\n"
        f"• $|\\mathbf{{x}}_K^{{\\mathrm{{(LU)}}}} - \\mathbf{{x}}_K^{{\\mathrm{{(solve)}}}}|_\\infty = {max_lu_diff:.1e}$\n"
        "• Euler Expl. e Impl. têm mesma magnitude\n"
        "  ($|E_{\\mathrm{EE}}| \\approx |E_{\\mathrm{EI}}|$), e sua média (Trapézio)\n"
        "  cancela o termo $\\mathcal{O}(h^1) \\Rightarrow \\mathcal{O}(h^2)$",
        transform=ax2.transAxes,
        fontsize=7.2,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#fff7bc", edgecolor="#d95f0e", alpha=0.94),
        zorder=8,
    )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1.6e-6, 2.4e-3)
    ax2.set_ylim(8.0e-17, 3.5e-1)
    ax2.set_title(
        "(b) Convergência Log-Log: Erro Global $E_\\infty(h) = \\|\\mathbf{x}_K - e^{AT}\\mathbf{x}_0\\|_\\infty$",
        fontweight="bold",
        pad=14,
    )
    ax2.set_xlabel("Passo de integração $h$ [$\\mathrm{s}$] (escala log)")
    ax2.set_ylabel("Erro absoluto máximo $E_\\infty(h)$ em $T = 10\\,\\mathrm{ms}$ (escala log)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.2, framealpha=0.95, borderpad=0.32, labelspacing=0.3)

    fig.suptitle(
        "Validação Analítica dos Integradores contra Exponencial de Matriz — Subsistema da Drosophila (PB, N = 20)",
        fontsize=12.3,
        fontweight="bold",
        y=0.96,
    )

    saved_paths: List[Path] = []
    for out_file in target_paths:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=300)
        saved_paths.append(out_file)

    if show:
        plt.show()
    plt.close(fig)
    return saved_paths
