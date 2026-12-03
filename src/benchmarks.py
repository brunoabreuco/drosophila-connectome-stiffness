"""
Módulo de análise de estabilidade absoluta, explosão numérica e benchmark de custo
computacional vs. precisão na sub-rede principal N = 120 da Drosophila melanogaster
(Protocerebral Bridge — PB, Objetivo c).

Compara os dois pares de métodos implementados à mão:
  - 1ª Ordem : Euler Explícito vs. Euler Implícito (A-estável e L-estável)
  - Ordem Sup.: RK4 Explícito (4ª ordem) vs. Trapézio Implícito / Crank-Nicolson (2ª ordem, A-estável)
e quantifica o ganho de complexidade assintótica da pré-fatoração LU (O(N^3 + K N^2))
frente à resolução de sistemas lineares a cada passo (O(K N^3)).

Projeto Final de Cálculo Numérico — ICT / UNIFESP.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.integrators import (
    exact_matrix_exponential,
    exact_trajectory_grid,
    explicit_euler,
    explicit_rk4,
    implicit_euler,
    implicit_trapezoidal,
)
from src.spectral import compute_rk4_stability_limit_for_eigenvalue


DEFAULT_STABILITY_STEP_SIZES: Tuple[float, ...] = (
    4.0e-4,  # 0,40 ms: Subcrítico (todos os 4 métodos estáveis)
    6.0e-4,  # 0,60 ms: Intermediário (Euler Explícito explode; RK4, EI e CN estáveis)
    1.0e-3,  # 1,00 ms: Supercrítico (Euler Explícito e RK4 explodem; EI e CN estáveis)
    5.0e-3,  # 5,00 ms: Passo rígido largo (~9,3x h_crit_EE; contraste L-estável vs A-estável)
)

DEFAULT_BENCHMARK_STEP_SIZES: Tuple[float, ...] = (
    2.5e-4,  # 0,25 ms (K = 4000 em T = 1,0 s)
    5.0e-4,  # 0,50 ms (K = 2000 em T = 1,0 s)
    6.0e-4,  # 0,60 ms (K = 1667 em T = 1,0 s — acima de h_crit_EE, abaixo de h_crit_RK4)
    1.0e-3,  # 1,00 ms (K = 1000 em T = 1,0 s — acima de h_crit_RK4)
    2.5e-3,  # 2,50 ms (K =  400 em T = 1,0 s)
    5.0e-3,  # 5,00 ms (K =  200 em T = 1,0 s)
    1.0e-2,  # 10,00 ms (K = 100 em T = 1,0 s)
)


# =============================================================================
# 1. FUNÇÕES DE ESTABILIDADE ABSOLUTA R(z) DOS 4 INTEGRADORES
# =============================================================================


def amplification_factor_explicit_euler(z: complex | np.ndarray) -> complex | np.ndarray:
    """Função de estabilidade do Euler Explícito: R_EE(z) = 1 + z."""
    return 1.0 + z


def amplification_factor_rk4(z: complex | np.ndarray) -> complex | np.ndarray:
    """Função de estabilidade do RK4 Explícito: R_RK4(z) = 1 + z + z^2/2 + z^3/6 + z^4/24."""
    return 1.0 + z + 0.5 * (z ** 2) + (z ** 3) / 6.0 + (z ** 4) / 24.0


def amplification_factor_implicit_euler(z: complex | np.ndarray) -> complex | np.ndarray:
    """Função de estabilidade do Euler Implícito (L-estável): R_EI(z) = 1 / (1 - z)."""
    return 1.0 / (1.0 - z)


def amplification_factor_trapezoidal(z: complex | np.ndarray) -> complex | np.ndarray:
    """Função de estabilidade do Trapézio Implícito / Crank-Nicolson (A-estável): R_CN(z) = (1 + z/2)/(1 - z/2)."""
    return (1.0 + 0.5 * z) / (1.0 - 0.5 * z)


def compute_exact_stability_thresholds(A: np.ndarray) -> Dict[str, Any]:
    """
    Calcula os autovalores ordenados de A, os modos dominantes dos mega-hubs LPsP
    e os passos críticos exatos de estabilidade absoluta para Euler Explícito e RK4.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    eigenvalues_raw, eigenvectors_raw = np.linalg.eig(A_arr)
    sort_idx = np.argsort(np.real(eigenvalues_raw))
    eigenvalues = eigenvalues_raw[sort_idx]
    eigenvectors = eigenvectors_raw[:, sort_idx]

    re_vals = np.real(eigenvalues)
    mod_vals = np.abs(eigenvalues)

    h_ee_all = -2.0 * re_vals / (mod_vals ** 2)
    idx_ee = int(np.argmin(h_ee_all))
    h_crit_ee = float(h_ee_all[idx_ee])

    h_rk4_all = np.array(
        [compute_rk4_stability_limit_for_eigenvalue(complex(lam)) for lam in eigenvalues],
        dtype=np.float64,
    )
    idx_rk4 = int(np.argmin(h_rk4_all))
    h_crit_rk4 = float(h_rk4_all[idx_rk4])

    dominant_hub_idx = int(np.argmax(np.abs(eigenvectors[:, 0])))
    second_hub_idx = int(np.argmax(np.abs(eigenvectors[:, 1]))) if A_arr.shape[0] > 1 else 0

    return {
        "eigenvalues_sorted": eigenvalues,
        "eigenvectors_sorted": eigenvectors,
        "lambda_1": complex(eigenvalues[0]),
        "lambda_1_real": float(np.real(eigenvalues[0])),
        "lambda_2": complex(eigenvalues[1]) if A_arr.shape[0] > 1 else complex(eigenvalues[0]),
        "lambda_2_real": float(np.real(eigenvalues[1])) if A_arr.shape[0] > 1 else float(np.real(eigenvalues[0])),
        "lambda_slowest_real": float(np.real(eigenvalues[-1])),
        "dominant_hub_neuron_idx": dominant_hub_idx,
        "second_hub_neuron_idx": second_hub_idx,
        "h_crit_euler_s": h_crit_ee,
        "h_crit_euler_ms": h_crit_ee * 1000.0,
        "h_crit_rk4_s": h_crit_rk4,
        "h_crit_rk4_ms": h_crit_rk4 * 1000.0,
    }


# =============================================================================
# 2. EXPERIMENTO DE REGIMES DE ESTABILIDADE E EXPLOSÃO NUMÉRICA (N = 120)
# =============================================================================


def run_stability_regime_experiment(
    A: np.ndarray,
    x0: np.ndarray,
    h_values: Optional[Sequence[float]] = None,
    t_window: float = 0.015,
) -> Dict[str, Any]:
    """
    Executa os 4 integradores numéricos na sub-rede principal N = 120 ao longo de
    passos representativos dos regimes de estabilidade:
      - Subcrítico    : h = 0,40 ms (< h_crit_EE = 0,5372 ms) -> todos estáveis
      - Intermediário : h = 0,60 ms (h_crit_EE < h < h_crit_RK4) -> Euler Explícito explode
      - Supercrítico  : h = 1,00 ms (> h_crit_RK4 = 0,7482 ms) -> Euler Explícito e RK4 explodem
      - Rígido largo  : h = 5,00 ms (~9,3x h_crit_EE) -> contraste L-estável (EI) vs. A-estável (CN)
    """
    A_arr = np.asarray(A, dtype=np.float64)
    x0_arr = np.asarray(x0, dtype=np.float64)
    h_list = (
        [float(h) for h in h_values]
        if h_values is not None
        else [float(h) for h in DEFAULT_STABILITY_STEP_SIZES]
    )

    spec_info = compute_exact_stability_thresholds(A_arr)
    lam1 = spec_info["lambda_1"]
    eigs = spec_info["eigenvalues_sorted"]

    regimes: Dict[float, Dict[str, Any]] = {}
    regime_records: List[Dict[str, Any]] = []

    for h in h_list:
        n_steps = max(1, int(round(t_window / h)))
        t_grid = np.linspace(0.0, n_steps * h, n_steps + 1)
        x_exact_grid = exact_trajectory_grid(A_arr, x0_arr, t_grid)

        traj_ee = explicit_euler(A_arr, x0_arr, h, n_steps, overflow_threshold=1.0e80)
        traj_ie = implicit_euler(A_arr, x0_arr, h, n_steps, use_lu_cache=True)
        traj_cn = implicit_trapezoidal(A_arr, x0_arr, h, n_steps, use_lu_cache=True)
        traj_rk4 = explicit_rk4(A_arr, x0_arr, h, n_steps, overflow_threshold=1.0e80)

        z1 = h * lam1
        z_all = h * eigs

        r_ee_lam1 = complex(amplification_factor_explicit_euler(z1))
        r_rk4_lam1 = complex(amplification_factor_rk4(z1))
        r_ie_lam1 = complex(amplification_factor_implicit_euler(z1))
        r_cn_lam1 = complex(amplification_factor_trapezoidal(z1))

        max_amp_ee = float(np.max(np.abs(amplification_factor_explicit_euler(z_all))))
        max_amp_rk4 = float(np.max(np.abs(amplification_factor_rk4(z_all))))
        max_amp_ie = float(np.max(np.abs(amplification_factor_implicit_euler(z_all))))
        max_amp_cn = float(np.max(np.abs(amplification_factor_trapezoidal(z_all))))

        trajectories = {
            "explicit_euler": traj_ee,
            "implicit_euler": traj_ie,
            "implicit_trapezoidal": traj_cn,
            "explicit_rk4": traj_rk4,
        }

        step_errors_inf: Dict[str, np.ndarray] = {}
        final_errors_inf: Dict[str, float] = {}
        empirical_amp_factors: Dict[str, float] = {}
        stability_flags: Dict[str, bool] = {}

        for mkey, traj in trajectories.items():
            diff = traj - x_exact_grid
            err_per_step = np.max(np.abs(diff), axis=1)
            step_errors_inf[mkey] = err_per_step

            finite_mask = np.isfinite(err_per_step)
            is_stable = bool(
                np.all(finite_mask) and float(np.max(err_per_step)) < 10.0
            )
            stability_flags[mkey] = is_stable
            final_errors_inf[mkey] = (
                float(err_per_step[-1]) if bool(finite_mask[-1]) else float("inf")
            )

            # Fator de amplificação empírico médio nos passos onde o modo dominante governa
            valid_idx = np.where(finite_mask & (err_per_step > 1.0e-12))[0]
            if len(valid_idx) >= 4:
                # Usa os últimos passos finitos antes de overflow (ou passos iniciais para estáveis)
                if not is_stable:
                    k_end = int(valid_idx[-1])
                    k_start = max(1, k_end - 4)
                    ratios = err_per_step[k_start + 1 : k_end + 1] / err_per_step[k_start:k_end]
                    empirical_amp_factors[mkey] = float(np.median(ratios))
                else:
                    empirical_amp_factors[mkey] = float(
                        abs(
                            {
                                "explicit_euler": r_ee_lam1,
                                "implicit_euler": r_ie_lam1,
                                "implicit_trapezoidal": r_cn_lam1,
                                "explicit_rk4": r_rk4_lam1,
                            }[mkey]
                        )
                    )
            else:
                empirical_amp_factors[mkey] = float("nan")

        regime_entry = {
            "h_s": h,
            "h_ms": h * 1000.0,
            "n_steps": n_steps,
            "t_grid_s": t_grid,
            "t_grid_ms": t_grid * 1000.0,
            "x_exact_grid": x_exact_grid,
            "trajectories": trajectories,
            "step_errors_inf": step_errors_inf,
            "final_errors_inf": final_errors_inf,
            "stability_flags": stability_flags,
            "z_lambda_1": float(np.real(z1)),
            "R_ee_lambda_1": float(np.real(r_ee_lam1)),
            "R_rk4_lambda_1": float(np.real(r_rk4_lam1)),
            "R_ie_lambda_1": float(np.real(r_ie_lam1)),
            "R_cn_lambda_1": float(np.real(r_cn_lam1)),
            "abs_R_ee_lambda_1": float(abs(r_ee_lam1)),
            "abs_R_rk4_lambda_1": float(abs(r_rk4_lam1)),
            "abs_R_ie_lambda_1": float(abs(r_ie_lam1)),
            "abs_R_cn_lambda_1": float(abs(r_cn_lam1)),
            "max_amp_ee": max_amp_ee,
            "max_amp_rk4": max_amp_rk4,
            "max_amp_ie": max_amp_ie,
            "max_amp_cn": max_amp_cn,
            "empirical_amp_factors": empirical_amp_factors,
        }
        regimes[round(h * 1000.0, 4)] = regime_entry
        regime_records.append(regime_entry)

    return {
        "N": int(A_arr.shape[0]),
        "t_window_s": float(t_window),
        "t_window_ms": float(t_window * 1000.0),
        "spectral_thresholds": spec_info,
        "h_values_s": h_list,
        "h_values_ms": [h * 1000.0 for h in h_list],
        "regimes_by_h_ms": regimes,
        "regime_records": regime_records,
    }


# =============================================================================
# 3. BENCHMARK DE CUSTO COMPUTACIONAL (LU vs. SOLVE vs. EXPLÍCITOS) E ERRO (N = 120)
# =============================================================================


def _measure_execution_time_ms(
    func: Any,
    args: Tuple[Any, ...],
    kwargs: Optional[Dict[str, Any]] = None,
    n_repeats: int = 15,
    n_warmup: int = 1,
) -> Tuple[np.ndarray, float, float]:
    """
    Executa `n_warmup` aquecimentos seguidos de `n_repeats` medições cronometradas
    com `time.perf_counter()`, retornando (resultado, tempo_medio_ms, desvio_padrao_ms).
    """
    kw = kwargs if kwargs is not None else {}
    result = None
    for _ in range(n_warmup):
        result = func(*args, **kw)

    timings_ms: List[float] = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        result = func(*args, **kw)
        t1 = time.perf_counter()
        timings_ms.append((t1 - t0) * 1000.0)

    arr_ms = np.asarray(timings_ms, dtype=np.float64)
    return result, float(np.median(arr_ms)), float(np.std(arr_ms))


def run_cost_and_accuracy_benchmark(
    A: np.ndarray,
    x0: np.ndarray,
    t_final: float = 1.0,
    t_transient: float = 0.01,
    n_repeats: int = 15,
    step_sizes: Optional[Sequence[float]] = None,
) -> List[Dict[str, Any]]:
    """
    Avalia o custo de CPU (em ms) e a precisão global (no transiente t_trans = 10 ms e no
    horizonte lento completo T = 1,0 s) na sub-rede principal N = 120 para uma grade de passos h.

    Para os métodos implícitos (Euler Implícito e Trapézio / Crank-Nicolson), cronometra:
      1) use_lu_cache=False: resolução completa O(K N^3) via np.linalg.solve a cada passo;
      2) use_lu_cache=True : pré-fatoração única O(N^3) via scipy.linalg.lu_factor +
                             substituições triangulares O(K N^2) via lu_solve,
    determinando o fator de aceleração exato Speedup = t_solve / t_LU.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    x0_arr = np.asarray(x0, dtype=np.float64)
    h_list = (
        [float(h) for h in step_sizes]
        if step_sizes is not None
        else [float(h) for h in DEFAULT_BENCHMARK_STEP_SIZES]
    )

    spec_info = compute_exact_stability_thresholds(A_arr)
    lam1 = spec_info["lambda_1"]
    h_crit_ee = spec_info["h_crit_euler_s"]
    h_crit_rk4 = spec_info["h_crit_rk4_s"]

    bench_rows: List[Dict[str, Any]] = []

    for h in h_list:
        n_steps_total = max(1, int(round(t_final / h)))
        t_final_actual = n_steps_total * h

        n_steps_trans = max(1, int(round(t_transient / h)))
        t_trans_actual = n_steps_trans * h

        x_exact_trans = exact_matrix_exponential(A_arr, x0_arr, t_trans_actual)
        norm_exact_trans_inf = float(np.linalg.norm(x_exact_trans, ord=np.inf))
        norm_exact_trans_2 = float(np.linalg.norm(x_exact_trans, ord=2))

        x_exact_final = exact_matrix_exponential(A_arr, x0_arr, t_final_actual)
        norm_exact_final_inf = float(np.linalg.norm(x_exact_final, ord=np.inf))
        norm_exact_final_2 = float(np.linalg.norm(x_exact_final, ord=2))

        z1 = h * lam1
        amp_ee = float(abs(amplification_factor_explicit_euler(z1)))
        amp_rk4 = float(abs(amplification_factor_rk4(z1)))
        amp_ie = float(abs(amplification_factor_implicit_euler(z1)))
        amp_cn = float(abs(amplification_factor_trapezoidal(z1)))
        r_ie_signed = float(np.real(amplification_factor_implicit_euler(z1)))
        r_cn_signed = float(np.real(amplification_factor_trapezoidal(z1)))

        ee_stable = bool(h <= h_crit_ee)
        rk4_stable = bool(h <= h_crit_rk4)

        # 1. Euler Explícito
        if ee_stable:
            traj_ee, ee_time_ms, ee_std_ms = _measure_execution_time_ms(
                explicit_euler,
                args=(A_arr, x0_arr, h, n_steps_total),
                n_repeats=n_repeats,
            )
            ee_err_trans_inf = float(np.linalg.norm(traj_ee[n_steps_trans] - x_exact_trans, ord=np.inf))
            ee_err_trans_rel2 = float(np.linalg.norm(traj_ee[n_steps_trans] - x_exact_trans, ord=2) / norm_exact_trans_2)
            ee_err_final_inf = float(np.linalg.norm(traj_ee[-1] - x_exact_final, ord=np.inf))
            ee_err_final_rel2 = float(np.linalg.norm(traj_ee[-1] - x_exact_final, ord=2) / norm_exact_final_2)
        else:
            traj_ee_short = explicit_euler(A_arr, x0_arr, h, min(n_steps_total, 250))
            ee_time_ms = float("nan")
            ee_std_ms = float("nan")
            ee_err_trans_inf = float(np.linalg.norm(traj_ee_short[min(n_steps_trans, len(traj_ee_short) - 1)] - x_exact_trans, ord=np.inf))
            if not np.isfinite(ee_err_trans_inf) or ee_err_trans_inf > 1.0e2:
                ee_err_trans_inf = float("inf")
            ee_err_trans_rel2 = float("inf")
            ee_err_final_inf = float("inf")
            ee_err_final_rel2 = float("inf")

        # 2. RK4 Explícito
        if rk4_stable:
            traj_rk4, rk4_time_ms, rk4_std_ms = _measure_execution_time_ms(
                explicit_rk4,
                args=(A_arr, x0_arr, h, n_steps_total),
                n_repeats=n_repeats,
            )
            rk4_err_trans_inf = float(np.linalg.norm(traj_rk4[n_steps_trans] - x_exact_trans, ord=np.inf))
            rk4_err_trans_rel2 = float(np.linalg.norm(traj_rk4[n_steps_trans] - x_exact_trans, ord=2) / norm_exact_trans_2)
            rk4_err_final_inf = float(np.linalg.norm(traj_rk4[-1] - x_exact_final, ord=np.inf))
            rk4_err_final_rel2 = float(np.linalg.norm(traj_rk4[-1] - x_exact_final, ord=2) / norm_exact_final_2)
        else:
            traj_rk4_short = explicit_rk4(A_arr, x0_arr, h, min(n_steps_total, 250))
            rk4_time_ms = float("nan")
            rk4_std_ms = float("nan")
            rk4_err_trans_inf = float(np.linalg.norm(traj_rk4_short[min(n_steps_trans, len(traj_rk4_short) - 1)] - x_exact_trans, ord=np.inf))
            if not np.isfinite(rk4_err_trans_inf) or rk4_err_trans_inf > 1.0e2:
                rk4_err_trans_inf = float("inf")
            rk4_err_trans_rel2 = float("inf")
            rk4_err_final_inf = float("inf")
            rk4_err_final_rel2 = float("inf")

        # 3. Euler Implícito (np.linalg.solve vs. lu_factor + lu_solve)
        # Para passos muito pequenos (K >= 1667), usa max(5, n_repeats // 3) repetições no modo solve lento
        repeats_solve = max(5, n_repeats // 3) if n_steps_total >= 1667 else max(7, n_repeats // 2) if n_steps_total >= 1000 else n_repeats
        traj_ie_solve, ie_solve_ms, ie_solve_std_ms = _measure_execution_time_ms(
            implicit_euler,
            args=(A_arr, x0_arr, h, n_steps_total),
            kwargs={"use_lu_cache": False},
            n_repeats=repeats_solve,
        )
        traj_ie_lu, ie_lu_ms, ie_lu_std_ms = _measure_execution_time_ms(
            implicit_euler,
            args=(A_arr, x0_arr, h, n_steps_total),
            kwargs={"use_lu_cache": True},
            n_repeats=n_repeats,
        )
        ie_speedup = float(ie_solve_ms / ie_lu_ms)
        ie_lu_vs_solve_diff = float(np.max(np.abs(traj_ie_lu[-1] - traj_ie_solve[-1])))

        ie_err_trans_inf = float(np.linalg.norm(traj_ie_lu[n_steps_trans] - x_exact_trans, ord=np.inf))
        ie_err_trans_rel2 = float(np.linalg.norm(traj_ie_lu[n_steps_trans] - x_exact_trans, ord=2) / norm_exact_trans_2)
        ie_err_final_inf = float(np.linalg.norm(traj_ie_lu[-1] - x_exact_final, ord=np.inf))
        ie_err_final_rel2 = float(np.linalg.norm(traj_ie_lu[-1] - x_exact_final, ord=2) / norm_exact_final_2)

        # 4. Trapézio Implícito / Crank-Nicolson (np.linalg.solve vs. lu_factor + lu_solve)
        traj_cn_solve, cn_solve_ms, cn_solve_std_ms = _measure_execution_time_ms(
            implicit_trapezoidal,
            args=(A_arr, x0_arr, h, n_steps_total),
            kwargs={"use_lu_cache": False},
            n_repeats=repeats_solve,
        )
        traj_cn_lu, cn_lu_ms, cn_lu_std_ms = _measure_execution_time_ms(
            implicit_trapezoidal,
            args=(A_arr, x0_arr, h, n_steps_total),
            kwargs={"use_lu_cache": True},
            n_repeats=n_repeats,
        )
        cn_speedup = float(cn_solve_ms / cn_lu_ms)
        cn_lu_vs_solve_diff = float(np.max(np.abs(traj_cn_lu[-1] - traj_cn_solve[-1])))

        cn_err_trans_inf = float(np.linalg.norm(traj_cn_lu[n_steps_trans] - x_exact_trans, ord=np.inf))
        cn_err_trans_rel2 = float(np.linalg.norm(traj_cn_lu[n_steps_trans] - x_exact_trans, ord=2) / norm_exact_trans_2)
        cn_err_final_inf = float(np.linalg.norm(traj_cn_lu[-1] - x_exact_final, ord=np.inf))
        cn_err_final_rel2 = float(np.linalg.norm(traj_cn_lu[-1] - x_exact_final, ord=2) / norm_exact_final_2)

        bench_rows.append(
            {
                "h_s": h,
                "h_ms": h * 1000.0,
                "n_steps_total": n_steps_total,
                "n_steps_trans": n_steps_trans,
                "t_final_actual_s": t_final_actual,
                "t_trans_actual_s": t_trans_actual,
                "z_lambda_1": float(np.real(z1)),
                "amp_ee": amp_ee,
                "amp_rk4": amp_rk4,
                "amp_ie": amp_ie,
                "amp_cn": amp_cn,
                "r_ie_signed": r_ie_signed,
                "r_cn_signed": r_cn_signed,
                "ee_stable": ee_stable,
                "rk4_stable": rk4_stable,
                "ee_time_ms": ee_time_ms,
                "ee_std_ms": ee_std_ms,
                "rk4_time_ms": rk4_time_ms,
                "rk4_std_ms": rk4_std_ms,
                "ie_solve_ms": ie_solve_ms,
                "ie_solve_std_ms": ie_solve_std_ms,
                "ie_lu_ms": ie_lu_ms,
                "ie_lu_std_ms": ie_lu_std_ms,
                "ie_speedup": ie_speedup,
                "cn_solve_ms": cn_solve_ms,
                "cn_solve_std_ms": cn_solve_std_ms,
                "cn_lu_ms": cn_lu_ms,
                "cn_lu_std_ms": cn_lu_std_ms,
                "cn_speedup": cn_speedup,
                "ee_err_trans_inf": ee_err_trans_inf,
                "ee_err_trans_rel2": ee_err_trans_rel2,
                "ee_err_final_inf": ee_err_final_inf,
                "ee_err_final_rel2": ee_err_final_rel2,
                "rk4_err_trans_inf": rk4_err_trans_inf,
                "rk4_err_trans_rel2": rk4_err_trans_rel2,
                "rk4_err_final_inf": rk4_err_final_inf,
                "rk4_err_final_rel2": rk4_err_final_rel2,
                "ie_err_trans_inf": ie_err_trans_inf,
                "ie_err_trans_rel2": ie_err_trans_rel2,
                "ie_err_final_inf": ie_err_final_inf,
                "ie_err_final_rel2": ie_err_final_rel2,
                "cn_err_trans_inf": cn_err_trans_inf,
                "cn_err_trans_rel2": cn_err_trans_rel2,
                "cn_err_final_inf": cn_err_final_inf,
                "cn_err_final_rel2": cn_err_final_rel2,
                "ie_lu_vs_solve_diff": ie_lu_vs_solve_diff,
                "cn_lu_vs_solve_diff": cn_lu_vs_solve_diff,
                "norm_exact_trans_inf": norm_exact_trans_inf,
                "norm_exact_final_inf": norm_exact_final_inf,
            }
        )

    return bench_rows


# =============================================================================
# 4. EXPORTAÇÃO DA TABELA 4 EM CSV E LATEX
# =============================================================================


def export_benchmark_tables(
    bench_rows: List[Dict[str, Any]],
    csv_path: str | Path = "results/tables/tab4_stability_cost_N120.csv",
    tex_path: str | Path = "results/tables/tab4_stability_cost_N120.tex",
) -> Tuple[Path, Path]:
    """
    Exporta a Tabela 4 de estabilidade, erro global e custo computacional (pré-fatoração LU
    vs. resolução completa a cada passo) em N = 120 nos formatos CSV e LaTeX.
    """
    out_csv = Path(csv_path)
    out_tex = Path(tex_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_tex.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "h_s",
        "h_ms",
        "n_steps_total",
        "z_lambda_1",
        "amp_ee",
        "amp_rk4",
        "r_ie_signed",
        "r_cn_signed",
        "ee_stable",
        "rk4_stable",
        "ee_time_ms",
        "rk4_time_ms",
        "ie_solve_ms",
        "ie_lu_ms",
        "ie_speedup",
        "cn_solve_ms",
        "cn_lu_ms",
        "cn_speedup",
        "ee_err_trans_inf",
        "rk4_err_trans_inf",
        "ie_err_trans_inf",
        "cn_err_trans_inf",
        "ee_err_final_inf",
        "rk4_err_final_inf",
        "ie_err_final_inf",
        "cn_err_final_inf",
        "ie_lu_vs_solve_diff",
        "cn_lu_vs_solve_diff",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in bench_rows:
            writer.writerow({k: row[k] for k in fieldnames})

    def _fmt_sci_tex(val: float) -> str:
        if not np.isfinite(val):
            return "\\textbf{Explode ($\\to\\infty$)}"
        if val == 0.0:
            return "$0$"
        exp = int(np.floor(np.log10(abs(val))))
        mant = val / (10.0 ** exp)
        mant_str = f"{mant:.2f}".replace(".", ",")
        return f"${mant_str} \\times 10^{{{exp}}}$"

    def _fmt_time_tex(val: float) -> str:
        if not np.isfinite(val):
            return "---"
        return f"${val:.2f}$".replace(".", ",")

    tex_lines = [
        "% Tabela gerada automaticamente por scripts/benchmark_stability.py",
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Comparativo de estabilidade absoluta, erro global no transiente ($t_{\\text{trans}} = 10\\,\\text{ms}$) e no regime lento ($T = 1{,}0\\,\\text{s}$), e custo computacional de CPU na sub-rede principal ($N = 120$, $\\lambda_1 = -3722{,}86\\,\\text{s}^{-1}$, $h_{\\text{crit, EE}} = 0{,}537\\,\\text{ms}$, $h_{\\text{crit, RK4}} = 0{,}748\\,\\text{ms}$): ganho de desempenho (\\textit{speedup}) da pré-fatoração $LU$ única ($\\mathcal{O}(N^3 + KN^2)$) sobre \\texttt{np.linalg.solve} a cada passo ($\\mathcal{O}(KN^3)$).}",
        "\\label{tab:estabilidade_custo_N120}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.9pt}",
        "\\begin{tabular}{@{}cccccccccccc@{}}",
        "\\toprule",
        " & & \\multicolumn{4}{c}{\\textbf{Erro Global no Transiente $E_\\infty(t_{\\text{trans}}\\approx 10\\,\\text{ms})$}} & \\multicolumn{2}{c}{\\textbf{Erro em $T = 1{,}0\\,\\text{s}$}} & \\multicolumn{4}{c}{\\textbf{Tempo de CPU em $T = 1{,}0\\,\\text{s}$ (ms) e \\textit{Speedup} $LU$}} \\\\",
        "\\cmidrule(lr){3-6} \\cmidrule(lr){7-8} \\cmidrule(l){9-12}",
        "\\textbf{$h$ (ms)} & \\textbf{Passos $K$} & \\textbf{Euler Expl.} & \\textbf{RK4 Expl.} & \\textbf{Euler Impl.} & \\textbf{Trapézio/CN} & \\textbf{Euler Impl.} & \\textbf{Trapézio/CN} & \\textbf{Expl. (EE / RK4)} & \\textbf{CN (\\texttt{solve})} & \\textbf{CN ($LU$)} & \\textbf{\\textit{Speedup} (EI / CN)} \\\\",
        "\\midrule",
    ]

    for row in bench_rows:
        h_ms_str = f"${row['h_ms']:.2f}$".replace(".", ",")
        k_str = f"{row['n_steps_total']}"
        if not row["ee_stable"]:
            if abs(row["h_ms"] - 0.60) < 1e-6 and np.isfinite(row["ee_err_trans_inf"]):
                ee_tr = f"{_fmt_sci_tex(row['ee_err_trans_inf'])} (div.)"
            else:
                ee_tr = "\\textbf{Explode ($\\to\\infty$)}"
        else:
            ee_tr = _fmt_sci_tex(row["ee_err_trans_inf"])

        if not row["rk4_stable"]:
            rk4_tr = "\\textbf{Explode ($\\to\\infty$)}"
        else:
            rk4_tr = _fmt_sci_tex(row["rk4_err_trans_inf"])

        ie_tr = _fmt_sci_tex(row["ie_err_trans_inf"])
        cn_tr = _fmt_sci_tex(row["cn_err_trans_inf"])
        ie_fn = _fmt_sci_tex(row["ie_err_final_inf"])
        cn_fn = _fmt_sci_tex(row["cn_err_final_inf"])

        if row["ee_stable"] and row["rk4_stable"]:
            expl_t = f"{_fmt_time_tex(row['ee_time_ms'])} / {_fmt_time_tex(row['rk4_time_ms'])}"
        elif row["rk4_stable"]:
            expl_t = f"--- / {_fmt_time_tex(row['rk4_time_ms'])}"
        else:
            expl_t = "--- / ---"

        cn_sv_t = _fmt_time_tex(row["cn_solve_ms"])
        cn_lu_t = _fmt_time_tex(row["cn_lu_ms"])
        sp_ie = f"{row['ie_speedup']:.1f}\\times".replace(".", ",")
        sp_cn = f"{row['cn_speedup']:.1f}\\times".replace(".", ",")
        sp_str = f"$\\mathbf{{{sp_ie}}}$ / $\\mathbf{{{sp_cn}}}$"

        tex_lines.append(
            f"{h_ms_str} & {k_str} & {ee_tr} & {rk4_tr} & {ie_tr} & {cn_tr} & "
            f"{ie_fn} & {cn_fn} & {expl_t} & {cn_sv_t} & {cn_lu_t} & {sp_str} \\\\"
        )

    tex_lines.extend(
        [
            "\\bottomrule",
            "\\multicolumn{12}{@{}l}{\\scriptsize Nota: Em $h \\ge 5{,}00\\,\\text{ms}$ ($|h\\lambda_1| \\ge 18{,}61$), o Trapézio/CN ($A$-estável, $R_{\\text{CN}}(h\\lambda_1) \\to -1$) apresenta oscilação transiente amortecida em $t = 10\\,\\text{ms}$, mas recupera precisão $\\mathcal{O}(h^2)$ em $T = 1{,}0\\,\\text{s}$.}\\\\",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    out_tex.write_text("\n".join(tex_lines), encoding="utf-8")

    return out_csv, out_tex


# =============================================================================
# 5. VISUALIZAÇÃO DE ALTA RESOLUÇÃO — FIGURA 4 (ESTABILIDADE E EXPLOSÃO, 300 DPI)
# =============================================================================


def plot_stability_explosion(
    stab_data: Dict[str, Any],
    A: np.ndarray,
    x0: np.ndarray,
    save_paths: Optional[Sequence[str | Path] | str | Path] = None,
    show: bool = False,
) -> List[Path]:
    """
    Gera a Figura 4 (300 DPI, qualidade de publicação em português):
      - Painel (a): Trajetórias temporais do mega-hub dominante LPsP(PB13)_R (índice 1,
                    d_in = 3708, modo lambda_1 = -3722,86 s^-1) em N = 120 sob passo
                    supercrítico h = 1,00 ms (> h_crit_RK4 = 0,748 ms) e passo intermediário
                    h = 0,60 ms (no inset), demonstrando a explosão oscilatória violenta do
                    Euler Explícito e do RK4 Explícito enquanto o Euler Implícito e o Trapézio
                    Implícito (Crank-Nicolson) permanecem incondicionalmente estáveis sobre
                    a solução analítica exata e^{At} x0.
      - Painel (b): Magnitude do fator de amplificação |R(h * lambda_1)| vs. passo de integração
                    h (ms) para o autovalor dominante lambda_1 = -3722,86 s^-1, destacando o teto
                    de estabilidade absoluta |R| = 1, as fronteiras verticais exatas h_crit_EE =
                    0,5372 ms e h_crit_RK4 = 0,7482 ms, e o contraste assintótico entre o Euler
                    Implícito L-estável (|R_EI| -> 0) e o Trapézio A-estável (|R_CN| -> 1).
    """
    import matplotlib.pyplot as plt

    if save_paths is None:
        target_paths: List[Path] = [
            Path("results/figures/fig4_stability_explosion_N120.png"),
            Path("report/fig4_stability_explosion_N120.png"),
        ]
    elif isinstance(save_paths, (str, Path)):
        target_paths = [Path(save_paths)]
    else:
        target_paths = [Path(p) for p in save_paths]

    A_arr = np.asarray(A, dtype=np.float64)
    x0_arr = np.asarray(x0, dtype=np.float64)
    spec = stab_data["spectral_thresholds"]
    lam1_real = float(spec["lambda_1_real"])  # -3722.8564 s^-1
    h_crit_ee_ms = float(spec["h_crit_euler_ms"])  # 0.53722 ms
    h_crit_rk4_ms = float(spec["h_crit_rk4_ms"])  # 0.74816 ms
    hub_idx = int(spec["dominant_hub_neuron_idx"])  # idx 1: LPsP(PB13)_R (d_in = 3708)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.2,
            "axes.labelsize": 10.2,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.5, 6.5), gridspec_kw={"width_ratios": [1.10, 1.10]}
    )
    fig.subplots_adjust(wspace=0.25, top=0.81, bottom=0.13, left=0.06, right=0.97)

    # =========================================================================
    # Painel (a): Explosão Numérica vs. Estabilidade Incondicional em N = 120
    # =========================================================================
    t_plot_end_s = 0.010  # 10,0 ms
    t_fine_s = np.linspace(0.0, t_plot_end_s, 401)
    t_fine_ms = t_fine_s * 1000.0
    x_exact_fine = exact_trajectory_grid(A_arr, x0_arr, t_fine_s)

    # Regime supercrítico principal: h = 1,00 ms (10 passos em 10 ms)
    h_super = 1.0e-3
    n_super = 10
    t_super_ms = np.linspace(0.0, n_super * h_super * 1000.0, n_super + 1)

    traj_ee_1ms = explicit_euler(A_arr, x0_arr, h_super, n_super)
    traj_rk4_1ms = explicit_rk4(A_arr, x0_arr, h_super, n_super)
    traj_ie_1ms = implicit_euler(A_arr, x0_arr, h_super, n_super, use_lu_cache=True)
    traj_cn_1ms = implicit_trapezoidal(A_arr, x0_arr, h_super, n_super, use_lu_cache=True)

    # Faixa sombreada da região física estável [0, 0.25]
    ax1.axhspan(-0.02, 0.25, color="#eef8f3", alpha=0.65, zorder=0)
    ax1.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9, alpha=0.7, zorder=1)

    # Solução analítica exata (curva preta contínua espessa)
    ax1.plot(
        t_fine_ms,
        x_exact_fine[:, hub_idx],
        color="#111111",
        linestyle="-",
        linewidth=2.5,
        label="Solução Exata $\\mathbf{x}(t) = e^{At}\\mathbf{x}_0$ (Hub LPsP, $d_{\\mathrm{in}}=3708$)",
        zorder=4,
    )

    # Métodos Implícitos em h = 1,00 ms
    ax1.plot(
        t_super_ms,
        traj_ie_1ms[:, hub_idx],
        "-s",
        color="#1f77b4",
        linewidth=1.9,
        markersize=5.8,
        markerfacecolor="white",
        markeredgecolor="#1f77b4",
        markeredgewidth=1.5,
        label="Euler Implícito ($h = 1,00\\,\\mathrm{ms}$, $|R_{\\mathrm{EI}}| = 0,212 < 1$, Estável)",
        zorder=6,
    )
    ax1.plot(
        t_super_ms,
        traj_cn_1ms[:, hub_idx],
        "-^",
        color="#ff7f0e",
        linewidth=1.9,
        markersize=6.2,
        markerfacecolor="#ff7f0e",
        markeredgecolor="white",
        markeredgewidth=0.5,
        label="Trapézio / Crank-Nicolson ($h = 1,00\\,\\mathrm{ms}$, $|R_{\\mathrm{CN}}| = 0,301 < 1$, Estável)",
        zorder=5,
    )

    # Métodos Explícitos divergentes em h = 1,00 ms (recortados nos primeiros 5 passos para não cruzar o inset)
    ax1.plot(
        t_super_ms[:5],
        traj_ee_1ms[:5, hub_idx],
        "--o",
        color="#d62728",
        linewidth=1.9,
        markersize=6.0,
        markerfacecolor="#d62728",
        markeredgecolor="white",
        markeredgewidth=0.5,
        label="Euler Explícito ($h = 1,00\\,\\mathrm{ms}$, $R_{\\mathrm{EE}} = -2,723$, Explode!)",
        zorder=7,
    )
    ax1.plot(
        t_super_ms[:5],
        traj_rk4_1ms[:5, hub_idx],
        "-.D",
        color="#2ca02c",
        linewidth=1.9,
        markersize=5.6,
        markerfacecolor="#2ca02c",
        markeredgecolor="white",
        markeredgewidth=0.5,
        label="RK4 Explícito ($h = 1,00\\,\\mathrm{ms}$, $R_{\\mathrm{RK4}} = +3,611$, Explode!)",
        zorder=7,
    )

    # Anotação da explosão alternada do Euler Explícito (R_EE = -2,723 < -1) apontando para o pico positivo em t = 3 ms
    y_ee_step3 = float(traj_ee_1ms[3, hub_idx])
    y_ee_step4 = float(traj_ee_1ms[4, hub_idx])
    ax1.annotate(
        "Explosão oscilatória do Euler Explícito\n"
        f"$R_{{\\mathrm{{EE}}}}(h\\lambda_1) = -2,723$ ($|R| > 1$)\n"
        f"$x_1(3\\,\\mathrm{{ms}}) = +{y_ee_step3:.2f},\\; x_1(4\\,\\mathrm{{ms}}) = {y_ee_step4:.2f}$".replace(".", ","),
        xy=(3.0, y_ee_step3),
        xytext=(0.15, 0.62),
        fontsize=7.3,
        fontweight="bold",
        color="#990000",
        arrowprops=dict(arrowstyle="->", color="#990000", lw=1.25),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#fff5f0", edgecolor="#d62728", alpha=0.95),
        zorder=9,
    )

    # Anotação da explosão monotônica do RK4 Explícito (R_RK4 = +3,611 > 1) apontando para t = 3 ms no quadrante inferior esquerdo
    y_rk4_step3 = float(traj_rk4_1ms[3, hub_idx])
    ax1.annotate(
        "Explosão monotônica do RK4 Explícito\n"
        f"$R_{{\\mathrm{{RK4}}}}(h\\lambda_1) = +3,611$ ($h > h_{{\\mathrm{{crit, RK4}}}}$)\n"
        f"$x_1(3\\,\\mathrm{{ms}}) = {y_rk4_step3:.2f} \\to -\\infty$".replace(".", ","),
        xy=(3.0, y_rk4_step3),
        xytext=(0.15, -0.58),
        fontsize=7.3,
        fontweight="bold",
        color="#005a32",
        arrowprops=dict(arrowstyle="->", color="#005a32", lw=1.25),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#f7fcf5", edgecolor="#2ca02c", alpha=0.95),
        zorder=9,
    )

    # Anotação da estabilidade dos métodos implícitos acompanhando a solução exata
    y_ex_6ms = float(exact_matrix_exponential(A_arr, x0_arr, 0.006)[hub_idx])
    ax1.annotate(
        "Euler Implícito e Trapézio/CN estáveis\n"
        "seguem o equilíbrio dinâmico ($e^{At}\\mathbf{x}_0$)",
        xy=(6.0, y_ex_6ms),
        xytext=(4.55, -0.34),
        fontsize=7.4,
        fontweight="bold",
        color="#08519c",
        arrowprops=dict(arrowstyle="->", color="#08519c", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#f0f8ff", edgecolor="#1f77b4", alpha=0.95),
        zorder=9,
    )

    ax1.set_xlim(-0.25, 10.35)
    ax1.set_ylim(-1.05, 1.08)
    ax1.set_title(
        "(a) Trajetórias do Mega-Hub LPsP ($N = 120$) em $h = 1,00\\,\\mathrm{ms} > h_{\\mathrm{crit}}$",
        fontweight="bold",
        pad=14,
    )
    ax1.set_xlabel("Tempo $t$ [$\\mathrm{ms}$]")
    ax1.set_ylabel("Atividade do Hub dominante $x_1(t)$ [LPsP(PB13)_R]")
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(
        loc="lower right",
        fontsize=6.65,
        framealpha=0.95,
        borderpad=0.30,
        labelspacing=0.26,
    )

    # Inset no Painel (a): Passo intermediário h = 0,60 ms (h_crit_EE < 0,60 < h_crit_RK4)
    # Posicionado no quadrante superior direito livre (t in [4.7, 10] ms, y in [0.36, 1.03])
    ax1_inset = ax1.inset_axes([0.52, 0.60, 0.44, 0.35])
    ax1_inset.set_zorder(10)
    h_mid = 6.0e-4  # 0,60 ms
    n_mid = 14      # até 8,4 ms
    t_mid_ms = np.linspace(0.0, n_mid * h_mid * 1000.0, n_mid + 1)
    t_mid_fine = np.linspace(0.0, n_mid * h_mid, 150)
    x_mid_exact = exact_trajectory_grid(A_arr, x0_arr, t_mid_fine)[:, hub_idx]

    m_ee = explicit_euler(A_arr, x0_arr, h_mid, n_mid)[:, hub_idx]
    m_rk4 = explicit_rk4(A_arr, x0_arr, h_mid, n_mid)[:, hub_idx]
    m_cn = implicit_trapezoidal(A_arr, x0_arr, h_mid, n_mid)[:, hub_idx]
    m_ie = implicit_euler(A_arr, x0_arr, h_mid, n_mid)[:, hub_idx]

    ax1_inset.plot(t_mid_fine * 1000.0, x_mid_exact, color="#111111", lw=1.8, label="Exata")
    ax1_inset.plot(t_mid_ms, m_ee, "--o", color="#d62728", markersize=3.2, lw=1.1, label="EE (explode)")
    ax1_inset.plot(t_mid_ms, m_rk4, "-D", color="#2ca02c", markersize=3.0, lw=1.2, label="RK4 (estável)")
    ax1_inset.plot(t_mid_ms, m_cn, ":^", color="#ff7f0e", markersize=3.2, lw=1.1, label="CN (estável)")
    ax1_inset.plot(t_mid_ms, m_ie, "--s", color="#1f77b4", markersize=2.8, lw=1.0, label="EI (estável)")
    ax1_inset.set_xlim(-0.2, 8.6)
    ax1_inset.set_ylim(-0.32, 0.48)
    ax1_inset.set_title(
        "Regime Intermediário $h = 0,60\\,\\mathrm{ms}$\n($h_{\\mathrm{crit,EE}} < 0,60 < h_{\\mathrm{crit,RK4}}$: só EE diverge)",
        fontsize=6.5,
        fontweight="bold",
        pad=2.5,
    )
    ax1_inset.set_xlabel("$t$ [$\\mathrm{ms}$]", fontsize=6.0, labelpad=1)
    ax1_inset.set_ylabel("$x_1(t)$", fontsize=6.0, labelpad=1)
    ax1_inset.tick_params(labelsize=5.7)
    ax1_inset.grid(True, linestyle=":", alpha=0.45)
    ax1_inset.legend(
        loc="upper left",
        fontsize=5.3,
        ncol=2,
        framealpha=0.92,
        borderpad=0.2,
        handletextpad=0.3,
        columnspacing=0.6,
    )

    # =========================================================================
    # Painel (b): Fator de Amplificação |R(h * lambda_1)| vs. Passo h (ms)
    # =========================================================================
    h_grid_ms = np.linspace(0.01, 5.25, 600)
    h_grid_s = h_grid_ms / 1000.0
    z_grid = h_grid_s * lam1_real  # z = h * lambda_1 < 0

    amp_ee_curve = np.abs(amplification_factor_explicit_euler(z_grid))
    amp_rk4_curve = np.abs(amplification_factor_rk4(z_grid))
    amp_ie_curve = np.abs(amplification_factor_implicit_euler(z_grid))
    amp_cn_curve = np.abs(amplification_factor_trapezoidal(z_grid))

    # Regiões sombreadas: Estabilidade (|R| <= 1) vs. Instabilidade (|R| > 1)
    ax2.axhspan(0.0, 1.0, color="#eef8f3", alpha=0.72, zorder=0)
    ax2.axhspan(1.0, 100.0, color="#fff0f0", alpha=0.55, zorder=0)
    ax2.axhline(
        1.0,
        color="#111111",
        linestyle="-",
        linewidth=1.6,
        label="Fronteira de Estabilidade Absoluta $|R(h\\lambda_1)| = 1$",
        zorder=4,
    )

    # Curvas teóricas de |R(h * lambda_1)|
    ax2.plot(
        h_grid_ms,
        amp_ee_curve,
        color="#d62728",
        linestyle="--",
        linewidth=2.1,
        label="Euler Explícito $|R_{\\mathrm{EE}}(z)| = |1 + z|$ (condicional)",
        zorder=5,
    )
    ax2.plot(
        h_grid_ms,
        amp_rk4_curve,
        color="#2ca02c",
        linestyle="-.",
        linewidth=2.1,
        label="RK4 Explícito $|R_{\\mathrm{RK4}}(z)| = |\\sum_{m=0}^4 z^m/m!|$ (condicional)",
        zorder=5,
    )
    ax2.plot(
        h_grid_ms,
        amp_cn_curve,
        color="#ff7f0e",
        linestyle="-",
        linewidth=2.1,
        label="Trapézio / CN $|R_{\\mathrm{CN}}(z)| = |\\frac{1+z/2}{1-z/2}| < 1$ ($A$-estável, $|R|\\to 1$)",
        zorder=6,
    )
    ax2.plot(
        h_grid_ms,
        amp_ie_curve,
        color="#1f77b4",
        linestyle="-",
        linewidth=2.2,
        label="Euler Implícito $|R_{\\mathrm{EI}}(z)| = |\\frac{1}{1-z}| < 1$ ($L$-estável, $|R|\\to 0$)",
        zorder=6,
    )

    # Marca os 4 passos testados experimentalmente (0.40, 0.60, 1.00, 5.00 ms)
    for rec in stab_data["regime_records"]:
        hm = float(rec["h_ms"])
        ax2.scatter([hm], [rec["abs_R_ee_lambda_1"]], color="#d62728", s=42, marker="o", edgecolor="white", linewidth=0.6, zorder=8)
        ax2.scatter([hm], [rec["abs_R_rk4_lambda_1"]], color="#2ca02c", s=42, marker="D", edgecolor="white", linewidth=0.6, zorder=8)
        ax2.scatter([hm], [rec["abs_R_cn_lambda_1"]], color="#ff7f0e", s=46, marker="^", edgecolor="white", linewidth=0.6, zorder=8)
        ax2.scatter([hm], [rec["abs_R_ie_lambda_1"]], color="#1f77b4", s=42, marker="s", edgecolor="white", linewidth=0.6, zorder=8)

    # Linhas verticais dos passos críticos h_crit_EE e h_crit_RK4
    ax2.axvline(h_crit_ee_ms, color="#d62728", linestyle=":", linewidth=1.4, zorder=3)
    ax2.axvline(h_crit_rk4_ms, color="#2ca02c", linestyle=":", linewidth=1.4, zorder=3)

    ax2.annotate(
        f"$h_{{\\mathrm{{crit, EE}}}} = {h_crit_ee_ms:.3f}\\,\\mathrm{{ms}}$\n($2/|\\lambda_1|$)".replace(".", ","),
        xy=(h_crit_ee_ms, 1.0),
        xytext=(1.12, 1.18),
        fontsize=7.4,
        fontweight="bold",
        color="#990000",
        arrowprops=dict(arrowstyle="->", color="#990000", lw=1.15),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff5f0", edgecolor="#d62728", alpha=0.94),
        zorder=9,
    )
    ax2.annotate(
        f"$h_{{\\mathrm{{crit, RK4}}}} = {h_crit_rk4_ms:.3f}\\,\\mathrm{{ms}}$\n($2,785/|\\lambda_1|$)".replace(".", ","),
        xy=(h_crit_rk4_ms, 1.0),
        xytext=(1.12, 1.65),
        fontsize=7.4,
        fontweight="bold",
        color="#005a32",
        arrowprops=dict(arrowstyle="->", color="#005a32", lw=1.15),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f7fcf5", edgecolor="#2ca02c", alpha=0.94),
        zorder=9,
    )

    # Anotação do contraste L-estabilidade vs. A-estabilidade em h = 5,00 ms (z = -18,61)
    r_ie_5ms = float(abs(amplification_factor_implicit_euler(0.005 * lam1_real)))
    r_cn_5ms = float(amplification_factor_trapezoidal(0.005 * lam1_real))
    ax2.annotate(
        f"Contraste em passo rígido $h = 5,00\\,\\mathrm{{ms}}$ ($z_1 = -18,61$):\n"
        f"• Trapézio ($A$-estável): $R_{{\\mathrm{{CN}}}} = {r_cn_5ms:.3f}$ (oscilação amortecida)\n"
        f"• Euler Impl. ($L$-estável): $R_{{\\mathrm{{EI}}}} = +{r_ie_5ms:.3f}$ (amortecimento forte)".replace(".", ","),
        xy=(5.0, r_ie_5ms),
        xytext=(1.42, 0.22),
        fontsize=7.2,
        color="#08306b",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#08306b", lw=1.15),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#f0f8ff", edgecolor="#1f77b4", alpha=0.95),
        zorder=9,
    )

    ax2.text(
        3.25,
        1.35,
        "REGIÃO INSTÁVEL\n$|R(h\\lambda_1)| > 1$ (Explosão)",
        fontsize=7.6,
        fontweight="bold",
        color="#990000",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffe6e6", edgecolor="#d62728", alpha=0.92),
    )
    ax2.text(
        4.15,
        0.54,
        "REGIÃO ESTÁVEL\n$|R(h\\lambda_1)| \\leq 1$ (Amortecimento)",
        fontsize=7.6,
        fontweight="bold",
        color="#005a32",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#e6f5ea", edgecolor="#2ca02c", alpha=0.92),
    )

    ax2.set_xlim(0.0, 5.3)
    ax2.set_ylim(0.0, 3.35)
    ax2.set_title(
        "(b) Fator de Amplificação $|R(h\\lambda_1)|$ no Modo Rápido ($\\lambda_1 = -3722,86\\,\\mathrm{s}^{-1}$)",
        fontweight="bold",
        pad=14,
    )
    ax2.set_xlabel("Passo de integração $h$ [$\\mathrm{ms}$]")
    ax2.set_ylabel("Fator de amplificação modal $|R(h\\lambda_1)|$ por passo")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(
        loc="upper right",
        fontsize=6.7,
        framealpha=0.95,
        borderpad=0.3,
        labelspacing=0.25,
    )

    fig.suptitle(
        "Limites de Estabilidade Absoluta e Explosão Numérica — Conectoma da Drosophila (PB, N = 120)",
        fontsize=12.4,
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


# =============================================================================
# 6. VISUALIZAÇÃO DE ALTA RESOLUÇÃO — FIGURA 5 (CUSTO COMPUTACIONAL E PRECISÃO, 300 DPI)
# =============================================================================


def plot_computational_cost(
    bench_rows: List[Dict[str, Any]],
    save_paths: Optional[Sequence[str | Path] | str | Path] = None,
    show: bool = False,
) -> List[Path]:
    """
    Gera a Figura 5 (300 DPI, qualidade de publicação em português):
      - Painel (a): Tempo de execução de CPU (ms) para integrar N = 120 até T = 1,0 s
                    em função do passo h (ms), comparando Euler Explícito e RK4 (restritos
                    a h < h_crit) contra Euler Implícito e Trapézio/Crank-Nicolson nos modos
                    com resolução linear completa a cada passo (np.linalg.solve, O(K N^3)) e
                    com pré-fatoração LU única (scipy.linalg.lu_factor, O(N^3 + K N^2)).
      - Painel (b): Diagrama Trabalho-Precisão (Work-Precision Diagram: Erro Global E_inf
                    vs. Tempo de CPU em ms, em escala log-log), destacando a fronteira de
                    eficiência de Pareto do Trapézio/Crank-Nicolson pré-fatorado via LU e a
                    capacidade dos métodos implícitos de operar com passos largos.
    """
    import matplotlib.pyplot as plt

    if save_paths is None:
        target_paths: List[Path] = [
            Path("results/figures/fig5_computational_cost_N120.png"),
            Path("report/fig5_computational_cost_N120.png"),
        ]
    elif isinstance(save_paths, (str, Path)):
        target_paths = [Path(save_paths)]
    else:
        target_paths = [Path(p) for p in save_paths]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.2,
            "axes.labelsize": 10.2,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.5, 6.5), gridspec_kw={"width_ratios": [1.10, 1.10]}
    )
    fig.subplots_adjust(wspace=0.25, top=0.81, bottom=0.13, left=0.06, right=0.97)

    h_ms_all = np.array([row["h_ms"] for row in bench_rows], dtype=np.float64)
    ie_solve_all = np.array([row["ie_solve_ms"] for row in bench_rows], dtype=np.float64)
    ie_lu_all = np.array([row["ie_lu_ms"] for row in bench_rows], dtype=np.float64)
    cn_solve_all = np.array([row["cn_solve_ms"] for row in bench_rows], dtype=np.float64)
    cn_lu_all = np.array([row["cn_lu_ms"] for row in bench_rows], dtype=np.float64)

    ee_mask = np.array([bool(row["ee_stable"]) for row in bench_rows])
    rk4_mask = np.array([bool(row["rk4_stable"]) for row in bench_rows])

    h_ms_ee = h_ms_all[ee_mask]
    ee_time_valid = np.array([row["ee_time_ms"] for row in bench_rows], dtype=np.float64)[ee_mask]

    h_ms_rk4 = h_ms_all[rk4_mask]
    rk4_time_valid = np.array([row["rk4_time_ms"] for row in bench_rows], dtype=np.float64)[rk4_mask]

    # =========================================================================
    # Painel (a): Tempo de CPU (ms) vs. Passo h (ms) — Escalabilidade LU vs Solve
    # =========================================================================
    # Sombreamento da zona proibida para o Euler Explícito (h > 0,537 ms)
    ax1.axvspan(0.5372, 12.5, color="#fff5f5", alpha=0.55, zorder=0)
    ax1.axvline(0.5372, color="#d62728", linestyle=":", linewidth=1.25, alpha=0.85, zorder=2)
    ax1.axvline(0.7482, color="#2ca02c", linestyle=":", linewidth=1.25, alpha=0.85, zorder=2)

    ax1.plot(
        h_ms_all,
        cn_solve_all,
        "--^",
        color="#a63603",
        linewidth=1.9,
        markersize=6.2,
        markerfacecolor="white",
        markeredgecolor="#a63603",
        markeredgewidth=1.4,
        label="Trapézio / CN sem cache (np.linalg.solve, $\\mathcal{O}(K N^3)$)",
        zorder=5,
    )
    ax1.plot(
        h_ms_all,
        ie_solve_all,
        "--s",
        color="#08519c",
        linewidth=1.8,
        markersize=5.8,
        markerfacecolor="white",
        markeredgecolor="#08519c",
        markeredgewidth=1.4,
        label="Euler Implícito sem cache (np.linalg.solve, $\\mathcal{O}(K N^3)$)",
        zorder=5,
    )
    ax1.plot(
        h_ms_all,
        cn_lu_all,
        "-^",
        color="#ff7f0e",
        linewidth=2.3,
        markersize=6.8,
        markerfacecolor="#ff7f0e",
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="Trapézio / CN pré-fatorado (lu_factor + lu_solve, $\\mathcal{O}(N^3 + K N^2)$)",
        zorder=7,
    )
    ax1.plot(
        h_ms_all,
        ie_lu_all,
        "-s",
        color="#1f77b4",
        linewidth=2.2,
        markersize=6.2,
        markerfacecolor="#1f77b4",
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="Euler Implícito pré-fatorado (lu_factor + lu_solve, $\\mathcal{O}(N^3 + K N^2)$)",
        zorder=7,
    )
    ax1.plot(
        h_ms_rk4,
        rk4_time_valid,
        "-D",
        color="#2ca02c",
        linewidth=2.1,
        markersize=6.2,
        markerfacecolor="#2ca02c",
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="RK4 Explícito (estável apenas para $h \\leq 0,748\\,\\mathrm{ms}$)",
        zorder=6,
    )
    ax1.plot(
        h_ms_ee,
        ee_time_valid,
        "-o",
        color="#d62728",
        linewidth=2.1,
        markersize=6.4,
        markerfacecolor="#d62728",
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="Euler Explícito (estável apenas para $h \\leq 0,537\\,\\mathrm{ms}$)",
        zorder=6,
    )

    # Anotação do Speedup da pré-fatoração LU em h = 0,25 ms (K = 4000)
    row_fino = bench_rows[0]
    row_largo = bench_rows[-1]

    ax1.annotate(
        f"Aceleração por Pré-Fatoração $LU$ ($K = {row_fino['n_steps_total']}$):\n"
        f"• Trapézio/CN: ${row_fino['cn_solve_ms']:.1f}\\,\\mathrm{{ms}} \\to {row_fino['cn_lu_ms']:.1f}\\,\\mathrm{{ms}}$ "
        f"($\\mathbf{{{row_fino['cn_speedup']:.1f}\\times}}$)\n"
        f"• Euler Impl.: ${row_fino['ie_solve_ms']:.1f}\\,\\mathrm{{ms}} \\to {row_fino['ie_lu_ms']:.1f}\\,\\mathrm{{ms}}$ "
        f"($\\mathbf{{{row_fino['ie_speedup']:.1f}\\times}}$)".replace(".", ","),
        xy=(row_fino["h_ms"], row_fino["cn_lu_ms"]),
        xytext=(1.05, row_fino["cn_solve_ms"] * 0.62),
        fontsize=7.2,
        fontweight="bold",
        color="#7f2704",
        arrowprops=dict(arrowstyle="->", color="#7f2704", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#fff7bc", edgecolor="#d95f0e", alpha=0.95),
        zorder=9,
    )

    # Anotação do ganho de passo largo implícito posicionada acima das curvas tracejadas à direita
    row_ee_max_stable = bench_rows[1]  # h = 0,50 ms
    gain_coarse_vs_rk4 = row_ee_max_stable["rk4_time_ms"] / row_largo["cn_lu_ms"]
    ax1.annotate(
        f"Passo largo implícito ($h = 10\\,\\mathrm{{ms}}$, $K = 100$):\n"
        f"CN ($LU$) executa em $\\mathbf{{{row_largo['cn_lu_ms']:.2f}\\,\\mathrm{{ms}}}}$\n"
        f"(${gain_coarse_vs_rk4:.1f}\\times$ mais rápido que RK4 em $h = 0,50\\,\\mathrm{{ms}}$)".replace(".", ","),
        xy=(row_largo["h_ms"], row_largo["cn_lu_ms"]),
        xytext=(2.35, 225.0),
        fontsize=7.1,
        fontweight="bold",
        color="#08519c",
        arrowprops=dict(arrowstyle="->", color="#08519c", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#f0f8ff", edgecolor="#1f77b4", alpha=0.95),
        zorder=9,
    )

    ax1.text(
        0.51,
        row_fino["ie_solve_ms"] * 1.05,
        "$h_{\\mathrm{crit,EE}}$",
        fontsize=7.3,
        fontweight="bold",
        color="#990000",
        ha="right",
    )
    ax1.text(
        0.78,
        row_fino["ie_solve_ms"] * 1.05,
        "$h_{\\mathrm{crit,RK4}}$",
        fontsize=7.3,
        fontweight="bold",
        color="#005a32",
        ha="left",
    )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.20, 12.5)
    ax1.set_ylim(min(ie_lu_all) * 0.14, max(ie_solve_all) * 2.1)
    ax1.set_title(
        "(a) Custo de CPU em $T = 1,0\\,\\mathrm{s}$ ($N = 120$): Pré-Fatoração $LU$ vs. solve",
        fontweight="bold",
        pad=14,
    )
    ax1.set_xlabel("Passo de integração $h$ [$\\mathrm{ms}$] (escala log)")
    ax1.set_ylabel("Tempo de execução de CPU para $T = 1,0\\,\\mathrm{s}$ [$\\mathrm{ms}$] (escala log)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.45)
    ax1.legend(
        loc="lower left",
        fontsize=6.6,
        framealpha=0.95,
        borderpad=0.3,
        labelspacing=0.24,
    )

    # =========================================================================
    # Painel (b): Diagrama Trabalho-Precisão (Erro Global E_inf vs. Tempo de CPU)
    # =========================================================================
    ie_err_trans = np.array([row["ie_err_trans_inf"] for row in bench_rows], dtype=np.float64)
    cn_err_trans = np.array([row["cn_err_trans_inf"] for row in bench_rows], dtype=np.float64)
    ee_err_trans = np.array([row["ee_err_trans_inf"] for row in bench_rows], dtype=np.float64)[ee_mask]
    rk4_err_trans = np.array([row["rk4_err_trans_inf"] for row in bench_rows], dtype=np.float64)[rk4_mask]

    ax2.plot(
        cn_solve_all,
        cn_err_trans,
        "--^",
        color="#a63603",
        linewidth=1.8,
        markersize=6.0,
        markerfacecolor="white",
        markeredgecolor="#a63603",
        markeredgewidth=1.4,
        label="Trapézio / CN sem cache (solve, $\\mathcal{O}(K N^3)$)",
        zorder=4,
    )
    ax2.plot(
        ie_solve_all,
        ie_err_trans,
        "--s",
        color="#08519c",
        linewidth=1.8,
        markersize=5.6,
        markerfacecolor="white",
        markeredgecolor="#08519c",
        markeredgewidth=1.4,
        label="Euler Implícito sem cache (solve, $\\mathcal{O}(K N^3)$)",
        zorder=4,
    )
    ax2.plot(
        cn_lu_all,
        cn_err_trans,
        "-^",
        color="#ff7f0e",
        linewidth=2.3,
        markersize=6.8,
        markerfacecolor="#ff7f0e",
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="Trapézio / CN pré-fatorado ($LU$, $\\mathcal{O}(h^2)$, $A$-estável)",
        zorder=7,
    )
    ax2.plot(
        ie_lu_all,
        ie_err_trans,
        "-s",
        color="#1f77b4",
        linewidth=2.2,
        markersize=6.2,
        markerfacecolor="#1f77b4",
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="Euler Implícito pré-fatorado ($LU$, $\\mathcal{O}(h^1)$, $L$-estável)",
        zorder=7,
    )
    ax2.plot(
        rk4_time_valid,
        rk4_err_trans,
        "-D",
        color="#2ca02c",
        linewidth=2.1,
        markersize=6.2,
        markerfacecolor="#2ca02c",
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="RK4 Explícito ($\\mathcal{O}(h^4)$, restrito a $h \\leq 0,60\\,\\mathrm{ms}$)",
        zorder=6,
    )
    ax2.plot(
        ee_time_valid,
        ee_err_trans,
        "-o",
        color="#d62728",
        linewidth=2.1,
        markersize=6.4,
        markerfacecolor="#d62728",
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="Euler Explícito ($\\mathcal{O}(h^1)$, restrito a $h \\leq 0,50\\,\\mathrm{ms}$)",
        zorder=6,
    )

    # Rótulos de passo h nos pontos extremos das curvas com cache LU
    ax2.annotate(
        f"Trapézio/CN ($LU$, $h = 0,25\\,\\mathrm{{ms}}$)\n"
        f"$E_\\infty = {row_fino['cn_err_trans_inf']:.2e}$, $t = {row_fino['cn_lu_ms']:.1f}\\,\\mathrm{{ms}}$".replace(".", ","),
        xy=(row_fino["cn_lu_ms"], row_fino["cn_err_trans_inf"]),
        xytext=(row_fino["cn_lu_ms"] * 1.15, row_fino["cn_err_trans_inf"] * 0.14),
        fontsize=7.2,
        fontweight="bold",
        color="#a63603",
        arrowprops=dict(arrowstyle="->", color="#a63603", lw=1.15),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff5eb", edgecolor="#ff7f0e", alpha=0.94),
        zorder=9,
    )

    ax2.annotate(
        f"RK4 ($h = 0,25\\,\\mathrm{{ms}}$): alta precisão\n"
        f"($E_\\infty = {row_fino['rk4_err_trans_inf']:.2e}$), mas explode\n"
        f"se $h > 0,748\\,\\mathrm{{ms}}$ ($|R|>1$)".replace(".", ","),
        xy=(row_fino["rk4_time_ms"], row_fino["rk4_err_trans_inf"]),
        xytext=(row_fino["rk4_time_ms"] * 1.45, row_fino["rk4_err_trans_inf"] * 0.85),
        fontsize=7.1,
        fontweight="bold",
        color="#005a32",
        arrowprops=dict(arrowstyle="->", color="#005a32", lw=1.15),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f7fcf5", edgecolor="#2ca02c", alpha=0.94),
        zorder=9,
    )

    # Anotação do cruzamento A-estável vs L-estável em passos muito largos (h >= 5,0 ms) no transiente
    row_5ms = [r for r in bench_rows if abs(r["h_ms"] - 5.0) < 1e-6][0]
    ax2.annotate(
        f"Em $h \\geq 5,0\\,\\mathrm{{ms}}$ ($t_{{\\mathrm{{trans}}}} = 10\\,\\mathrm{{ms}}$):\n"
        f"Euler Impl. ($L$-estável, $E_\\infty = {row_5ms['ie_err_trans_inf']:.3f}$)\n"
        f"supera CN ($A$-estável, $R_{{\\mathrm{{CN}}}} = -0,806$)".replace(".", ","),
        xy=(row_5ms["ie_lu_ms"], row_5ms["ie_err_trans_inf"]),
        xytext=(2.6, 8.0e-5),
        fontsize=7.1,
        fontweight="bold",
        color="#08306b",
        arrowprops=dict(arrowstyle="->", color="#08306b", lw=1.15),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f0f8ff", edgecolor="#1f77b4", alpha=0.94),
        zorder=9,
    )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(min(ie_lu_all) * 0.42, max(ie_solve_all) * 2.1)
    ax2.set_ylim(min(rk4_err_trans) * 0.10, 1.5e0)
    ax2.set_title(
        "(b) Diagrama Trabalho-Precisão: Erro Transiente $E_\\infty$ vs. Tempo de CPU",
        fontweight="bold",
        pad=14,
    )
    ax2.set_xlabel("Tempo total de CPU para $T = 1,0\\,\\mathrm{s}$ [$\\mathrm{ms}$] (escala log)")
    ax2.set_ylabel("Erro absoluto máximo no transiente $E_\\infty(t_{\\mathrm{trans}} = 10\\,\\mathrm{ms})$ (escala log)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.45)
    ax2.legend(
        loc="lower left",
        fontsize=6.6,
        framealpha=0.95,
        borderpad=0.3,
        labelspacing=0.24,
    )

    fig.suptitle(
        "Custo Computacional, Speedup por Pré-Fatoração LU e Diagrama Trabalho-Precisão — Drosophila (PB, N = 120)",
        fontsize=12.2,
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
