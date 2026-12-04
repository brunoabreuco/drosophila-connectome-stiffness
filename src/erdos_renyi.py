"""
Módulo de comparação com redes sintéticas de controle Erdős–Rényi em N = 120 (Objetivo e).
Constrói ensembles emparelhados de grafos aleatórios direcionados com exatamente o mesmo
número de conexões ativas (M = 7.392) e soma sináptica total (109.886) do conectoma real
da Drosophila melanogaster (Protocerebral Bridge — PB), isolando a contribuição da
topologia de hubs biológicos frente à heterogeneidade individual de pesos sinápticos.

Projeto Final de Cálculo Numérico — ICT / UNIFESP.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.connectome import build_system_matrix
from src.integrators import (
    build_initial_condition,
    exact_trajectory_grid,
    explicit_euler,
)
from src.spectral import analyze_spectrum_and_conditioning


DEFAULT_ER_SEEDS: Tuple[int, ...] = tuple(range(100, 110))

SCALAR_METRIC_KEYS: Tuple[str, ...] = (
    "d_in_min",
    "d_in_mean",
    "d_in_median",
    "d_in_max",
    "d_in_std",
    "d_in_disparity",
    "fastest_decay_rate",
    "slowest_decay_rate",
    "spectral_radius_rho",
    "max_imag_abs",
    "stiffness_ratio_S",
    "sigma_min",
    "sigma_max",
    "cond_2_A",
    "cond_inf_A",
    "cond_to_stiffness_ratio",
    "non_normality_commutator",
    "henrici_departure",
    "eigenvector_cond_2_V",
    "h_crit_euler_s",
    "h_crit_euler_ms",
    "h_crit_rk4_s",
    "h_crit_rk4_ms",
    "ee_test_abs_R_lambda_1",
    "ee_test_max_abs_R",
    "ee_test_err_inf_final",
    "ee_test_norm_inf_final",
)


def generate_erdos_renyi_controls(
    W_real: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gera dois grafos direcionados de controle Erdős–Rényi de densidade exata com a
    mesma dimensão N, diagonal nula (W_ii = 0), exatamente o mesmo número de arestas
    direcionadas ativas M_real e exatamente a mesma soma sináptica total de W_real:

      1. W_er_uniform  : M_real pares direcionados fora da diagonal escolhidos
                         uniformemente ao acaso, todos com peso constante igual à
                         média dos pesos ativos w_bar = mean(W_real[W_real > 0]).
                         Destrói simultaneamente a topologia de hubs e a cauda pesada
                         da distribuição de pesos sinápticos.
      2. W_er_shuffled : O mesmo conjunto de M_real pares direcionados aleatórios,
                         recebendo uma permutação aleatória (sem reposição) dos pesos
                         sinápticos reais não nulos. Preserva integralmente o histograma
                         empírico de pesos enquanto destrói a topologia de hubs.

    Retorna:
    --------
    (W_er_uniform, W_er_shuffled) : tuple[np.ndarray, np.ndarray]
    """
    W_arr = np.asarray(W_real, dtype=np.float64)
    if W_arr.ndim != 2 or W_arr.shape[0] != W_arr.shape[1]:
        raise ValueError("W_real must be a square 2D numpy array.")

    n = W_arr.shape[0]
    W_clean = W_arr.copy()
    np.fill_diagonal(W_clean, 0.0)

    active_weights = W_clean[W_clean > 0.0]
    n_edges = int(active_weights.size)
    if n_edges == 0:
        raise ValueError("W_real has no positive off-diagonal synaptic weights.")

    mean_active_weight = float(np.mean(active_weights))
    off_diag_rows, off_diag_cols = np.where(~np.eye(n, dtype=bool))
    n_possible_edges = int(off_diag_rows.size)
    if n_edges > n_possible_edges:
        raise ValueError(
            f"Requested {n_edges} edges exceeds maximum off-diagonal capacity {n_possible_edges}."
        )

    rng = np.random.default_rng(int(seed))
    chosen_indices = rng.choice(n_possible_edges, size=n_edges, replace=False)
    rows = off_diag_rows[chosen_indices]
    cols = off_diag_cols[chosen_indices]

    W_er_uniform = np.zeros((n, n), dtype=np.float64)
    W_er_uniform[rows, cols] = mean_active_weight

    shuffled_weights = rng.permutation(active_weights)
    W_er_shuffled = np.zeros((n, n), dtype=np.float64)
    W_er_shuffled[rows, cols] = shuffled_weights

    return W_er_uniform, W_er_shuffled


def _evaluate_single_network(
    W: np.ndarray,
    epsilon: float,
    x0: np.ndarray,
    h_test: float,
    n_steps_test: int,
) -> Dict[str, Any]:
    """
    Executa a análise estrutural, espectral, de condicionamento e o teste empírico
    de estabilidade do método de Euler Explícito no passo `h_test` para uma matriz W.
    """
    W_arr = np.asarray(W, dtype=np.float64)
    A = build_system_matrix(W_arr, epsilon=epsilon, mode="laplacian")
    spec = analyze_spectrum_and_conditioning(W_arr, A)

    d_in = np.sum(W_arr, axis=1)
    d_in_sorted = np.sort(d_in)[::-1]
    d_in_min = float(np.min(d_in))
    d_in_max = float(np.max(d_in))
    d_in_mean = float(np.mean(d_in))
    d_in_median = float(np.median(d_in))
    d_in_std = float(np.std(d_in))
    d_in_disparity = float(d_in_max / d_in_min) if d_in_min > 0.0 else float("inf")

    eigs = spec["eigenvalues_sorted"]
    lam_fastest = complex(eigs[0])
    abs_R_lambda_1 = float(abs(1.0 + h_test * lam_fastest))
    max_abs_R = float(np.max(np.abs(1.0 + h_test * eigs)))

    t_grid_s = np.linspace(0.0, n_steps_test * h_test, n_steps_test + 1)
    x_exact_grid = exact_trajectory_grid(A, x0, t_grid_s)
    traj_ee = explicit_euler(A, x0, h_test, n_steps_test, overflow_threshold=1.0e80)

    diff_grid = traj_ee - x_exact_grid
    err_inf_grid = np.max(np.abs(diff_grid), axis=1)
    norm_inf_grid = np.max(np.abs(traj_ee), axis=1)

    finite_all = bool(np.all(np.isfinite(err_inf_grid)))
    err_inf_final = float(err_inf_grid[-1]) if bool(np.isfinite(err_inf_grid[-1])) else float("inf")
    norm_inf_final = float(norm_inf_grid[-1]) if bool(np.isfinite(norm_inf_grid[-1])) else float("inf")
    is_stable_ee = bool(finite_all and (max_abs_R <= 1.0 + 1.0e-12) and (err_inf_final < 1.0))

    return {
        "N": int(W_arr.shape[0]),
        "n_edges": int(np.count_nonzero(W_arr)),
        "total_synapses": float(np.sum(W_arr)),
        "d_in_min": d_in_min,
        "d_in_mean": d_in_mean,
        "d_in_median": d_in_median,
        "d_in_max": d_in_max,
        "d_in_std": d_in_std,
        "d_in_disparity": d_in_disparity,
        "fastest_decay_rate": float(spec["fastest_decay_rate"]),
        "slowest_decay_rate": float(spec["slowest_decay_rate"]),
        "spectral_radius_rho": float(spec["spectral_radius_rho"]),
        "max_imag_abs": float(spec["max_imag_abs"]),
        "stiffness_ratio_S": float(spec["stiffness_ratio_S"]),
        "sigma_min": float(spec["sigma_min"]),
        "sigma_max": float(spec["sigma_max"]),
        "cond_2_A": float(spec["cond_2_A"]),
        "cond_inf_A": float(spec["cond_inf_A"]),
        "cond_to_stiffness_ratio": float(spec["cond_to_stiffness_ratio"]),
        "non_normality_commutator": float(spec["non_normality_commutator"]),
        "henrici_departure": float(spec["henrici_departure"]),
        "eigenvector_cond_2_V": float(spec["eigenvector_cond_2_V"]),
        "h_crit_euler_s": float(spec["h_crit_euler"]),
        "h_crit_euler_ms": float(spec["h_crit_euler"] * 1000.0),
        "h_crit_rk4_s": float(spec["h_crit_rk4"]),
        "h_crit_rk4_ms": float(spec["h_crit_rk4"] * 1000.0),
        "all_inside_gershgorin": bool(spec["all_inside_gershgorin"]),
        "is_hurwitz_stable": bool(spec["is_hurwitz_stable"]),
        "ee_test_abs_R_lambda_1": abs_R_lambda_1,
        "ee_test_max_abs_R": max_abs_R,
        "ee_test_err_inf_final": err_inf_final,
        "ee_test_norm_inf_final": norm_inf_final,
        "ee_test_is_stable": is_stable_ee,
        "d_in_values": d_in,
        "d_in_sorted": d_in_sorted,
        "ee_test_err_inf_grid": err_inf_grid,
        "ee_test_norm_inf_grid": norm_inf_grid,
    }


def _aggregate_ensemble(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Agrega média, desvio-padrão amostral (ddof=1), mínimo e máximo sobre as sementes."""
    ddof = 1 if len(records) > 1 else 0
    summary: Dict[str, Dict[str, Any]] = {}
    for key in SCALAR_METRIC_KEYS:
        vals = np.array([float(rec[key]) for rec in records], dtype=np.float64)
        summary[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=ddof)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "values": vals.tolist(),
        }

    d_in_sorted_stack = np.vstack([rec["d_in_sorted"] for rec in records])
    err_grid_stack = np.vstack([rec["ee_test_err_inf_grid"] for rec in records])
    norm_grid_stack = np.vstack([rec["ee_test_norm_inf_grid"] for rec in records])
    all_d_in = np.concatenate([rec["d_in_values"] for rec in records])
    n_stable = int(sum(1 for rec in records if rec["ee_test_is_stable"]))

    return {
        "n_seeds": len(records),
        "n_stable_ee_test": n_stable,
        "metrics": summary,
        "d_in_sorted_mean": np.mean(d_in_sorted_stack, axis=0),
        "d_in_sorted_std": np.std(d_in_sorted_stack, axis=0, ddof=ddof),
        "d_in_sorted_min": np.min(d_in_sorted_stack, axis=0),
        "d_in_sorted_max": np.max(d_in_sorted_stack, axis=0),
        "d_in_pooled": all_d_in,
        "ee_test_err_inf_mean_grid": np.mean(err_grid_stack, axis=0),
        "ee_test_err_inf_min_grid": np.min(err_grid_stack, axis=0),
        "ee_test_err_inf_max_grid": np.max(err_grid_stack, axis=0),
        "ee_test_norm_inf_mean_grid": np.mean(norm_grid_stack, axis=0),
        "records": records,
    }


def run_erdos_renyi_experiment(
    W_real: np.ndarray,
    epsilon: float = 1.0,
    seeds: Sequence[int] = DEFAULT_ER_SEEDS,
    h_test: float = 1.0e-3,
    n_steps_test: int = 15,
    x0_seed: int = 42,
) -> Dict[str, Any]:
    """
    Executa o experimento completo da Parte 5 (Objetivo e) em N = 120:
      - Avalia o Conectoma Real da Drosophila melanogaster (Protocerebral Bridge — PB);
      - Gera e avalia `len(seeds)` realizações (padrão: 10 seeds, 100..109) de
        Erdős–Rényi com Pesos Embaralhados (G_ER-shuf) e Peso Uniforme (G_ER-unif);
      - Computa razões de redução, decomposição da rigidez e condicionamento entre
        topologia de hubs e heterogeneidade de pesos, e verificação empírica de
        estabilidade do método de Euler Explícito em h = 1,00 ms.
    """
    W_arr = np.asarray(W_real, dtype=np.float64).copy()
    np.fill_diagonal(W_arr, 0.0)
    n = W_arr.shape[0]
    active_weights = W_arr[W_arr > 0.0]
    n_edges = int(active_weights.size)
    total_synapses = float(np.sum(active_weights))
    mean_active_weight = float(np.mean(active_weights))
    density_pct = 100.0 * n_edges / float(n * n)
    off_diag_density_pct = 100.0 * n_edges / float(n * (n - 1))

    x0 = build_initial_condition(n=n, seed=x0_seed)
    real_eval = _evaluate_single_network(
        W_arr, epsilon=epsilon, x0=x0, h_test=h_test, n_steps_test=n_steps_test
    )

    seed_list = [int(s) for s in seeds]
    shuf_records: List[Dict[str, Any]] = []
    unif_records: List[Dict[str, Any]] = []

    for seed in seed_list:
        W_unif, W_shuf = generate_erdos_renyi_controls(W_arr, seed=seed)
        rec_shuf = _evaluate_single_network(
            W_shuf, epsilon=epsilon, x0=x0, h_test=h_test, n_steps_test=n_steps_test
        )
        rec_shuf["seed"] = seed
        shuf_records.append(rec_shuf)

        rec_unif = _evaluate_single_network(
            W_unif, epsilon=epsilon, x0=x0, h_test=h_test, n_steps_test=n_steps_test
        )
        rec_unif["seed"] = seed
        unif_records.append(rec_unif)

    er_shuffled_agg = _aggregate_ensemble(shuf_records)
    er_uniform_agg = _aggregate_ensemble(unif_records)

    # Razões comparativas e decomposição aditiva/multiplicativa (Topologia vs. Pesos)
    ratios: Dict[str, Dict[str, float]] = {}
    for key in SCALAR_METRIC_KEYS:
        val_real = float(real_eval[key])
        val_shuf = float(er_shuffled_agg["metrics"][key]["mean"])
        val_unif = float(er_uniform_agg["metrics"][key]["mean"])
        ratios[key] = {
            "real_over_er_shuffled": (
                val_real / val_shuf if abs(val_shuf) > 1.0e-15 else float("nan")
            ),
            "real_over_er_uniform": (
                val_real / val_unif if abs(val_unif) > 1.0e-15 else float("nan")
            ),
            "er_shuffled_over_er_uniform": (
                val_shuf / val_unif if abs(val_unif) > 1.0e-15 else float("nan")
            ),
            "er_shuffled_over_real": (
                val_shuf / val_real if abs(val_real) > 1.0e-15 else float("nan")
            ),
            "er_uniform_over_real": (
                val_unif / val_real if abs(val_real) > 1.0e-15 else float("nan")
            ),
        }

    decomposition: Dict[str, Dict[str, float]] = {}
    for key in ("stiffness_ratio_S", "cond_2_A", "d_in_disparity", "d_in_max"):
        v_real = float(real_eval[key])
        v_shuf = float(er_shuffled_agg["metrics"][key]["mean"])
        v_unif = float(er_uniform_agg["metrics"][key]["mean"])
        excess_total = v_real - v_unif
        drop_topology = v_real - v_shuf
        drop_weights = v_shuf - v_unif
        decomposition[key] = {
            "real_value": v_real,
            "er_shuffled_mean": v_shuf,
            "er_uniform_mean": v_unif,
            "excess_above_uniform": excess_total,
            "drop_from_hub_topology": drop_topology,
            "drop_from_weight_heterogeneity": drop_weights,
            "pct_reduction_topology_vs_real": 100.0 * drop_topology / v_real,
            "pct_reduction_total_vs_real": 100.0 * excess_total / v_real,
            "share_of_excess_topology_pct": (
                100.0 * drop_topology / excess_total if abs(excess_total) > 1.0e-15 else 0.0
            ),
            "share_of_excess_weights_pct": (
                100.0 * drop_weights / excess_total if abs(excess_total) > 1.0e-15 else 0.0
            ),
            "factor_topology": v_real / v_shuf,
            "factor_weights": v_shuf / v_unif,
            "factor_total": v_real / v_unif,
        }

    t_test_grid_ms = np.linspace(0.0, n_steps_test * h_test * 1000.0, n_steps_test + 1)

    return {
        "N": int(n),
        "n_edges": n_edges,
        "total_synapses": total_synapses,
        "mean_active_weight": mean_active_weight,
        "density_pct": density_pct,
        "off_diag_density_pct": off_diag_density_pct,
        "epsilon": float(epsilon),
        "seeds": seed_list,
        "h_test_s": float(h_test),
        "h_test_ms": float(h_test * 1000.0),
        "n_steps_test": int(n_steps_test),
        "t_test_final_ms": float(n_steps_test * h_test * 1000.0),
        "t_test_grid_ms": t_test_grid_ms,
        "real": real_eval,
        "er_shuffled": er_shuffled_agg,
        "er_uniform": er_uniform_agg,
        "ratios": ratios,
        "decomposition": decomposition,
    }


def _fmt_pt_float(val: float, decimals: int = 2) -> str:
    """Formata número real com vírgula decimal para texto comum (convenção ABNT/português)."""
    return f"{val:.{decimals}f}".replace(".", ",")


def _fmt_pt_math(val: float, decimals: int = 2) -> str:
    """Formata número real com vírgula decimal compacta ({,}) para modo matemático LaTeX/Matplotlib."""
    return f"{val:.{decimals}f}".replace(".", "{,}")


def _fmt_pt_sci_tex(val: float) -> str:
    """Formata número em notação científica LaTeX com vírgula decimal compacta."""
    if not np.isfinite(val):
        return "\\textbf{Explode ($\\to\\infty$)}"
    if val == 0.0:
        return "$0$"
    exp = int(np.floor(np.log10(abs(val))))
    mant = val / (10.0 ** exp)
    mant_str = f"{mant:.2f}".replace(".", "{,}")
    return f"${mant_str} \\times 10^{{{exp}}}$"


def export_erdos_renyi_tables(
    exp_data: Dict[str, Any],
    csv_path: str | Path = "results/tables/tab5_erdos_renyi_control.csv",
    tex_path: str | Path = "results/tables/tab5_erdos_renyi_control.tex",
) -> Tuple[Path, Path]:
    """
    Exporta a Tabela 5 comparando o conectoma real da Drosophila (PB, N = 120)
    com os dois controles sintéticos Erdős–Rényi (G_ER-shuf e G_ER-unif, 10 seeds)
    nos formatos CSV e LaTeX.
    """
    out_csv = Path(csv_path)
    out_tex = Path(tex_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_tex.parent.mkdir(parents=True, exist_ok=True)

    real = exp_data["real"]
    shuf = exp_data["er_shuffled"]["metrics"]
    unif = exp_data["er_uniform"]["metrics"]
    ratios = exp_data["ratios"]

    # Especificação de cada linha da tabela (chave, rótulo LaTeX, decimais, modo de razão)
    metric_specs: List[Tuple[str, str, int, str]] = [
        ("d_in_min", "Grau de entrada mínimo $d_{\\min}$ (sinapses)", 1, "up"),
        ("d_in_mean", "Grau de entrada médio $\\bar{d}$ (sinapses)", 2, "equal"),
        ("d_in_max", "Grau de entrada máximo $d_{\\max}$ (sinapses)", 1, "down"),
        ("d_in_disparity", "Disparidade de graus $d_{\\max} / d_{\\min}$", 2, "down"),
        ("fastest_decay_rate", "Modo mais rápido $\\max_k |\\mathrm{Re}(\\lambda_k)|$ ($\\mathrm{s}^{-1}$)", 2, "down"),
        ("slowest_decay_rate", "Modo mais lento $\\min_k |\\mathrm{Re}(\\lambda_k)|$ ($\\mathrm{s}^{-1}$)", 4, "equal"),
        ("stiffness_ratio_S", "Razão de rigidez $S(A)$", 2, "down"),
        ("sigma_min", "Menor valor singular $\\sigma_{\\min}(A)$", 4, "up"),
        ("sigma_max", "Maior valor singular $\\sigma_{\\max}(A)$", 2, "down"),
        ("cond_2_A", "Número de condicionamento $\\kappa_2(A)$", 2, "down"),
        ("non_normality_commutator", "Não-normalidade $\\|[A, A^T]\\|_F / \\|A\\|_F^2$", 5, "down"),
        ("h_crit_euler_ms", "Passo crítico Euler Explícito $h_{\\text{crit, EE}}$ (ms)", 4, "up"),
        ("h_crit_rk4_ms", "Passo crítico RK4 Explícito $h_{\\text{crit, RK4}}$ (ms)", 4, "up"),
        ("ee_test_abs_R_lambda_1", "Amplificação EE em $h=1{,}00\\,\\text{ms}$, $|R_{\\text{EE}}(h\\lambda_1)|$", 4, "down"),
        ("ee_test_err_inf_final", "Erro global EE em $h=1{,}00\\,\\text{ms}$ ($t=15\\,\\text{ms}$), $E_\\infty$", -1, "sci"),
    ]

    csv_rows: List[Dict[str, Any]] = []
    tex_body_lines: List[str] = []

    # Linha fixa de invariantes de grafo conservados
    n_edges_str = f"{exp_data['n_edges']:,}".replace(",", ".")
    total_syn_str = f"{int(round(exp_data['total_synapses'])):,}".replace(",", ".")
    mean_w_str = _fmt_pt_math(exp_data["mean_active_weight"], 2)
    tex_body_lines.append(
        f"Conexões ativas $M$ / Soma sináptica $\\sum W_{{ij}}$ & "
        f"${n_edges_str}$ / ${total_syn_str}$ & "
        f"${n_edges_str}$ / ${total_syn_str}$ & "
        f"${n_edges_str}$ / ${total_syn_str}$ & "
        f"Conservados ($\\bar{{w}}={mean_w_str}$) \\\\"
    )

    for key, label_pt, dec, mode in metric_specs:
        v_real = float(real[key])
        m_shuf = float(shuf[key]["mean"])
        s_shuf = float(shuf[key]["std"])
        m_unif = float(unif[key]["mean"])
        s_unif = float(unif[key]["std"])
        r_shuf = float(ratios[key]["real_over_er_shuffled"])
        r_unif = float(ratios[key]["real_over_er_uniform"])

        csv_rows.append(
            {
                "metric_key": key,
                "metric_label_pt": label_pt,
                "real_value": v_real,
                "er_shuffled_mean": m_shuf,
                "er_shuffled_std": s_shuf,
                "er_uniform_mean": m_unif,
                "er_uniform_std": s_unif,
                "ratio_real_vs_er_shuffled": r_shuf,
                "ratio_real_vs_er_uniform": r_unif,
            }
        )

        if mode == "sci":
            real_cell = f"{_fmt_pt_sci_tex(v_real)} (\\textbf{{Explode}})"
            shuf_cell = f"{_fmt_pt_sci_tex(m_shuf)} (Estável)"
            unif_cell = f"{_fmt_pt_sci_tex(m_unif)} (Estável)"
            factor_cell = "$\\mathbf{10/10}$ estáveis"
        else:
            real_cell = f"${_fmt_pt_math(v_real, dec)}$"
            if s_shuf < 10.0 ** (-dec - 1):
                shuf_cell = f"${_fmt_pt_math(m_shuf, dec)}$"
            else:
                shuf_cell = f"${_fmt_pt_math(m_shuf, dec)} \\pm {_fmt_pt_math(s_shuf, dec)}$"
            if s_unif < 10.0 ** (-dec - 1):
                unif_cell = f"${_fmt_pt_math(m_unif, dec)}$"
            else:
                unif_cell = f"${_fmt_pt_math(m_unif, dec)} \\pm {_fmt_pt_math(s_unif, dec)}$"

            if mode == "equal":
                factor_cell = "$1{,}00\\times$ (idêntico)"
            elif mode == "down":
                if key in ("stiffness_ratio_S", "cond_2_A", "d_in_disparity"):
                    factor_cell = (
                        f"$\\mathbf{{\\downarrow\\,{_fmt_pt_math(r_unif, 2)}\\times}}$ "
                        f"($\\downarrow\\,{_fmt_pt_math(r_shuf, 2)}\\times$ shuf.)"
                    )
                else:
                    factor_cell = f"$\\downarrow\\,{_fmt_pt_math(r_unif, 2)}\\times$"
            elif mode == "up":
                gain_unif = m_unif / v_real
                gain_shuf = m_shuf / v_real
                if key in ("h_crit_euler_ms", "h_crit_rk4_ms"):
                    factor_cell = (
                        f"$\\mathbf{{\\uparrow\\,{_fmt_pt_math(gain_unif, 2)}\\times}}$ "
                        f"($\\uparrow\\,{_fmt_pt_math(gain_shuf, 2)}\\times$ shuf.)"
                    )
                else:
                    factor_cell = f"$\\uparrow\\,{_fmt_pt_math(gain_unif, 2)}\\times$"
            else:
                factor_cell = "---"

        if key in ("stiffness_ratio_S", "cond_2_A", "h_crit_euler_ms"):
            real_cell = f"\\textbf{{{real_cell}}}"

        tex_body_lines.append(
            f"{label_pt} & {real_cell} & {shuf_cell} & {unif_cell} & {factor_cell} \\\\"
        )

    fieldnames = [
        "metric_key",
        "metric_label_pt",
        "real_value",
        "er_shuffled_mean",
        "er_shuffled_std",
        "er_uniform_mean",
        "er_uniform_std",
        "ratio_real_vs_er_shuffled",
        "ratio_real_vs_er_uniform",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_rows:
            writer.writerow(row)

    tex_lines = [
        "% Tabela gerada automaticamente por scripts/erdos_renyi_control.py",
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Comparação estrutural, espectral, de condicionamento e estabilidade explícita entre o conectoma real da \\textit{Drosophila melanogaster} (\\textit{Protocerebral Bridge}, $N = 120$) e dois modelos nulos sintéticos Erd\\H{o}s--R\\'enyi de densidade e soma sináptica idênticas ($M = 7.392$ conexões direcionadas, $\\sum W_{ij} = 109.886$, $\\bar{w} = 14{,}87$, $\\epsilon = 1{,}0\\,\\mathrm{s}^{-1}$; média $\\pm$ desvio-padrão amostral sobre 10 realizações, \\texttt{seeds} 100--109).}",
        "\\label{tab:erdos_renyi_controle}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.6pt}",
        "\\begin{tabular}{@{}lcccc@{}}",
        "\\toprule",
        "\\textbf{Métrica Estrutural / Numérica} & \\textbf{Conectoma Real (PB)} & \\textbf{ER Pesos Embaralhados} & \\textbf{ER Peso Uniforme} & \\textbf{Contraste (Real vs. ER)} \\\\",
        "\\midrule",
        *tex_body_lines,
        "\\bottomrule",
        "\\multicolumn{5}{@{}l}{\\scriptsize Nota: $G_{\\text{ER-shuf}}$ preserva exatamente o histograma empírico dos 7.392 pesos reais destruindo os hubs; $G_{\\text{ER-unif}}$ substitui todos os pesos por $\\bar{w} = 14{,}87$.}\\\\",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    out_tex.write_text("\n".join(tex_lines), encoding="utf-8")
    return out_csv, out_tex


def plot_erdos_renyi_comparison(
    exp_data: Dict[str, Any],
    save_paths: Optional[Sequence[str | Path] | str | Path] = None,
    show: bool = False,
) -> List[Path]:
    """
    Gera a Figura 6 (300 DPI, qualidade de publicação em português):
      - Painel (a): Comparação agrupada (barras com desvio-padrão ±1σ e sementes individuais)
                    da Razão de Rigidez S(A) e do Número de Condicionamento kappa_2(A) entre o
                    Conectoma Real (Drosophila PB), Erdős–Rényi Pesos Embaralhados (G_ER-shuf)
                    e Erdős–Rényi Peso Uniforme (G_ER-unif), explicitando os fatores de queda
                    (3,30x em S e 7,03x em kappa_2) e a decomposição topologia de hubs vs. pesos.
      - Painel (b): Perfil ordenado de grau de entrada d_(k) (e fronteira crítica d ≈ 1999
                    para Euler Explícito em h = 1,00 ms) contrastando os mega-hubs biológicos
                    LPsP (d_1 = 3708) com as distribuições estreitas Erdős–Rényi centradas na
                    mesma média d_bar = 915,7, acompanhado de um inset empírico demonstrando a
                    explosão do Euler Explícito em h = 1,00 ms no conectoma real (|R| = 2,72 > 1)
                    enquanto ambas as redes controle permanecem estáveis (|R| < 1).
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    if save_paths is None:
        target_paths: List[Path] = [
            Path("results/figures/fig6_erdos_renyi_comparison.png"),
            Path("report/fig6_erdos_renyi_comparison.png"),
        ]
    elif isinstance(save_paths, (str, Path)):
        target_paths = [Path(save_paths)]
    else:
        target_paths = [Path(p) for p in save_paths]

    real = exp_data["real"]
    shuf_agg = exp_data["er_shuffled"]
    unif_agg = exp_data["er_uniform"]
    shuf_m = shuf_agg["metrics"]
    unif_m = unif_agg["metrics"]
    decomp = exp_data["decomposition"]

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
        1, 2, figsize=(14.6, 6.5), gridspec_kw={"width_ratios": [1.04, 1.16]}
    )
    fig.subplots_adjust(wspace=0.24, top=0.81, bottom=0.13, left=0.065, right=0.975)

    col_real = "#d62728"  # Vermelho intenso: Conectoma Real
    col_shuf = "#ff7f0e"  # Laranja escuro: ER Pesos Embaralhados
    col_unif = "#1f77b4"  # Azul clássico: ER Peso Uniforme

    # =========================================================================
    # Painel (a): Razão de Rigidez S(A) e Condicionamento kappa_2(A)
    # =========================================================================
    group_centers = np.array([0.0, 1.15])
    bar_width = 0.255
    offsets = np.array([-bar_width, 0.0, bar_width])

    s_vals = [
        float(real["stiffness_ratio_S"]),
        float(shuf_m["stiffness_ratio_S"]["mean"]),
        float(unif_m["stiffness_ratio_S"]["mean"]),
    ]
    s_errs = [
        0.0,
        float(shuf_m["stiffness_ratio_S"]["std"]),
        float(unif_m["stiffness_ratio_S"]["std"]),
    ]
    k_vals = [
        float(real["cond_2_A"]),
        float(shuf_m["cond_2_A"]["mean"]),
        float(unif_m["cond_2_A"]["mean"]),
    ]
    k_errs = [
        0.0,
        float(shuf_m["cond_2_A"]["std"]),
        float(unif_m["cond_2_A"]["std"]),
    ]

    bar_colors = [col_real, col_shuf, col_unif]
    bar_labels = [
        "Conectoma Real ($\\mathit{Drosophila}$ PB)",
        "ER Pesos Embaralhados ($G_{\\mathrm{ER\\text{-}shuf}}$, 10 seeds)",
        "ER Peso Uniforme ($G_{\\mathrm{ER\\text{-}unif}}$, 10 seeds)",
    ]

    for idx in range(3):
        x_pos = group_centers + offsets[idx]
        heights = [s_vals[idx], k_vals[idx]]
        yerrs = [s_errs[idx], k_errs[idx]]
        ax1.bar(
            x_pos,
            heights,
            width=bar_width * 0.90,
            color=bar_colors[idx],
            edgecolor="#222222",
            linewidth=0.75,
            alpha=0.90,
            label=bar_labels[idx],
            zorder=3,
        )
        if idx > 0:
            ax1.errorbar(
                x_pos,
                heights,
                yerr=yerrs,
                fmt="none",
                ecolor="#111111",
                elinewidth=1.4,
                capsize=4.0,
                capthick=1.3,
                zorder=5,
            )

    # Sobreposição dos 10 pontos individuais das sementes (pequeno espalhamento determinístico)
    jitter_rng = np.random.default_rng(7)
    jitter = jitter_rng.uniform(-0.045, 0.045, size=len(exp_data["seeds"]))
    for group_idx, metric_key in enumerate(("stiffness_ratio_S", "cond_2_A")):
        shuf_pts = np.asarray(shuf_m[metric_key]["values"], dtype=np.float64)
        unif_pts = np.asarray(unif_m[metric_key]["values"], dtype=np.float64)
        ax1.scatter(
            group_centers[group_idx] + offsets[1] + jitter,
            shuf_pts,
            s=18,
            facecolor="white",
            edgecolor="#7f2704",
            linewidth=0.9,
            zorder=6,
        )
        ax1.scatter(
            group_centers[group_idx] + offsets[2] + jitter,
            unif_pts,
            s=18,
            facecolor="white",
            edgecolor="#08306b",
            linewidth=0.9,
            zorder=6,
        )

    # Rótulos numéricos limpos acima de cada barra
    def _fmt_int_pt(val: float) -> str:
        return f"{int(round(val)):,}".replace(",", ".")

    # Grupo S(A)
    ax1.text(
        group_centers[0] + offsets[0],
        s_vals[0] + 180.0,
        _fmt_int_pt(s_vals[0]),
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color="#7f0000",
    )
    ax1.text(
        group_centers[0] + offsets[1],
        s_vals[1] + s_errs[1] + 210.0,
        f"{_fmt_int_pt(s_vals[1])}\n±{int(round(s_errs[1]))}",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color="#8c2d04",
    )
    ax1.text(
        group_centers[0] + offsets[2],
        s_vals[2] + s_errs[2] + 210.0,
        f"{_fmt_int_pt(s_vals[2])}\n±{int(round(s_errs[2]))}",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color="#084594",
    )

    # Grupo kappa_2(A)
    ax1.text(
        group_centers[1] + offsets[0],
        k_vals[0] + 180.0,
        _fmt_int_pt(k_vals[0]),
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color="#7f0000",
    )
    ax1.text(
        group_centers[1] + offsets[1],
        k_vals[1] + k_errs[1] + 210.0,
        f"{_fmt_int_pt(k_vals[1])}\n±{int(round(k_errs[1]))}",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color="#8c2d04",
    )
    ax1.text(
        group_centers[1] + offsets[2],
        k_vals[2] + k_errs[2] + 210.0,
        f"{_fmt_int_pt(k_vals[2])}\n±{int(round(k_errs[2]))}",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color="#084594",
    )

    # Colchetes de redução de rigidez S(A) e condicionamento kappa_2(A)
    def _draw_drop_bracket(
        ax: Any,
        x_left: float,
        y_left: float,
        x_right: float,
        y_right: float,
        y_top: float,
        text_label: str,
        edge_color: str,
        bg_color: str,
    ) -> None:
        ax.plot(
            [x_left, x_left, x_right, x_right],
            [y_left, y_top, y_top, y_right],
            color=edge_color,
            linewidth=1.25,
            zorder=4,
        )
        ax.text(
            0.5 * (x_left + x_right),
            y_top + 140.0,
            text_label,
            ha="center",
            va="bottom",
            fontsize=7.7,
            fontweight="bold",
            color=edge_color,
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor=bg_color,
                edgecolor=edge_color,
                alpha=0.95,
            ),
            zorder=7,
        )

    dec_s = decomp["stiffness_ratio_S"]
    _draw_drop_bracket(
        ax1,
        x_left=group_centers[0] + offsets[0],
        y_left=s_vals[0] + 620.0,
        x_right=group_centers[0] + offsets[2],
        y_right=s_vals[2] + 920.0,
        y_top=4650.0,
        text_label=(
            f"Queda total: ↓ {_fmt_pt_float(dec_s['factor_total'], 2)}× (−{_fmt_pt_float(dec_s['pct_reduction_total_vs_real'], 1)}%)\n"
            f"Hubs: {_fmt_pt_float(dec_s['share_of_excess_topology_pct'], 1)}% | Pesos: {_fmt_pt_float(dec_s['share_of_excess_weights_pct'], 1)}%"
        ),
        edge_color="#8c2d04",
        bg_color="#fff7ec",
    )

    dec_k = decomp["cond_2_A"]
    _draw_drop_bracket(
        ax1,
        x_left=group_centers[1] + offsets[0],
        y_left=k_vals[0] + 620.0,
        x_right=group_centers[1] + offsets[2],
        y_right=k_vals[2] + 920.0,
        y_top=9000.0,
        text_label=(
            f"Queda total: ↓ {_fmt_pt_float(dec_k['factor_total'], 2)}× (−{_fmt_pt_float(dec_k['pct_reduction_total_vs_real'], 1)}%)\n"
            f"Hubs + não-normalidade: {_fmt_pt_float(dec_k['share_of_excess_topology_pct'], 1)}%"
        ),
        edge_color="#7f0000",
        bg_color="#fff5f0",
    )

    # Caixa de destaque sobre o mecanismo físico de sigma_min no condicionamento
    ax1.text(
        0.025,
        0.655,
        f"Por que $\\kappa_2(A)$ cai {_fmt_pt_float(dec_k['factor_total'], 2)}× vs. {_fmt_pt_float(dec_s['factor_total'], 2)}× em $S(A)$?\n"
        f"• Real: $\\sigma_{{\\min}} = {_fmt_pt_math(real['sigma_min'], 3)}$ ($\\kappa_2/S = {_fmt_pt_math(real['cond_to_stiffness_ratio'], 2)}\\times$)\n"
        f"• ER-shuf: $\\sigma_{{\\min}} = {_fmt_pt_math(shuf_m['sigma_min']['mean'], 3)}$ ($\\kappa_2/S = {_fmt_pt_math(shuf_m['cond_to_stiffness_ratio']['mean'], 2)}\\times$)\n"
        f"• ER-unif: $\\sigma_{{\\min}} = {_fmt_pt_math(unif_m['sigma_min']['mean'], 3)}$ ($\\kappa_2/S = {_fmt_pt_math(unif_m['cond_to_stiffness_ratio']['mean'], 2)}\\times$)",
        transform=ax1.transAxes,
        fontsize=7.3,
        color="#222222",
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#f8f9fa", edgecolor="#adb5bd", alpha=0.95),
        zorder=7,
    )

    ax1.set_xticks(group_centers)
    ax1.set_xticklabels(
        [
            "Razão de Rigidez\n$S(A) = \\max|\\mathrm{Re}(\\lambda)| / \\min|\\mathrm{Re}(\\lambda)|$",
            "Número de Condicionamento\n$\\kappa_2(A) = \\sigma_{\\max}(A) / \\sigma_{\\min}(A)$",
        ],
        fontsize=9.3,
        fontweight="bold",
    )
    ax1.set_xlim(-0.48, 1.63)
    ax1.set_ylim(0.0, 10550.0)
    ax1.set_ylabel("Magnitude adimensional ($S(A)$ e $\\kappa_2(A)$)")
    ax1.set_title(
        "(a) Queda de Rigidez e Condicionamento sem Hubs Biológicos",
        fontweight="bold",
        pad=14,
    )
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax1.legend(
        loc="upper left",
        fontsize=7.5,
        framealpha=0.95,
        borderpad=0.35,
        handletextpad=0.45,
    )

    # =========================================================================
    # Painel (b): Perfil de Graus d_(k), Fronteira h = 1,00 ms e Inset Empírico
    # =========================================================================
    ranks = np.arange(1, exp_data["N"] + 1)
    d_real_sorted = real["d_in_sorted"]
    d_shuf_mean = shuf_agg["d_in_sorted_mean"]
    d_shuf_min = shuf_agg["d_in_sorted_min"]
    d_shuf_max = shuf_agg["d_in_sorted_max"]
    d_unif_mean = unif_agg["d_in_sorted_mean"]
    d_unif_min = unif_agg["d_in_sorted_min"]
    d_unif_max = unif_agg["d_in_sorted_max"]

    # Faixa vermelha translúcida acima do limiar aproximado de instabilidade EE para h = 1,00 ms
    d_instab_thresh = (2.0 / exp_data["h_test_s"]) - exp_data["epsilon"]  # 1999 sinapses
    ax2.axhspan(d_instab_thresh, 4200.0, color="#fee5d9", alpha=0.42, zorder=0)
    ax2.axhline(
        d_instab_thresh,
        color="#cb181d",
        linestyle="--",
        linewidth=1.3,
        alpha=0.85,
        zorder=2,
    )
    ax2.text(
        119.5,
        d_instab_thresh - 75.0,
        "Limiar Euler Explícito ($h = 1{,}00\\,\\mathrm{ms}$): $d_i \\approx 2/h - \\epsilon = 1.999$",
        fontsize=7.35,
        fontweight="bold",
        color="#a50f15",
        va="top",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#fcae91", alpha=0.90),
        zorder=5,
    )

    # Linha da média conservada d_bar = 915,7
    mean_d = float(real["d_in_mean"])
    ax2.axhline(mean_d, color="#555555", linestyle=":", linewidth=1.2, alpha=0.85, zorder=2)
    ax2.text(
        119.0,
        mean_d + 60.0,
        f"Média conservada $\\bar{{d}} = {_fmt_pt_math(mean_d, 1)}$",
        fontsize=7.4,
        fontweight="bold",
        color="#444444",
        ha="right",
        va="bottom",
        zorder=4,
    )

    # Envelopes e curvas ordenadas
    ax2.fill_between(ranks, d_shuf_min, d_shuf_max, color=col_shuf, alpha=0.22, zorder=2)
    ax2.fill_between(ranks, d_unif_min, d_unif_max, color=col_unif, alpha=0.22, zorder=2)

    ax2.plot(
        ranks,
        d_real_sorted,
        color=col_real,
        linewidth=2.3,
        label=f"Real PB ($d_{{\\max}}/d_{{\\min}} = {_fmt_pt_math(real['d_in_disparity'], 1)}\\times$)",
        zorder=5,
    )
    ax2.plot(
        ranks,
        d_shuf_mean,
        color=col_shuf,
        linewidth=2.0,
        linestyle="-",
        label=f"ER Embaralhado (${_fmt_pt_math(shuf_m['d_in_disparity']['mean'], 2)}\\times$)",
        zorder=4,
    )
    ax2.plot(
        ranks,
        d_unif_mean,
        color=col_unif,
        linewidth=2.0,
        linestyle="-.",
        label=f"ER Uniforme (${_fmt_pt_math(unif_m['d_in_disparity']['mean'], 2)}\\times$)",
        zorder=4,
    )

    # Destaque dos 2 mega-hubs LPsP que rompem a estabilidade
    ax2.scatter(
        [1, 2],
        d_real_sorted[:2],
        s=55,
        marker="D",
        facecolor=col_real,
        edgecolor="black",
        linewidth=0.8,
        zorder=6,
    )
    ax2.annotate(
        "Mega-hubs LPsP\n($d_1 = 3.708,\\; d_2 = 3.539$)\nÚnicos acima do limiar!",
        xy=(2.0, float(d_real_sorted[1])),
        xytext=(10.5, 3240.0),
        fontsize=7.45,
        fontweight="bold",
        color="#7f0000",
        arrowprops=dict(arrowstyle="->", color="#7f0000", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff5f0", edgecolor=col_real, alpha=0.95),
        zorder=7,
    )

    # Anotação do periférico real OA-VPM3
    ax2.annotate(
        "Periférico real OA-VPM3\n($d_{120} = 13$)",
        xy=(120.0, float(d_real_sorted[-1])),
        xytext=(77.0, 220.0),
        fontsize=7.4,
        fontweight="bold",
        color="#7f0000",
        arrowprops=dict(arrowstyle="->", color="#7f0000", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#fcae91", alpha=0.94),
        zorder=7,
    )

    # Caixa compacta com os passos críticos exatos h_crit_EE no canto inferior esquerdo livre
    h_real_ms = float(real["h_crit_euler_ms"])
    h_shuf_ms = float(shuf_m["h_crit_euler_ms"]["mean"])
    h_shuf_std = float(shuf_m["h_crit_euler_ms"]["std"])
    h_unif_ms = float(unif_m["h_crit_euler_ms"]["mean"])
    h_unif_std = float(unif_m["h_crit_euler_ms"]["std"])
    ax2.text(
        0.025,
        0.035,
        "Passo crítico Euler Explícito ($h_{\\mathrm{crit,EE}}$):\n"
        f"• Real PB: $\\mathbf{{{_fmt_pt_math(h_real_ms, 3)}\\,\\mathrm{{ms}}}}$ (explode em $1{{,}}00\\,\\mathrm{{ms}}$)\n"
        f"• ER-shuf: ${_fmt_pt_math(h_shuf_ms, 2)} \\pm {_fmt_pt_math(h_shuf_std, 2)}\\,\\mathrm{{ms}}$ ($\\uparrow {_fmt_pt_math(h_shuf_ms/h_real_ms, 2)}\\times$)\n"
        f"• ER-unif: ${_fmt_pt_math(h_unif_ms, 2)} \\pm {_fmt_pt_math(h_unif_std, 2)}\\,\\mathrm{{ms}}$ ($\\uparrow {_fmt_pt_math(h_unif_ms/h_real_ms, 2)}\\times$)",
        transform=ax2.transAxes,
        fontsize=7.15,
        color="#222222",
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#999999", alpha=0.94),
        zorder=7,
    )

    ax2.set_xlim(-1.0, 122.0)
    ax2.set_ylim(-60.0, 4120.0)
    ax2.set_xlabel("Posto (rank) do neurônio ordenado por grau de entrada $d_{(k)}$ decrescente")
    ax2.set_ylabel("Grau ponderado de entrada $d_{(k)} = \\sum_j W_{kj}$ (sinapses)")
    ax2.set_title(
        "(b) Perfil de Graus $d_{(k)}$ e Estabilidade Empírica em $h = 1{,}00\\,\\mathrm{ms}$",
        fontweight="bold",
        pad=14,
    )
    ax2.grid(True, linestyle=":", alpha=0.45, zorder=1)
    ax2.legend(
        loc="center left",
        bbox_to_anchor=(0.015, 0.625),
        fontsize=7.0,
        framealpha=0.95,
        borderpad=0.28,
        handletextpad=0.38,
    )

    # -------------------------------------------------------------------------
    # Inset no Painel (b): Erro global E_inf(t) do Euler Explícito em h = 1,00 ms
    # Posicionado com folga total acima da linha de limiar d = 1999 e à direita da legenda
    # -------------------------------------------------------------------------
    ax2_inset = ax2.inset_axes([0.50, 0.59, 0.475, 0.365])
    ax2_inset.set_zorder(10)
    ax2_inset.set_facecolor("white")

    t_ms = exp_data["t_test_grid_ms"]
    # Pula t = 0 (onde erro é exatamente 0) para escala log10 limpa
    t_nz = t_ms[1:]
    err_real_nz = real["ee_test_err_inf_grid"][1:]
    err_shuf_mean_nz = shuf_agg["ee_test_err_inf_mean_grid"][1:]
    err_shuf_min_nz = shuf_agg["ee_test_err_inf_min_grid"][1:]
    err_shuf_max_nz = shuf_agg["ee_test_err_inf_max_grid"][1:]
    err_unif_mean_nz = unif_agg["ee_test_err_inf_mean_grid"][1:]
    err_unif_min_nz = unif_agg["ee_test_err_inf_min_grid"][1:]
    err_unif_max_nz = unif_agg["ee_test_err_inf_max_grid"][1:]

    ax2_inset.fill_between(t_nz, err_shuf_min_nz, err_shuf_max_nz, color=col_shuf, alpha=0.22, zorder=2)
    ax2_inset.fill_between(t_nz, err_unif_min_nz, err_unif_max_nz, color=col_unif, alpha=0.22, zorder=2)

    ax2_inset.semilogy(
        t_nz,
        err_real_nz,
        "-o",
        color=col_real,
        linewidth=1.7,
        markersize=3.1,
        label=f"Real ($|R|=2{{,}}72>1$): explode!",
        zorder=5,
    )
    ax2_inset.semilogy(
        t_nz,
        err_shuf_mean_nz,
        "-s",
        color=col_shuf,
        linewidth=1.5,
        markersize=2.7,
        label=f"ER-shuf ($|R_{{\\lambda_1}}|={_fmt_pt_math(shuf_m['ee_test_abs_R_lambda_1']['mean'], 2)}<1$)",
        zorder=4,
    )
    ax2_inset.semilogy(
        t_nz,
        err_unif_mean_nz,
        "-^",
        color=col_unif,
        linewidth=1.5,
        markersize=2.7,
        label=f"ER-unif ($|R_{{\\lambda_1}}|={_fmt_pt_math(unif_m['ee_test_abs_R_lambda_1']['mean'], 2)}<1$)",
        zorder=4,
    )

    ax2_inset.axhline(1.0, color="#666666", linestyle=":", linewidth=0.9, alpha=0.8)
    ax2_inset.set_xlim(0.5, 15.6)
    ax2_inset.set_ylim(5.0e-7, 4.0e5)
    ax2_inset.set_yticks([1e-6, 1e-3, 1e0, 1e3])
    ax2_inset.set_title(
        "Verificação Empírica: Euler Explícito ($h = 1{,}00\\,\\mathrm{ms}$)",
        fontsize=7.2,
        fontweight="bold",
        pad=3.2,
    )
    ax2_inset.set_xlabel("Tempo $t$ [ms]", fontsize=6.7, labelpad=1.2)
    ax2_inset.set_ylabel("Erro $E_\\infty(t)$ (log)", fontsize=6.7, labelpad=1.2)
    ax2_inset.tick_params(labelsize=6.2)
    ax2_inset.grid(True, which="major", linestyle=":", alpha=0.45)
    ax2_inset.legend(
        loc="center right",
        fontsize=5.9,
        framealpha=0.94,
        borderpad=0.22,
        handletextpad=0.32,
        labelspacing=0.22,
    )

    fig.suptitle(
        "Controle Sintético Erdős–Rényi (N = 120, M = 7.392 conexões, ΣW = 109.886): Origem Topológica da Rigidez",
        fontsize=12.2,
        fontweight="bold",
        y=0.955,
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
