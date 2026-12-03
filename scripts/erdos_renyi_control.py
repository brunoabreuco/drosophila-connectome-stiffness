"""
Script da Parte 5 — Comparação com Redes Sintéticas de Controle Erdős–Rényi em N = 120 (Objetivo e).
Gera a Figura 6 (300 DPI) e exporta a Tabela 5 em CSV e LaTeX.
Projeto Final de Cálculo Numérico — ICT / UNIFESP.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.connectome import load_connectome_data
from src.erdos_renyi import (
    DEFAULT_ER_SEEDS,
    export_erdos_renyi_tables,
    plot_erdos_renyi_comparison,
    run_erdos_renyi_experiment,
)


def main() -> None:
    print("=" * 98)
    print("PARTE 5 — COMPARAÇÃO COM REDES SINTÉTICAS DE CONTROLE ERDŐS–RÉNYI EM N = 120 (OBJETIVO E)")
    print("=" * 98)

    W_n120, _, _ = load_connectome_data(data_dir=ROOT_DIR / "data")
    exp_data = run_erdos_renyi_experiment(
        W_real=W_n120,
        epsilon=1.0,
        seeds=DEFAULT_ER_SEEDS,
        h_test=1.0e-3,
        n_steps_test=15,
        x0_seed=42,
    )

    print(
        f"\n[Invariantes Conservados em Todas as Redes (N = {exp_data['N']})]"
        f"\n  Conexões direcionadas ativas M  : {exp_data['n_edges']} "
        f"(densidade total = {exp_data['density_pct']:.2f}%, fora da diagonal = {exp_data['off_diag_density_pct']:.2f}%)"
        f"\n  Soma sináptica total sum(W_ij)  : {exp_data['total_synapses']:.1f} sinapses"
        f"\n  Peso médio ativo w_bar          : {exp_data['mean_active_weight']:.4f} sinapses/conexão"
        f"\n  Realizações Erdős–Rényi (seeds) : {exp_data['seeds']} ({len(exp_data['seeds'])} amostras)"
        f"\n  Taxa basal de vazamento epsilon : {exp_data['epsilon']:.1f} s^-1"
    )

    real = exp_data["real"]
    shuf = exp_data["er_shuffled"]["metrics"]
    unif = exp_data["er_uniform"]["metrics"]
    ratios = exp_data["ratios"]

    print("\n--- 1. Tabela Resumo: Conectoma Real vs. Controles Erdős–Rényi (média +- dp amostral) ---")
    hdr = (
        f"{'Métrica':<28s} | {'Real PB':>14s} | {'ER-Shuffled (10)':>20s} | "
        f"{'ER-Uniform (10)':>20s} | {'Real/Shuf':>9s} | {'Real/Unif':>9s}"
    )
    print(hdr)
    print("-" * len(hdr))

    display_rows = [
        ("d_in_min (sinapses)", "d_in_min", 2),
        ("d_in_mean (sinapses)", "d_in_mean", 2),
        ("d_in_max (sinapses)", "d_in_max", 2),
        ("d_in_disparity (dmax/dmin)", "d_in_disparity", 2),
        ("max |Re(lambda)| (s^-1)", "fastest_decay_rate", 2),
        ("min |Re(lambda)| (s^-1)", "slowest_decay_rate", 4),
        ("Stiffness Ratio S(A)", "stiffness_ratio_S", 2),
        ("sigma_min(A)", "sigma_min", 4),
        ("sigma_max(A)", "sigma_max", 2),
        ("Condition Number kappa_2(A)", "cond_2_A", 2),
        ("kappa_2(A) / S(A)", "cond_to_stiffness_ratio", 3),
        ("Non-normality ||[A,A^T]||", "non_normality_commutator", 5),
        ("Henrici departure", "henrici_departure", 4),
        ("max |Im(lambda)| (rad/s)", "max_imag_abs", 2),
        ("h_crit_EE (ms)", "h_crit_euler_ms", 4),
        ("h_crit_RK4 (ms)", "h_crit_rk4_ms", 4),
        ("|R_EE(h*lam1)| @ h=1.00ms", "ee_test_abs_R_lambda_1", 4),
        ("max|R_EE(h*lam)| @ h=1.00ms", "ee_test_max_abs_R", 4),
    ]
    for label, key, dec in display_rows:
        v_r = float(real[key])
        m_s = float(shuf[key]["mean"])
        sd_s = float(shuf[key]["std"])
        m_u = float(unif[key]["mean"])
        sd_u = float(unif[key]["std"])
        rat_s = float(ratios[key]["real_over_er_shuffled"])
        rat_u = float(ratios[key]["real_over_er_uniform"])
        print(
            f"{label:<28s} | {v_r:14.{dec}f} | "
            f"{m_s:10.{dec}f} +- {sd_s:7.{dec}f} | "
            f"{m_u:10.{dec}f} +- {sd_u:7.{dec}f} | "
            f"{rat_s:8.2f}x | {rat_u:8.2f}x"
        )

    print("\n--- 2. Decomposição da Rigidez e Condicionamento (Topologia de Hubs vs. Pesos) ---")
    for key, title in [
        ("stiffness_ratio_S", "Razão de Rigidez S(A)"),
        ("cond_2_A", "Número de Condicionamento kappa_2(A)"),
        ("d_in_disparity", "Disparidade de Graus d_max / d_min"),
    ]:
        d = exp_data["decomposition"][key]
        print(
            f"  {title}:"
            f"\n    Real = {d['real_value']:.2f} -> ER-shuf = {d['er_shuffled_mean']:.2f} "
            f"-> ER-unif = {d['er_uniform_mean']:.2f}"
            f"\n    Fator total = {d['factor_total']:.2f}x = "
            f"{d['factor_topology']:.2f}x (hubs) * {d['factor_weights']:.2f}x (cauda de pesos)"
            f"\n    Participação no excesso (Real - ER-unif = {d['excess_above_uniform']:.2f}): "
            f"Topologia de hubs = {d['share_of_excess_topology_pct']:.1f}% | "
            f"Heterogeneidade de pesos = {d['share_of_excess_weights_pct']:.1f}%"
        )

    print(
        f"\n--- 3. Verificação Empírica com Euler Explícito em h = {exp_data['h_test_ms']:.2f} ms "
        f"(t = {exp_data['t_test_final_ms']:.1f} ms, {exp_data['n_steps_test']} passos) ---"
    )
    print(
        f"  Conectoma Real (PB) : estável = {real['ee_test_is_stable']} | "
        f"|R_EE(h*lam1)| = {real['ee_test_abs_R_lambda_1']:.4f} | "
        f"E_inf(15 ms) = {real['ee_test_err_inf_final']:.4e} | "
        f"||x||_inf(15 ms) = {real['ee_test_norm_inf_final']:.4e}"
    )
    print(
        f"  ER Pesos Embaralh.  : estáveis = {exp_data['er_shuffled']['n_stable_ee_test']}/{exp_data['er_shuffled']['n_seeds']} | "
        f"|R_EE(h*lam1)| = {shuf['ee_test_abs_R_lambda_1']['mean']:.4f} +- {shuf['ee_test_abs_R_lambda_1']['std']:.4f} | "
        f"E_inf(15 ms) = {shuf['ee_test_err_inf_final']['mean']:.4e} +- {shuf['ee_test_err_inf_final']['std']:.4e}"
    )
    print(
        f"  ER Peso Uniforme    : estáveis = {exp_data['er_uniform']['n_stable_ee_test']}/{exp_data['er_uniform']['n_seeds']} | "
        f"|R_EE(h*lam1)| = {unif['ee_test_abs_R_lambda_1']['mean']:.4f} +- {unif['ee_test_abs_R_lambda_1']['std']:.4f} | "
        f"E_inf(15 ms) = {unif['ee_test_err_inf_final']['mean']:.4e} +- {unif['ee_test_err_inf_final']['std']:.4e}"
    )

    csv_path, tex_path = export_erdos_renyi_tables(
        exp_data,
        csv_path=ROOT_DIR / "results" / "tables" / "tab5_erdos_renyi_control.csv",
        tex_path=ROOT_DIR / "results" / "tables" / "tab5_erdos_renyi_control.tex",
    )
    print(f"\n[Tabelas exportadas]\n  - {csv_path}\n  - {tex_path}")

    fig_paths = plot_erdos_renyi_comparison(
        exp_data,
        save_paths=[
            ROOT_DIR / "results" / "figures" / "fig6_erdos_renyi_comparison.png",
            ROOT_DIR / "report" / "fig6_erdos_renyi_comparison.png",
        ],
        show=False,
    )
    print("[Figura 6 gerada em 300 DPI]")
    for path in fig_paths:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
