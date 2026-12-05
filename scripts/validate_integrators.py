"""
Script da Parte 3 — Implementação dos Integradores à Mão e Validação Analítica com Exponencial de Matriz em N = 20 (Objetivo d).
Gera a Figura 3 (300 DPI) e exporta a Tabela 3 em CSV e LaTeX.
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

from src.connectome import build_system_matrix, load_connectome_data
from src.integrators import (
    DEFAULT_VALIDATION_STEP_SIZES,
    build_initial_condition,
    export_convergence_tables,
    plot_analytical_validation,
    run_convergence_validation,
)


def main() -> None:
    print("=" * 88)
    print("PARTE 3 — INTEGRADORES À MÃO E VALIDAÇÃO ANALÍTICA COM EXPONENCIAL DE MATRIZ (N = 20)")
    print("=" * 88)

    _, W_n20, neurons = load_connectome_data(data_dir=ROOT_DIR / "data")
    neurons_n20 = neurons[:20]
    A_n20 = build_system_matrix(W_n20, epsilon=1.0)
    x0_n20 = build_initial_condition(n=A_n20.shape[0], seed=42)

    conv_data = run_convergence_validation(
        A=A_n20,
        x0=x0_n20,
        t_final=0.01,
        step_sizes=DEFAULT_VALIDATION_STEP_SIZES,
        roundoff_floor=5.0e-15,
    )

    print(
        f"\n[Subsistema de Validação N = {conv_data['N']}]"
        f"\n  Horizonte transiente T      : {conv_data['t_final_s']:.4f} s ({conv_data['t_final_ms']:.1f} ms)"
        f"\n  Passo crítico Euler Expl.   : {conv_data['h_crit_euler_s']:.6f} s ({conv_data['h_crit_euler_ms']:.4f} ms)"
        f"\n  Normas da solução exata e^AT: ||x_exact(T)||_inf = {conv_data['norm_exact_inf']:.6f} | "
        f"||x_exact(T)||_2 = {conv_data['norm_exact_2']:.6f}"
    )

    print("\n--- Tabela de Erros Globais E_inf(h) = ||x_K - expm(A*T)@x0||_inf ---")
    header = (
        f"{'h (s)':>10s} | {'h (ms)':>8s} | {'Passos K':>8s} | "
        f"{'Euler Expl.':>12s} | {'Euler Impl.':>12s} | {'Trapézio/CN':>12s} | {'RK4 Expl.':>12s}"
    )
    print(header)
    print("-" * len(header))
    for rec in conv_data["records"]:
        print(
            f"{rec['h_s']:10.2e} | {rec['h_ms']:8.4f} | {rec['n_steps']:8d} | "
            f"{rec['explicit_euler_err_inf']:12.4e} | {rec['implicit_euler_err_inf']:12.4e} | "
            f"{rec['implicit_trapezoidal_err_inf']:12.4e} | {rec['explicit_rk4_err_inf']:12.4e}"
        )

    print("\n--- Tabela de Erros Relativos Euclidianos E_rel,2(h) = ||x_K - x_exact||_2 / ||x_exact||_2 ---")
    print(header)
    print("-" * len(header))
    for rec in conv_data["records"]:
        print(
            f"{rec['h_s']:10.2e} | {rec['h_ms']:8.4f} | {rec['n_steps']:8d} | "
            f"{rec['explicit_euler_err_rel_2']:12.4e} | {rec['implicit_euler_err_rel_2']:12.4e} | "
            f"{rec['implicit_trapezoidal_err_rel_2']:12.4e} | {rec['explicit_rk4_err_rel_2']:12.4e}"
        )

    print("\n--- Ordens Empíricas de Convergência p_emp (Regressão Log-Log) ---")
    for mkey in conv_data["method_keys"]:
        label = conv_data["method_labels_pt"][mkey]
        p_teo = conv_data["theoretical_orders"][mkey]
        fit_inf = conv_data["convergence_fits_inf"][mkey]
        fit_rel2 = conv_data["convergence_fits_rel_2"][mkey]
        print(
            f"  {label:36s}: p_teo = {p_teo:d} | "
            f"p_emp(E_inf) = {fit_inf['p_emp']:.4f} (R^2 = {fit_inf['r_squared']:.6f}, n={fit_inf['n_points_used']}) | "
            f"p_emp(E_rel,2) = {fit_rel2['p_emp']:.4f} (R^2 = {fit_rel2['r_squared']:.6f})"
        )

    max_diff_ie = max(conv_data["lu_vs_solve_diffs"]["implicit_euler"])
    max_diff_cn = max(conv_data["lu_vs_solve_diffs"]["implicit_trapezoidal"])
    print(
        f"\n[Verificação de Equivalência Numérica: lu_factor/lu_solve vs. np.linalg.solve]"
        f"\n  Discrepância máxima Euler Implícito    : {max_diff_ie:.2e}"
        f"\n  Discrepância máxima Trapézio Implícito : {max_diff_cn:.2e}"
    )

    csv_path, tex_path = export_convergence_tables(
        conv_data,
        csv_path=ROOT_DIR / "results" / "tables" / "tab3_analytical_validation.csv",
        tex_path=ROOT_DIR / "results" / "tables" / "tab3_analytical_validation.tex",
    )
    print(f"\n[Tabelas exportadas]\n  - {csv_path.as_posix()}\n  - {tex_path.as_posix()}")

    fig_paths = plot_analytical_validation(
        conv_data=conv_data,
        A=A_n20,
        x0=x0_n20,
        neurons=neurons_n20,
        save_paths=[
            ROOT_DIR / "results" / "figures" / "fig3_analytical_validation_N20.png",
            ROOT_DIR / "report" / "fig3_analytical_validation_N20.png",
        ],
        show=False,
    )
    print("[Figura 3 gerada em 300 DPI]")
    for path in fig_paths:
        print(f"  - {path.as_posix()}")


if __name__ == "__main__":
    main()
