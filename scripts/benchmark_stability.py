"""
Script da Parte 4 — Comparativo Explícitos vs. Implícitos: Estabilidade Absoluta, Erro Global
e Custo Computacional na sub-rede principal N = 120 (Objetivo c).
Gera as Figuras 4 e 5 (300 DPI) e exporta a Tabela 4 em CSV e LaTeX.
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

from src.benchmarks import (
    DEFAULT_BENCHMARK_STEP_SIZES,
    DEFAULT_STABILITY_STEP_SIZES,
    export_benchmark_tables,
    plot_computational_cost,
    plot_stability_explosion,
    run_cost_and_accuracy_benchmark,
    run_stability_regime_experiment,
)
from src.connectome import build_system_matrix, load_connectome_data
from src.integrators import build_initial_condition


def main() -> None:
    print("=" * 96)
    print("PARTE 4 — COMPARATIVO EXPLÍCITOS vs. IMPLÍCITOS: ESTABILIDADE E CUSTO COMPUTACIONAL (N = 120)")
    print("=" * 96)

    W_n120, _, neurons_n120 = load_connectome_data(data_dir=ROOT_DIR / "data")
    A_n120 = build_system_matrix(W_n120, epsilon=1.0)
    x0_n120 = build_initial_condition(n=A_n120.shape[0], seed=42)

    stab_data = run_stability_regime_experiment(
        A=A_n120,
        x0=x0_n120,
        h_values=DEFAULT_STABILITY_STEP_SIZES,
        t_window=0.015,
    )
    spec = stab_data["spectral_thresholds"]
    hub_idx = int(spec["dominant_hub_neuron_idx"])
    hub_neuron = neurons_n120[hub_idx]

    print(
        f"\n[Sub-rede Principal N = {stab_data['N']}]"
        f"\n  Autovalor mais rápido lambda_1  : {spec['lambda_1_real']:.4f} s^-1 "
        f"(Neurônio Hub dominante: índice {hub_idx}, {hub_neuron['instance']}, d_in = {hub_neuron['d_in']})"
        f"\n  Segundo modo rápido lambda_2    : {spec['lambda_2_real']:.4f} s^-1"
        f"\n  Modo lento de consenso lambda_N : {spec['lambda_slowest_real']:.4f} s^-1"
        f"\n  Passo crítico Euler Explícito   : h_crit_EE  = {spec['h_crit_euler_s']:.7f} s ({spec['h_crit_euler_ms']:.5f} ms)"
        f"\n  Passo crítico RK4 Explícito     : h_crit_RK4 = {spec['h_crit_rk4_s']:.7f} s ({spec['h_crit_rk4_ms']:.5f} ms)"
    )

    print("\n--- 1. Regimes de Estabilidade e Fatores de Amplificação R(h * lambda_1) (Janela t = 15 ms) ---")
    hdr_stab = (
        f"{'h (ms)':>7s} | {'z = h*lam1':>10s} | {'R_EE(z1)':>9s} | {'R_RK4(z1)':>9s} | "
        f"{'R_EI(z1)':>9s} | {'R_CN(z1)':>9s} | {'E_inf(EE)':>12s} | {'E_inf(RK4)':>12s} | "
        f"{'E_inf(EI)':>12s} | {'E_inf(CN)':>12s}"
    )
    print(hdr_stab)
    print("-" * len(hdr_stab))
    for rec in stab_data["regime_records"]:
        fe = rec["final_errors_inf"]
        print(
            f"{rec['h_ms']:7.2f} | {rec['z_lambda_1']:10.4f} | {rec['R_ee_lambda_1']:9.4f} | "
            f"{rec['R_rk4_lambda_1']:9.4f} | {rec['R_ie_lambda_1']:9.4f} | {rec['R_cn_lambda_1']:9.4f} | "
            f"{fe['explicit_euler']:12.4e} | {fe['explicit_rk4']:12.4e} | "
            f"{fe['implicit_euler']:12.4e} | {fe['implicit_trapezoidal']:12.4e}"
        )

    bench_rows = run_cost_and_accuracy_benchmark(
        A=A_n120,
        x0=x0_n120,
        t_final=1.0,
        t_transient=0.01,
        n_repeats=15,
        step_sizes=DEFAULT_BENCHMARK_STEP_SIZES,
    )

    print("\n--- 2. Benchmark de Custo Computacional em T = 1,0 s (mediana de 15 execuções após warm-up) ---")
    hdr_cost = (
        f"{'h (ms)':>7s} | {'Passos K':>8s} | {'EE (ms)':>9s} | {'RK4 (ms)':>9s} | "
        f"{'EI solve':>10s} | {'EI LU':>9s} | {'Speedup EI':>10s} | "
        f"{'CN solve':>10s} | {'CN LU':>9s} | {'Speedup CN':>10s}"
    )
    print(hdr_cost)
    print("-" * len(hdr_cost))
    for row in bench_rows:
        ee_t = f"{row['ee_time_ms']:9.2f}" if row["ee_stable"] else f"{'Explode':>9s}"
        rk4_t = f"{row['rk4_time_ms']:9.2f}" if row["rk4_stable"] else f"{'Explode':>9s}"
        print(
            f"{row['h_ms']:7.2f} | {row['n_steps_total']:8d} | {ee_t} | {rk4_t} | "
            f"{row['ie_solve_ms']:10.2f} | {row['ie_lu_ms']:9.2f} | {row['ie_speedup']:9.2f}x | "
            f"{row['cn_solve_ms']:10.2f} | {row['cn_lu_ms']:9.2f} | {row['cn_speedup']:9.2f}x"
        )

    print("\n--- 3. Erro Global no Transiente (t_trans ~ 10 ms) e no Equilíbrio Lento (T = 1,0 s) ---")
    hdr_err = (
        f"{'h (ms)':>7s} | {'E_tr(EE)':>12s} | {'E_tr(RK4)':>12s} | "
        f"{'E_tr(EI)':>12s} | {'E_tr(CN)':>12s} | {'E_1s(EI)':>12s} | {'E_1s(CN)':>12s} | "
        f"{'Diff LU/solve':>13s}"
    )
    print(hdr_err)
    print("-" * len(hdr_err))
    for row in bench_rows:
        max_diff = max(row["ie_lu_vs_solve_diff"], row["cn_lu_vs_solve_diff"])
        print(
            f"{row['h_ms']:7.2f} | {row['ee_err_trans_inf']:12.4e} | {row['rk4_err_trans_inf']:12.4e} | "
            f"{row['ie_err_trans_inf']:12.4e} | {row['cn_err_trans_inf']:12.4e} | "
            f"{row['ie_err_final_inf']:12.4e} | {row['cn_err_final_inf']:12.4e} | "
            f"{max_diff:13.2e}"
        )

    csv_path, tex_path = export_benchmark_tables(
        bench_rows,
        csv_path=ROOT_DIR / "results" / "tables" / "tab4_stability_cost_N120.csv",
        tex_path=ROOT_DIR / "results" / "tables" / "tab4_stability_cost_N120.tex",
    )
    print(f"\n[Tabelas exportadas]\n  - {csv_path.as_posix()}\n  - {tex_path.as_posix()}")

    fig4_paths = plot_stability_explosion(
        stab_data=stab_data,
        A=A_n120,
        x0=x0_n120,
        save_paths=[
            ROOT_DIR / "results" / "figures" / "fig4_stability_explosion_N120.png",
            ROOT_DIR / "report" / "fig4_stability_explosion_N120.png",
        ],
        show=False,
    )
    print("[Figura 4 gerada em 300 DPI]")
    for path in fig4_paths:
        print(f"  - {path.as_posix()}")

    fig5_paths = plot_computational_cost(
        bench_rows=bench_rows,
        save_paths=[
            ROOT_DIR / "results" / "figures" / "fig5_computational_cost_N120.png",
            ROOT_DIR / "report" / "fig5_computational_cost_N120.png",
        ],
        show=False,
    )
    print("[Figura 5 gerada em 300 DPI]")
    for path in fig5_paths:
        print(f"  - {path.as_posix()}")


if __name__ == "__main__":
    main()
