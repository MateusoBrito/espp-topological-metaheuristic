import argparse
from datetime import datetime
import json
from pathlib import Path

from src.metaheuristic.grasp import grasp
from src.metaheuristic.instance import (
    CENTRALITY_METRICS,
    ProblemInstance,
    filter_candidates_by_centrality,
    generate_mock_instance,
    load_instance,
    compute_server_dimensioning,
)
from src.metaheuristic.local_search import LOCAL_SEARCH_STRATEGIES


def save_experiment_json(payload: dict, output_dir: Path, filename: str) -> Path:
    """Salva configuração e resultados do experimento em arquivo JSON formatado."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / filename
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[Export] Resultado salvo em JSON: {out_path}")
    return out_path


def run_single(
    instance: ProblemInstance,
    p: int | None,
    grasp_max: int,
    alphas: list[float],
    local_search: str,
    bias_metric: str,
    bias_exponent: float,
    seed: int,
    load_factor: float = 1.0,
    tau: float = 0.20,
    uf_tag: str = "se",
    filter_metric: str = "none",
    top_k: int = 50,
    save_json: bool = True,
    output_dir: Path | None = None,
) -> None:

    p_calc = compute_server_dimensioning(load_factor, tau)
    p = p if p is not None else p_calc
    d_total = float(instance.demands.sum())
    capacity_q = tau * d_total

    bias_desc = "Uniforme (sem viés)" if bias_metric == "none" else f"{bias_metric} (gamma={bias_exponent})"
    print("=" * 64)
    print("  GRASP — Otimização de Alocação de Servidores (p-Mediana)")
    print("=" * 64)
    print(f"Instância:               {instance.name}")
    print(f"Total de nós (torres):   {instance.num_nodes}")
    print(f"Candidatos disponíveis:  {instance.num_candidates}")
    print(f"Servidores a alocar (p): {p}")
    print(f"Alphas (LRC):            {alphas}")
    print(f"Viés na LRC:             {bias_desc}")
    print(f"Busca Local (1-swap):    {local_search}")
    print(f"Iterações (GRASPMax):    {grasp_max}")
    print("-" * 64)

    result = grasp(
        instance=instance,
        p=p,
        grasp_max=grasp_max,
        alphas=alphas,
        local_search_strategy=local_search,
        node_weights=None if bias_metric == "none" else instance.centrality_scores[bias_metric],
        bias_exponent=bias_exponent,
        seed=seed,
        verbose=True,
    )

    print("=" * 64)
    print("=== RESULTADO GRASP (p-Mediana) ===")
    print(f"Melhor custo total (Latência RTT x População): {result.best_cost_ms:,.2f} ms·usuário")
    print(f"Latência média ponderada (RTT): {result.avg_latency_ms:.4f} ms ({result.avg_distance_km:.2f} km)")
    print(f"Índices internos dos servidores: {result.best_solution}")
    print(f"IDs reais das torres escolhidas: {result.server_node_ids}")
    print(f"Tempo total de execução: {result.elapsed_seconds:.2f} segundos")
    print("=" * 64)

    if save_json:
        now = datetime.now()
        ts = now.strftime("%Y%m%d_%H%M%S")
        run_id = f"{uf_tag}_p{p}_{bias_metric}_{local_search}_seed{seed}_{ts}"
        payload = {
            "run_id": run_id,
            "timestamp": now.isoformat(timespec="seconds"),
            "mode": "single",
            "instance": {
                "uf": uf_tag.upper(),
                "name": instance.name,
                "num_nodes": instance.num_nodes,
                "num_candidates": instance.num_candidates,
                "total_demand": d_total,
            },
            "config": {
                "p": p,
                "load_factor": load_factor,
                "tau": tau,
                "capacity_q": capacity_q,
                "grasp_max": grasp_max,
                "alphas": alphas,
                "local_search": local_search,
                "bias_metric": bias_metric,
                "bias_exponent": bias_exponent,
                "filter": filter_metric,
                "top_k": top_k,
                "seed": seed,
            },
            "results": {
                "best_cost_ms": result.best_cost_ms,
                "avg_latency_ms": result.avg_latency_ms,
                "avg_distance_km": result.avg_distance_km,
                "elapsed_seconds": result.elapsed_seconds,
                "best_solution_indices": [int(i) for i in result.best_solution],
                "server_node_ids": [int(i) for i in result.server_node_ids],
                "final_alpha_probs": result.final_alpha_probs,
                "iterations": result.iterations,
            },
        }
        out_dir = output_dir if output_dir is not None else Path("reports") / uf_tag / "grasp_results"
        save_experiment_json(payload, out_dir, f"grasp_{run_id}.json")


def run_benchmark(
    base_instance: ProblemInstance,
    grasp_max: int,
    alphas: list[float],
    bias_exponent: float,
    seed: int,
    uf_tag: str = "se",
    save_json: bool = True,
) -> None:
    """
    Executa uma bateria comparativa de testes comparando:
      - GRASP Uniforme sobre todos os nós
      - Biased GRASP (todos os nós, viés na LRC por centralidade)
      - Poda rígida Top-50 por Betweenness
    """
    print("=" * 108)
    print(f"  BATERIA DE TESTES COMPARATIVOS — GRASP vs. BIASED GRASP (p-Mediana / {base_instance.name})")
    print(f"  Parâmetros fixos: GRASPMax={grasp_max} | alphas={alphas} | gamma={bias_exponent} | seed={seed}")
    print("=" * 108)

    scenarios: list[tuple[str, ProblemInstance, int, str, str | None]] = [
        ("Completo (Uniforme)", base_instance, 5, "first", None),
        ("Completo (Uniforme)", base_instance, 10, "first", None),
    ]

    if base_instance.centrality_scores:
        for metric in ("betweenness", "degree", "closeness", "eigenvector"):
            scenarios.append((f"Biased ({metric})", base_instance, 5, "first", metric))
            scenarios.append((f"Biased ({metric})", base_instance, 10, "first", metric))

        inst_bet50 = filter_candidates_by_centrality(base_instance, metric="betweenness", top_k=50)
        scenarios.extend([
            ("Top-50 Betweenness", inst_bet50, 5, "first", None),
            ("Top-50 Betweenness", inst_bet50, 10, "first", None),
        ])

    header = (
        f"{'Cenário':<22} | {'Cand.':>5} | {'p':>2} | {'Busca':<5} | {'Viés':<11} | "
        f"{'Custo (ms·usu)':>15} | {'RTT (ms)':>9} | {'Dist (km)':>9} | {'Tempo (s)':>9}"
    )
    print(header)
    print("-" * len(header))

    scenarios_results: list[dict] = []
    for label, inst, p_val, ls_strategy, bias_m in scenarios:
        res = grasp(
            instance=inst,
            p=p_val,
            grasp_max=grasp_max,
            alphas=alphas,
            local_search_strategy=ls_strategy,
            node_weights=None if bias_m is None else inst.centrality_scores[bias_m],
            bias_exponent=bias_exponent,
            seed=seed,
            verbose=False,
        )
        bias_col = bias_m if bias_m is not None else "uniforme"
        print(
            f"{label:<22} | {inst.num_candidates:>5} | {p_val:>2} | {ls_strategy:<5} | {bias_col:<11} | "
            f"{res.best_cost_ms:>15,.2f} | {res.avg_latency_ms:>9.4f} | "
            f"{res.avg_distance_km:>9.2f} | {res.elapsed_seconds:>9.2f}"
        )
        scenarios_results.append({
            "scenario": label,
            "num_candidates": inst.num_candidates,
            "p": p_val,
            "local_search": ls_strategy,
            "bias_metric": bias_col,
            "best_cost_ms": res.best_cost_ms,
            "avg_latency_ms": res.avg_latency_ms,
            "avg_distance_km": res.avg_distance_km,
            "elapsed_seconds": res.elapsed_seconds,
            "best_solution_indices": [int(i) for i in res.best_solution],
            "server_node_ids": [int(i) for i in res.server_node_ids],
            "final_alpha_probs": res.final_alpha_probs,
            "iterations": res.iterations,
        })

    print("=" * 108)

    if save_json:
        now = datetime.now()
        ts = now.strftime("%Y%m%d_%H%M%S")
        run_id = f"{uf_tag}_gmax{grasp_max}_seed{seed}_{ts}"
        payload = {
            "run_id": run_id,
            "timestamp": now.isoformat(timespec="seconds"),
            "mode": "benchmark",
            "instance": {
                "uf": uf_tag.upper(),
                "name": base_instance.name,
                "num_nodes": base_instance.num_nodes,
                "total_demand": float(base_instance.demands.sum()),
            },
            "config": {
                "grasp_max": grasp_max,
                "alphas": alphas,
                "bias_exponent": bias_exponent,
                "seed": seed,
            },
            "scenarios": scenarios_results,
        }
        save_experiment_json(payload, Path("reports") / uf_tag / "grasp_results", f"benchmark_{run_id}.json")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execução e testes do GRASP / Biased GRASP para o problema da p-Mediana."
    )
    parser.add_argument("--uf", type=str, default="SE", help="Sigla da UF da instância .npz (ex: SE, MG, BR)")
    parser.add_argument("--mock", action="store_true", help="Usa instância sintética pré-definida (N=30)")
    parser.add_argument("--benchmark", action="store_true", help="Roda bateria comparativa de testes")
    parser.add_argument("--p", type=int, default=None, help="Número fixo de servidores (se omitido, usa ceil(load_factor / tau))")
    parser.add_argument("--load_factor", type=float, default=1.0, help="Fator de carga gamma > 0 (padrão: 1.0)")
    parser.add_argument("--tau", type=float, default=0.20, help="Fração de capacidade por servidor tau em (0, 1] (padrão: 0.20)")
    parser.add_argument("--grasp_max", type=int, default=10, help="Iterações do GRASP (padrão: 10)")
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.05, 0.1, 0.2, 0.3, 0.5],
        help="Lista de valores alpha da LRC para o GRASP Reativo (ex.: --alphas 0.1 0.2 0.3)",
    )
    parser.add_argument("--local_search",type=str,default="best",choices=list(LOCAL_SEARCH_STRATEGIES.keys()),
                        help="Estratégia de busca local 1-swap: 'best' ou 'first' (padrão: best)",)
    parser.add_argument("--bias_metric",type=str,default="none",choices=["none", *CENTRALITY_METRICS],
                        help="Métrica de centralidade para viés na seleção da LRC (padrão: none = uniforme)",
    )
    parser.add_argument("--bias_exponent",type=float,default=1.0,
                        help="Expoente gamma de intensidade do viés na LRC quando --bias_metric != none (padrão: 1.0)",
    )
    parser.add_argument("--filter",type=str,default="none",choices=["none", *CENTRALITY_METRICS],
                        help="Filtro rígido opcional de candidatos por centralidade de Redes Complexas",
    )
    parser.add_argument("--top_k", type=int, default=50, help="Quantidade de candidatos quando --filter != none")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória (padrão: 42)")
    parser.add_argument("--no_save", action="store_true", help="Não salva o JSON de resultados em reports/<uf>/grasp_results/")
    parser.add_argument("--output_dir", type=str, default=None, help="Diretório de saída dos JSONs (padrão: reports/<uf>/grasp_results)")
    args = parser.parse_args()

    uf_upper = args.uf.strip().upper()
    uf_tag = "mock" if args.mock else uf_upper.lower()
    instance = (
        generate_mock_instance(n=30, seed=args.seed)
        if args.mock
        else load_instance(f"data/processed/instance_{uf_tag}.npz", f"Instância ({uf_upper})")
    )

    if args.benchmark:
        run_benchmark(
            instance,
            grasp_max=args.grasp_max,
            alphas=args.alphas,
            bias_exponent=args.bias_exponent,
            seed=args.seed,
            uf_tag=uf_tag,
            save_json=not args.no_save,
        )
        return

    if args.filter != "none":
        instance = filter_candidates_by_centrality(instance, metric=args.filter, top_k=args.top_k)

    run_single(
        instance=instance,
        p=args.p,
        load_factor=args.load_factor,
        tau=args.tau,
        grasp_max=args.grasp_max,
        alphas=args.alphas,
        local_search=args.local_search,
        bias_metric=args.bias_metric,
        bias_exponent=args.bias_exponent,
        seed=args.seed,
        uf_tag=uf_tag,
        filter_metric=args.filter,
        top_k=args.top_k,
        save_json=not args.no_save,
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )


if __name__ == "__main__":
    main()
