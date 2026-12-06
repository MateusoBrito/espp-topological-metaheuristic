from dataclasses import dataclass, field
import random
import time
import numpy as np

from src.metaheuristic.construction import construcao_gulosa_aleatoria
from src.metaheuristic.evaluator import evaluate, weighted_average
from src.metaheuristic.instance import ProblemInstance
from src.metaheuristic.local_search import LOCAL_SEARCH_STRATEGIES

@dataclass
class GRASPResult:
    """Resultado consolidado de uma execução do GRASP."""

    best_solution: list[int]
    server_node_ids: list[int]
    best_cost_ms: float
    avg_latency_ms: float
    avg_distance_km: float
    history: list[float]
    elapsed_seconds: float
    iterations: list[dict] = field(default_factory=list)
    final_alpha_probs: dict[str, float] = field(default_factory=dict)


def grasp(
    instance: ProblemInstance,
    p: int,
    grasp_max: int = 30,
    alphas: list[float] | None = None,
    local_search_strategy: str = "best",
    node_weights: np.ndarray | None = None,
    bias_exponent: float = 1.0,
    seed: int | None = None,
    verbose: bool = True,
) -> GRASPResult:
    """
    Orquestrador do Algoritmo GRASP (Básico e Biased GRASP orientado por centralidade):
      1. sbest <- inf
      2. iter <- 0
      3. while iter < GRASPMax do
      4.     s <- ConstrucaoGulosaAleatoria(alpha, node_weights, bias_exponent)
      5.     s <- BuscaLocal(s)
      6.     if f(s) < f(sbest) then sbest <- s
      7.     iter <- iter + 1
      8. return sbest

    Args:
        instance: Instância do problema (matrizes, demandas e candidatos).
        p: Número de servidores a alocar.
        grasp_max: Número máximo de iterações do GRASP.
        alphas: Conjunto discreto de valores candidatos para o parâmetro alpha da LRC
            (GRASP Reativo). Para GRASP com alpha fixo, passe uma lista com 1 elemento (ex.: [0.2]).
        local_search_strategy: Estratégia de busca local ('best' ou 'first').
        node_weights: Pesos para os nós, usados para viés na LRC.
        bias_exponent: Expoente gamma >= 0 que controla a intensidade do viés (padrão: 1.0).
        seed: Semente opcional para reprodutibilidade.
        verbose: Se True, imprime cada melhoria encontrada.
    """
    if local_search_strategy not in LOCAL_SEARCH_STRATEGIES:
        valid = ", ".join(LOCAL_SEARCH_STRATEGIES.keys())
        raise ValueError(f"Estratégia de busca local inválida: '{local_search_strategy}'. Opções: {valid}.")

    if not alphas:
        raise ValueError("A lista de alphas não pode estar vazia. Forneça ao menos um valor alpha para o GRASP.")

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    busca_local = LOCAL_SEARCH_STRATEGIES[local_search_strategy]
    cost_matrix = instance.latency_matrix_ms
    demands = instance.demands
    candidatos = instance.candidates

    sbest: list[int] = []
    f_sbest = float("inf")
    history: list[float] = []
    iterations: list[dict] = []

    alphas_len = len(alphas)
    probs = np.ones(alphas_len) / alphas_len  # Probabilidades uniformes para escolher alpha
    count_alphas_use = np.zeros(alphas_len, dtype=int)  # Contador de uso de cada alpha
    sums_alphas_cost = np.zeros(alphas_len, dtype=float)  # Soma dos custos para cada alpha

    inicio = time.time()
    for iteracao in range(grasp_max):
        # escolhendo alpha aleatoriamente se uma lista de alphas for fornecida
        alpha_idx = np.random.choice(alphas_len, p=probs)
        alpha = alphas[alpha_idx]

        s = construcao_gulosa_aleatoria(
            candidatos,
            p,
            alpha,
            cost_matrix,
            demands,
            node_weights=node_weights,
            bias_exponent=bias_exponent,
        )
        f_constr = evaluate(s, cost_matrix, demands)
        s = busca_local(s, candidatos, cost_matrix, demands)
        f_s = evaluate(s, cost_matrix, demands)

        if verbose:
            print(
                f"[GRASP] Iteração {iteracao + 1:3d}/{grasp_max} | alpha={alpha:.2f} | "
                f"Construção: {f_constr:,.2f} | Busca local: {f_s:,.2f} | Melhor: {min(f_s, f_sbest):,.2f}"
            )

        if f_s < f_sbest:
            f_sbest = f_s
            sbest = list(s)
            if verbose:
                print(
                    f"Novo melhor custo: {f_sbest:,.2f} ms·usuário"
                )

        count_alphas_use[alpha_idx] += 1
        sums_alphas_cost[alpha_idx] += f_s
        if (iteracao + 1) % 5 == 0 and f_sbest < float("inf"):
            q = np.zeros(alphas_len, dtype=float)
            for i in range(alphas_len):
                if count_alphas_use[i] > 0:
                    avg_cost = sums_alphas_cost[i] / count_alphas_use[i]
                    q[i] = f_sbest / avg_cost if avg_cost > 0 else 0.0
                else:
                    q[i] = 1.0 / alphas_len  # Se não usado, atribui probabilidade uniforme
            if q.sum() > 0:
                probs = q / q.sum()  # Normaliza para somar 1
                eps = 0.05
                probs = (1 - eps) * probs + eps / alphas_len  # Adiciona exploração

        history.append(f_sbest)
        iterations.append({
            "iteration": iteracao + 1,
            "alpha": float(alpha),
            "construction_cost_ms": float(f_constr),
            "local_search_cost_ms": float(f_s),
            "best_so_far_ms": float(f_sbest),
            "solution_node_ids": [int(instance.node_ids[idx]) for idx in s],
        })
    elapsed = time.time() - inicio

    avg_latency_ms = weighted_average(f_sbest, demands)
    total_dist_km = evaluate(sbest, instance.dist_matrix_km, demands)
    avg_distance_km = weighted_average(total_dist_km, demands)
    server_node_ids = [int(instance.node_ids[idx]) for idx in sbest]
    final_alpha_probs = {str(a): round(float(pr), 6) for a, pr in zip(alphas, probs)}

    return GRASPResult(
        best_solution=sbest,
        server_node_ids=server_node_ids,
        best_cost_ms=f_sbest,
        avg_latency_ms=avg_latency_ms,
        avg_distance_km=avg_distance_km,
        history=history,
        elapsed_seconds=elapsed,
        iterations=iterations,
        final_alpha_probs=final_alpha_probs,
    )


if __name__ == "__main__":
    from src.metaheuristic.run_experiments import main

    main()
