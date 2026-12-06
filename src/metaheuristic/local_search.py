import numpy as np
from src.metaheuristic.evaluator import evaluate


def _precompute_closest_two(
    s: list[int],
    cost_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Para a solução atual s (tamanho p >= 2), pré-calcula em O(N * p):
      - best_pos[u]: posição (0..p-1) em s do servidor mais próximo do nó u;
      - d1[u]: menor custo de u até s;
      - d2[u]: segundo menor custo de u até s (usado quando s[best_pos[u]] é removido).
    """
    sub = cost_matrix[s]
    n = sub.shape[1]
    col_idx = np.arange(n)

    best_pos = np.argmin(sub, axis=0)
    d1 = sub[best_pos, col_idx].copy()

    sub[best_pos, col_idx] = np.inf
    d2 = sub.min(axis=0)

    return best_pos, d1, d2


def busca_local_best_improvement(
    s: list[int],
    candidatos: list[int],
    cost_matrix: np.ndarray,
    demands: np.ndarray,
    chunk_size: int = 256,
) -> list[int]:
    """
    Fase 2 do GRASP: Busca Local com Best Improvement na vizinhança 1-swap.
    Avalia todas as trocas possíveis entre um servidor ativo e um candidato inativo
    e adota a melhor troca global de cada iteração até atingir um ótimo local.
    """
    s = list(s)
    p = len(s)
    if p == 0:
        return s

    melhoria = True
    melhor_custo = evaluate(s, cost_matrix, demands)
    candidatos_set = set(candidatos)
    tol = 1e-12

    while melhoria:
        melhoria = False
        inativos = list(candidatos_set - set(s))
        if not inativos:
            break

        num_inativos = len(inativos)

        if p > 1:
            best_pos, d1, d2 = _precompute_closest_two(s, cost_matrix)
        else:
            best_pos = d1 = d2 = None

        melhor_troca: tuple[int, int] | None = None

        for i in range(p):
            base_min = None if p == 1 else np.where(best_pos == i, d2, d1)

            for start in range(0, num_inativos, chunk_size):
                end = min(start + chunk_size, num_inativos)
                chunk = cost_matrix[inativos[start:end]]
                if base_min is None:
                    custos = chunk @ demands
                else:
                    custos = np.minimum(base_min, chunk) @ demands

                idx_local = int(np.argmin(custos))
                custo_cand = float(custos[idx_local])
                if custo_cand < melhor_custo - tol:
                    melhor_custo = custo_cand
                    melhor_troca = (i, inativos[start + idx_local])
                    melhoria = True

        if melhoria and melhor_troca is not None:
            i_best, cand_best = melhor_troca
            s[i_best] = cand_best

    return s


def busca_local_first_improvement(
    s: list[int],
    candidatos: list[int],
    cost_matrix: np.ndarray,
    demands: np.ndarray,
    chunk_size: int = 128,
) -> list[int]:
    """
    Variação da Fase 2 do GRASP: Busca Local com First Improvement na vizinhança 1-swap.
    Aceita imediatamente a primeira troca que reduzir o custo total, acelerando a
    convergência em instâncias maiores.
    """
    s = list(s)
    p = len(s)
    if p == 0:
        return s

    melhoria = True
    melhor_custo = evaluate(s, cost_matrix, demands)
    candidatos_set = set(candidatos)
    tol = 1e-12

    while melhoria:
        melhoria = False
        inativos = list(candidatos_set - set(s))
        if not inativos:
            break

        num_inativos = len(inativos)

        if p > 1:
            best_pos, d1, d2 = _precompute_closest_two(s, cost_matrix)
        else:
            best_pos = d1 = d2 = None

        for i in range(p):
            base_min = None if p == 1 else np.where(best_pos == i, d2, d1)

            for start in range(0, num_inativos, chunk_size):
                end = min(start + chunk_size, num_inativos)
                chunk = cost_matrix[inativos[start:end]]
                if base_min is None:
                    custos = chunk @ demands
                else:
                    custos = np.minimum(base_min, chunk) @ demands

                improving = np.flatnonzero(custos < melhor_custo - tol)
                if improving.size > 0:
                    k = int(improving[0])
                    melhor_custo = float(custos[k])
                    s[i] = inativos[start + k]
                    melhoria = True
                    break

            if melhoria:
                break

    return s


LOCAL_SEARCH_STRATEGIES = {
    "best": busca_local_best_improvement,
    "first": busca_local_first_improvement,
}
