import random
import numpy as np


def construcao_gulosa_aleatoria(
    candidatos: list[int],
    p: int,
    alpha: float,
    cost_matrix: np.ndarray,
    demands: np.ndarray,
    node_weights: np.ndarray | None = None,
    bias_exponent: float = 1.0,
    eps: float = 1e-3,
) -> list[int]:
    """
    Fase 1 do GRASP: Construção Gulosa Aleatorizada usando LRC por valor, com suporte
    a viés topológico na escolha dentro da LRC (Biased GRASP — Opção A).

    A cada passo até |S| = p:
      1. Avalia o custo marginal f(S U {u}) para todos os candidatos disponíveis u.
      2. Forma a LRC pelo corte padrão controlado por alpha:
             limite = c_min + alpha * (c_max - c_min)
             LRC = { u | f(S U {u}) <= limite }
      3. Escolhe um elemento da LRC:
         - Sem viés (node_weights=None ou bias_exponent <= 0): sorteio uniforme.
         - Com viés topológico: sorteio ponderado proporcional a (phi(u) + eps) ** bias_exponent,
           dando maior probabilidade aos nós mais centrais sem excluir nós periféricos.

    Args:
        candidatos: Índices dos nós candidatos a receber servidores (ex.: todos os N nós).
        p: Quantidade de servidores a alocar.
        alpha: Parâmetro de aleatoriedade da LRC (0 = guloso puro, 1 = totalmente aleatório).
        cost_matrix: Matriz (N x N) de custos (latência em ms).
        demands: Vetor de demandas populacionais (N,).
        node_weights: Vetor opcional (N,) de centralidades normalizadas em [0, 1].
        bias_exponent: Expoente gamma >= 0 que controla a intensidade do viés (padrão: 1.0).
        eps: Piso positivo pequeno para evitar peso nulo em nós periféricos (padrão: 1e-3).

    Returns:
        Lista com os p índices dos servidores escolhidos.
    """
    if p > len(candidatos):
        raise ValueError(f"p={p} é maior que o número de candidatos disponíveis ({len(candidatos)}).")
    if p <= 0:
        return []

    s: list[int] = []
    avail = list(candidatos)
    current_min_cost: np.ndarray | None = None
    use_bias = node_weights is not None and bias_exponent > 0.0

    while len(s) < p:
        # Avaliação incremental vetorizada em blocos de f(S U {u}) para todos os u em avail
        num_avail = len(avail)
        custos_arr = np.empty(num_avail, dtype=float)
        for start in range(0, num_avail, 256):
            end = min(start + 256, num_avail)
            chunk = cost_matrix[avail[start:end]]
            if current_min_cost is None:
                custos_arr[start:end] = chunk @ demands
            else:
                custos_arr[start:end] = np.minimum(current_min_cost, chunk) @ demands

        c_min = float(custos_arr.min())
        c_max = float(custos_arr.max())
        limite = c_min + alpha * (c_max - c_min)

        lrc_indices = np.flatnonzero(custos_arr <= limite + 1e-12)
        lrc = [avail[int(idx)] for idx in lrc_indices]

        if use_bias:
            pesos_lrc = [(float(node_weights[cand]) + eps) ** bias_exponent for cand in lrc]
            escolhido = random.choices(lrc, weights=pesos_lrc, k=1)[0]
        else:
            escolhido = random.choice(lrc)

        s.append(escolhido)
        avail.remove(escolhido)

        if current_min_cost is None:
            current_min_cost = cost_matrix[escolhido].copy()
        else:
            current_min_cost = np.minimum(current_min_cost, cost_matrix[escolhido])

    return s
