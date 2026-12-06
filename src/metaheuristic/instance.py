from dataclasses import dataclass, field, replace
from pathlib import Path
import numpy as np
import math
from src.metaheuristic.evaluator import km_to_rtt_ms

CENTRALITY_METRICS = ("betweenness", "degree", "closeness", "eigenvector")


@dataclass
class ProblemInstance:
    """Representa uma instância do problema da p-Mediana (Edge Server Placement)."""

    name: str
    dist_matrix_km: np.ndarray
    latency_matrix_ms: np.ndarray
    demands: np.ndarray
    node_ids: list[int]
    candidates: list[int]
    centrality_scores: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def num_candidates(self) -> int:
        return len(self.candidates)

def generate_mock_instance(n: int = 30, seed: int = 42) -> ProblemInstance:
    """Gera uma instância sintética pré-definida para testes rápidos e validação."""
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0, 50, size=(n, 2))
    diff = coords[:, None, :] - coords[None, :, :]
    dist_matrix = np.linalg.norm(diff, axis=-1)
    demands = rng.uniform(10, 100, size=n)
    latency_matrix = km_to_rtt_ms(dist_matrix)

    return ProblemInstance(
        name=f"Mock Sintético (N={n})",
        dist_matrix_km=dist_matrix,
        latency_matrix_ms=latency_matrix,
        demands=demands,
        node_ids=list(range(n)),
        candidates=list(range(n)),
    )

def compute_server_dimensioning(
    load_factor: float = 1.0,
    tau: float = 0.20,
) -> tuple[float, float, int]:
    """
    Calcula (D_total, Q, p) segundo Q = tau * D_total e p = cel(load_factor/tau).
    """
    if load_factor <= 0:
        raise ValueError(f"load_factor (gamma) deve ser > 0, recebido: {load_factor}")
    if not (0 < tau <= 1.0):
        raise ValueError(f"tau deve estar em [0,1], recebido: {tau}")
    p = math.ceil(load_factor / tau)
    return p

def load_instance(
    npz_path: str,
    name: str
):
    data = np.load(npz_path)
    dist_matrix = data["dist_matrix"]
    demands = data["demands"]
    node_ids = data["node_ids"].tolist()

    centralities = {}
    for key in ("betweenness", "degree", "closeness", "eigenvector"):
        raw = data[key]
        span = float(raw.max() - raw.min())
        centralities[key] = (raw - raw.min()) / span if span > 0 else np.ones_like(raw)

    return ProblemInstance(
        name=name,
        dist_matrix_km=dist_matrix,
        latency_matrix_ms=km_to_rtt_ms(dist_matrix),
        demands=demands,
        node_ids=node_ids,
        candidates=list(range(len(node_ids))),
        centrality_scores=centralities,
    )

def filter_candidates_by_centrality(
    instance: ProblemInstance,
    metric: str = "betweenness",
    top_k: int = 50,
) -> ProblemInstance:
    """
    Aplica a filtragem topológica de Redes Complexas sobre o espaço de busca,
    retornando uma nova instância restrita aos top_k nós mais centrais.

    Args:
        instance: Instância original (deve conter o grafo NetworkX).
        metric: Métrica de centralidade ('betweenness', 'degree', 'closeness', 'eigenvector').
        top_k: Quantidade de nós candidatos a manter.
    """
    if not instance.centrality_scores:
        raise ValueError("A filtragem por centralidade requer centrality_scores carregados na instância.")
    
    metric_key = metric.strip().lower()
    scores = instance.centrality_scores[metric_key]
    k = min(top_k, instance.num_nodes)
    filtered_candidates = np.argsort(scores)[::-1][:k].tolist()

    return replace(
        instance,
        name=f"{instance.name} [Top-{k} {metric_key}]",
        candidates=filtered_candidates,
    )
