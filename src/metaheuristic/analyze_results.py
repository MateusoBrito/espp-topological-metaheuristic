import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.graph.plots import _extract_municipality_polygons, _load_ibge_geojson
from src.utils.plot_style import apply_nature_style, save_publication_figure

ORDERS = ["none", "degree", "betweenness", "closeness", "eigenvector"]
LABELS = {
    "none": "Uniforme",
    "degree": "Grau",
    "closeness": "Proximidade",
    "betweenness": "Intermediação",
    "eigenvector": "Autovetor",
}

def read_json_files(results_dir):
    """
    Reads all JSON files in the specified directory and returns a list of DataFrames.
    """
    runs_rows = []
    iters_rows = []

    for json_file in Path(results_dir).glob("*.json"):
        with open(json_file, "r") as f:
            data = json.load(f)

        inst = data.get("instance", {})
        cfg = data.get("config", {})
        res = data.get("results", {})

        # 1 linha por execução (para Tabela 1, boxplot de tempo, Wilcoxon...)
        runs_rows.append({
            "run_id": data["run_id"],
            "uf": inst["uf"],
            "num_nodes": inst["num_nodes"],
            "p": cfg["p"],
            "tau": cfg["tau"],
            "grasp_max": cfg["grasp_max"],
            "bias_metric": cfg["bias_metric"],
            "seed": cfg["seed"],
            "best_cost_ms": res["best_cost_ms"],
            "avg_latency_ms": res["avg_latency_ms"],
            "avg_distance_km": res["avg_distance_km"],
            "elapsed_seconds": res["elapsed_seconds"],
            "best_solution_indices": res.get("best_solution_indices", []),
            "server_node_ids": res.get("server_node_ids", []),
        })

        for it in res["iterations"]:
            iters_rows.append({
                "run_id": data["run_id"],
                "uf": inst["uf"],
                "bias_metric": cfg["bias_metric"],
                "seed": cfg["seed"],
                "iteration": it["iteration"],
                "alpha": it["alpha"],
                "construction_cost_ms": it["construction_cost_ms"],
                "local_search_cost_ms": it["local_search_cost_ms"],
                "best_so_far_ms": it["best_so_far_ms"],
            })

    return pd.DataFrame(runs_rows), pd.DataFrame(iters_rows)

def build_table_1(runs_df: pd.DataFrame) -> pd.DataFrame:
    base = runs_df[runs_df["bias_metric"] == "none"].sort_values("seed")
    base_time = base["elapsed_seconds"].mean()

    rows = []
    for m in ORDERS:
        sub = runs_df[runs_df["bias_metric"] == m].sort_values("seed")
        t_mean, t_std = sub["elapsed_seconds"].mean(), sub["elapsed_seconds"].std()
        delta_pct = 100 * (t_mean - base_time) / base_time

        if m == "none":
            p_val = None
        else:
            _, p_val = wilcoxon(sub["elapsed_seconds"], base["elapsed_seconds"])

        rows.append({
            "Variante": LABELS[m],
            "Melhor": f"{sub['best_cost_ms'].min():,.2f}",
            "Média ± DP": f"{sub['best_cost_ms'].mean():,.2f} ± {sub['best_cost_ms'].std():,.2f}",
            "Pior": f"{sub['best_cost_ms'].max():,.2f}",
            "RTT (ms)": f"{sub['avg_latency_ms'].mean():.4f}",
            "Tempo (s)": f"{t_mean:.2f} ± {t_std:.2f}",
            "Δ Tempo (%)": "—" if m == "none" else f"{delta_pct:+.1f}%",
            "p-valor": "—" if p_val is None else f"{p_val:.4f}",
        })
    return pd.DataFrame(rows)

def build_table_2(iters_df: pd.DataFrame) -> pd.DataFrame:
    global_best = iters_df["local_search_cost_ms"].min()
    rows = []
    for m in ORDERS:
        sub = iters_df[iters_df["bias_metric"] == m]
        hit_rate = 100.0 * (sub["local_search_cost_ms"] <= global_best + 1e-2).mean()
        gain_ls = 100.0 * ((sub["construction_cost_ms"] - sub["local_search_cost_ms"]) / sub["construction_cost_ms"]).mean()

        first_hits = (
            sub[sub["local_search_cost_ms"] <= global_best + 1e-2]
            .groupby("seed")["iteration"]
            .min()
        )

        rows.append({
            "Variante": LABELS[m],
            "Construção Média ± DP": f"{sub['construction_cost_ms'].mean():,.2f} ± {sub['construction_cost_ms'].std():,.2f}",
            "Pior Construção": f"{sub['construction_cost_ms'].max():,.2f}",
            "Redução BL (%)": f"{gain_ls:.2f}%",
            "Acerto Ótimo (%)": f"{hit_rate:.1f}%",
            "1ª Iter. Ótimo": f"{first_hits.mean():.2f} (máx {int(first_hits.max())})",
        })
    return pd.DataFrame(rows)


def _read_graph_geometry(graph_path: Path, include_edges: bool = True):
    """Lê posições dos nós e (opcionalmente) arestas Waxman/Fallback do .graphml em streaming."""
    lat_key = lon_key = tipo_key = None
    pos: dict[int, tuple[float, float]] = {}
    waxman_segs: list[list[tuple[float, float]]] = []
    fallback_segs: list[list[tuple[float, float]]] = []

    for _, elem in ET.iterparse(graph_path, events=("end",)):
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag == "key":
            owner = elem.attrib.get("for")
            name = elem.attrib.get("attr.name")
            if owner == "node" and name == "latitude":
                lat_key = elem.attrib.get("id")
            elif owner == "node" and name == "longitude":
                lon_key = elem.attrib.get("id")
            elif owner == "edge" and name == "tipo":
                tipo_key = elem.attrib.get("id")
        elif tag == "node":
            nid = int(elem.attrib["id"])
            lat = lon = None
            for child in elem:
                if child.tag.rsplit("}", 1)[-1] == "data":
                    k = child.attrib.get("key")
                    if k == lat_key and child.text:
                        lat = float(child.text)
                    elif k == lon_key and child.text:
                        lon = float(child.text)
            if lat is not None and lon is not None:
                pos[nid] = (lon, lat)
            elem.clear()
        elif tag == "edge":
            if not include_edges:
                break
            u = int(elem.attrib["source"])
            v = int(elem.attrib["target"])
            if u in pos and v in pos:
                tipo = None
                for child in elem:
                    if child.tag.rsplit("}", 1)[-1] == "data" and child.attrib.get("key") == tipo_key:
                        tipo = child.text
                seg = [pos[u], pos[v]]
                if tipo == "fallback_mais_proxima":
                    fallback_segs.append(seg)
                else:
                    waxman_segs.append(seg)
            elem.clear()

    return pos, waxman_segs, fallback_segs


def _resolve_server_municipalities(
    server_node_ids: list[int],
    pos: dict[int, tuple[float, float]],
    uf_upper: str,
) -> dict[int, str]:
    """Identifica o município (IBGE) de cada servidor a partir de suas coordenadas (lon, lat)."""
    pop_path = Path("data/raw/POP2026_20261029.xlsx")
    if not pop_path.exists():
        return {}
    pop = pd.read_excel(pop_path, sheet_name=1, skiprows=1).dropna(subset=["COD. UF", "COD. MUNIC"])
    cod_to_name = {
        f"{int(u):02d}{int(m):05d}": str(n).strip()
        for u, m, n in zip(pop["COD. UF"], pop["COD. MUNIC"], pop["NOME DO MUNICÍPIO"])
    }
    polys = _extract_municipality_polygons(_load_ibge_geojson(), uf_filter=uf_upper)
    result: dict[int, str] = {}
    for nid in server_node_ids:
        pt = pos.get(nid)
        if pt is None:
            continue
        for cod, ring in polys:
            if MplPath(ring).contains_point(pt):
                result[nid] = cod_to_name.get(cod, cod)
                break
    return result


def compute_server_coverage(runs_df: pd.DataFrame):
    """Calcula qual servidor atende cada nó e retorna Tabela 3 (carga/demanda/município) + atribuição."""
    best_row = runs_df.loc[runs_df["best_cost_ms"].idxmin()]
    uf_upper = str(best_row["uf"]).upper()
    uf_lower = uf_upper.lower()
    tau = float(best_row["tau"])
    srv_idx = [int(i) for i in best_row["best_solution_indices"]]
    srv_ids = [int(i) for i in best_row["server_node_ids"]]

    npz = np.load(f"data/processed/instance_{uf_lower}.npz")
    dist = npz["dist_matrix"]
    demands = npz["demands"]
    node_ids = npz["node_ids"]

    d_total = float(demands.sum())
    q_cap = tau * d_total
    sub = dist[srv_idx]
    owner = np.argmin(sub, axis=0)

    del dist, npz
    pos, _, _ = _read_graph_geometry(Path(f"data/processed/grafo_{uf_lower}.graphml"), include_edges=False)
    city_by_nid = _resolve_server_municipalities(srv_ids, pos, uf_upper)

    raw = []
    for k, nid in enumerate(srv_ids):
        mask = owner == k
        d_srv = float(demands[mask].sum())
        avg_km = float((demands[mask] * sub[k, mask]).sum() / d_srv) if d_srv > 0 else 0.0
        raw.append({
            "orig_k": k,
            "node_id": nid,
            "city": city_by_nid.get(nid, "—"),
            "n_nodes": int(mask.sum()),
            "pct_nodes": 100.0 * int(mask.sum()) / len(node_ids),
            "demand": d_srv,
            "pct_demand": 100.0 * d_srv / d_total,
            "load_ratio": d_srv / q_cap if q_cap > 0 else 0.0,
            "avg_km": avg_km,
            "avg_rtt_ms": avg_km / 100.0,
        })

    ordered = sorted(raw, key=lambda r: r["demand"], reverse=True)
    rank_map = {r["orig_k"]: rank for rank, r in enumerate(ordered)}
    assignment = {int(nid): rank_map[int(k)] for nid, k in zip(node_ids, owner)}

    table_rows = [
        {
            "Servidor": f"S{rank + 1}",
            "Município": r["city"],
            "ID Torre": r["node_id"],
            "Estações": f"{r['n_nodes']:,} ({r['pct_nodes']:.1f}%)",
            "Demanda": f"{r['demand']:,.1f} ({r['pct_demand']:.1f}%)",
            "Carga (D/Q)": f"{r['load_ratio']:.2f}x",
            "RTT Médio (ms)": f"{r['avg_rtt_ms']:.4f}",
            "Dist. Média (km)": f"{r['avg_km']:.2f}",
        }
        for rank, r in enumerate(ordered)
    ]
    return pd.DataFrame(table_rows), ordered, assignment


def plot_server_coverage_map(
    runs_df: pd.DataFrame,
    ordered_servers: list[dict],
    assignment: dict[int, int],
    figures_dir: Path,
) -> Path:
    """Plota o grafo de cobertura por servidor no estilo Nature (paleta NPG, fundo estadual sutil, sem legenda)."""
    apply_nature_style()

    best_row = runs_df.loc[runs_df["best_cost_ms"].idxmin()]
    uf_upper = str(best_row["uf"]).upper()
    uf_lower = uf_upper.lower()

    pos, waxman_segs, fallback_segs = _read_graph_geometry(Path(f"data/processed/grafo_{uf_lower}.graphml"))
    all_edges = waxman_segs + fallback_segs
    polys = _extract_municipality_polygons(_load_ibge_geojson(), uf_filter=uf_upper)
    rings = [ring for _, ring in polys]

    # Paleta editorial inspirada na Nature (NPG) com alto contraste
    npg_palette = ["#3C5488", "#E64B35", "#00A087", "#D9822B", "#7A5195"]
    is_large = len(pos) > 5000

    fig, ax = plt.subplots(figsize=(11, 10.5))

    # 1. Contorno suave dos municípios ao fundo para ancorar o grafo geograficamente
    if rings:
        ax.add_collection(
            PolyCollection(
                rings,
                facecolors="#F7F8FA",
                edgecolors="#D0D7DE",
                linewidths=0.22 if len(rings) > 200 else 0.45,
                zorder=0,
                rasterized=True,
            )
        )

    # 2. Arestas do grafo em cinza com leve destaque
    if all_edges:
        ax.add_collection(
            LineCollection(
                all_edges,
                colors="#8C96A0",
                linewidths=0.26 if is_large else 0.85,
                alpha=0.22 if is_large else 0.38,
                zorder=1,
                rasterized=True,
            )
        )

    # 3. Vértices menores coloridos por servidor + círculos dos servidores (S1..Sp)
    for rank, srv in enumerate(ordered_servers):
        color = npg_palette[rank % len(npg_palette)]
        xs = [pos[nid][0] for nid, r in assignment.items() if r == rank and nid in pos]
        ys = [pos[nid][1] for nid, r in assignment.items() if r == rank and nid in pos]
        ax.scatter(
            xs,
            ys,
            s=5 if is_large else 24,
            c=color,
            alpha=0.80 if is_large else 0.88,
            linewidths=0,
            zorder=3,
            rasterized=True,
        )
        sx, sy = pos[srv["node_id"]]
        ax.scatter([sx], [sy], s=420, marker="o", c="white", alpha=0.92, linewidths=0, zorder=5)
        ax.scatter(
            [sx],
            [sy],
            s=280,
            marker="o",
            c=color,
            edgecolors="#2B3035",
            linewidths=1.4,
            zorder=6,
        )
        ax.text(
            sx,
            sy,
            f"S{rank + 1}",
            color="white",
            fontsize=9.5,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=7,
        )

    ax.set_title(
        f"Áreas de Cobertura por Servidor — {uf_upper}\n"
        f"(p = {len(ordered_servers)} | Capacidade nominal τ = {100 * float(best_row['tau']):.0f}%)",
        pad=14,
    )
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.margins(0.04)

    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = figures_dir / f"mapa_cobertura_servidores_{uf_lower}.pdf"
    pdf_path, _ = save_publication_figure(fig, out_path, dpi=300)
    plt.close(fig)
    print(f"[Plot] Mapa de cobertura por servidor salvo em: {pdf_path}")
    return pdf_path


def main():
    parser = argparse.ArgumentParser(description="Analyze results from metaheuristic experiments.")
    parser.add_argument("--results_dir", type=str, default="reports/mg/grasp_results_1", help="Directory containing the results JSON files")
    parser.add_argument("--output_dir", type=str, default="reports/etapa3_analysis/tables", help="Directory to save the output tables")
    parser.add_argument("--figures_dir", type=str, default="reports/etapa3_analysis/figures", help="Directory to save the output figures")
    args = parser.parse_args()

    runs_df, iters_df = read_json_files(args.results_dir)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    uf = runs_df["uf"].iloc[0].lower()

    t1 = build_table_1(runs_df)
    t2 = build_table_2(iters_df)
    t3, ordered_servers, assignment = compute_server_coverage(runs_df)

    for name, tbl in [
        (f"tabela1_resumo_{uf}", t1),
        (f"tabela2_iteracoes_{uf}", t2),
        (f"tabela3_carga_servidores_{uf}", t3),
    ]:
        tbl.to_csv(out_dir / f"{name}.csv", index=False)
        tbl.to_latex(out_dir / f"{name}.tex", index=False, escape=True)
        print(f"\n=== {name} ===\n{tbl.to_string(index=False)}")

    plot_server_coverage_map(runs_df, ordered_servers, assignment, Path(args.figures_dir))

if __name__ == "__main__":
    main()