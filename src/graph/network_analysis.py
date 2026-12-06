"""Módulo de análise topológica e geração de gráficos de Redes Complexas (estilo Nature)."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import NullFormatter, ScalarFormatter
import networkx as nx
import numpy as np
import pandas as pd

try:
    from src.utils.plot_style import NATURE_PALETTE, apply_nature_style, save_publication_figure
except ImportError:
    from utils.plot_style import NATURE_PALETTE, apply_nature_style, save_publication_figure


def _save_figure(fig: plt.Figure, output_path: str | Path) -> None:
    """Salva a figura em formato vetorial (.pdf) e raster (.png, 300 DPI) no padrão de publicação."""
    pdf_path, png_path = save_publication_figure(fig, output_path, dpi=300)
    plt.close(fig)
    print(f"[Network Analysis] Gráfico salvo em: {png_path} e {pdf_path}")


def _sample_visual_markers(
    x: np.ndarray,
    y: np.ndarray,
    *,
    log_x: bool = False,
    log_y: bool = False,
    num_markers: int = 10,
) -> np.ndarray:
    """Seleciona índices visualmente equidistantes ao longo da curva (em escala linear ou log)."""
    if len(x) <= num_markers:
        return np.arange(len(x))

    tx = np.log10(x) if log_x else x.astype(float)
    ty = np.log10(y) if log_y else y.astype(float)

    dx_span = tx.max() - tx.min()
    dy_span = ty.max() - ty.min()
    nx_coord = (tx - tx.min()) / dx_span if dx_span > 0 else np.zeros_like(tx)
    ny_coord = (ty - ty.min()) / dy_span if dy_span > 0 else np.zeros_like(ty)

    ds = np.hypot(np.diff(nx_coord), np.diff(ny_coord))
    arc = np.concatenate(([0.0], np.cumsum(ds)))
    if arc[-1] == 0:
        return np.linspace(0, len(x) - 1, num_markers, dtype=int)

    targets = np.linspace(0.0, arc[-1], num_markers)
    idx = np.searchsorted(arc, targets)
    return np.unique(np.clip(idx, 0, len(x) - 1))


def _draw_nature_ccdf(
    ax: plt.Axes,
    values: np.ndarray | list[float],
    *,
    color: str = NATURE_PALETTE["slate"],
    curve_label: str = "CCDF empírica",
    log_x: bool = False,
    log_y: bool = False,
    show_mean: bool = True,
    mean_fmt: str = "{:.2f}",
    unit: str = "",
    legend_loc: str = "upper right",
) -> None:
    """
    Desenha uma curva CCDF no estilo Nature:
    - Linha contínua de espessura média (2.2pt) com marcadores circulares equidistantes
    - Linha vertical tracejada indicando a média da distribuição
    """
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return

    # u_vals guarda os valores únicos ordenados, counts guarda a frequência de cada valor
    u_vals, counts = np.unique(arr, return_counts=True) 
    # geq_counts calcula o número de elementos maiores ou iguais a cada valor único
    geq_counts = n - np.concatenate(([0], np.cumsum(counts)[:-1]))
    # coloca a CCDF em escala de probabilidade (0 a 1)
    ccdf = geq_counts / n

    # Se log_x for True, filtra os valores não positivos, pois não podem ser representados em escala logarítmica
    if log_x:
        valid = u_vals > 0
        u_vals = u_vals[valid]
        ccdf = ccdf[valid]

    if len(u_vals) == 0:
        return

    ax.plot(u_vals, ccdf, color=color, linewidth=2.2, label=curve_label, zorder=3)

    m_idx = _sample_visual_markers(u_vals, ccdf, log_x=log_x, log_y=log_y, num_markers=10)
    ax.plot(
        u_vals[m_idx],
        ccdf[m_idx],
        linestyle="none",
        marker="o",
        markersize=5.5,
        color=color,
        zorder=4,
    )

    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")

    if show_mean:
        mean_val = float(np.mean(arr))
        if not log_x or mean_val > 0:
            suffix = f" {unit}" if unit else ""
            ax.axvline(
                mean_val,
                color=NATURE_PALETTE["blue"],
                linestyle="--",
                linewidth=1.5,
                alpha=0.85,
                label=f"Média ({mean_fmt.format(mean_val)}{suffix})",
                zorder=2,
            )

    ax.legend(loc=legend_loc, frameon=False)


def plot_degree_ccdf(
    G: nx.Graph,
    output_path: str | Path,
    title: str = "CCDF — Distribuição de Graus das Estações",
) -> None:
    """Plota a distribuição acumulada complementar (CCDF) dos graus dos nós em escala log-log."""
    apply_nature_style()

    degrees = list(dict(G.degree()).values())
    fig, ax = plt.subplots(figsize=(10, 6.5))
    _draw_nature_ccdf(
        ax,
        degrees,
        curve_label="Grau das estações",
        log_x=True,
        log_y=True,
        mean_fmt="{:.1f}",
        legend_loc="lower left",
    )
    ax.set_xlabel("Grau da estação (k)")
    ax.set_ylabel(r"$P(K \geq k)$")
    ax.set_title(title, pad=12)

    _save_figure(fig, output_path)


def plot_clustering_coeficiente(
    G: nx.Graph,
    output_path: str | Path,
    title: str = "CCDF — Coeficiente de Clustering das Estações",
) -> None:
    """Plota a CCDF do coeficiente de clustering local das estações."""
    apply_nature_style()

    clustering_values = list(nx.clustering(G).values())
    fig, ax = plt.subplots(figsize=(10, 6.5))
    _draw_nature_ccdf(
        ax,
        clustering_values,
        curve_label="Clustering local",
        log_x=False,
        log_y=True,
        mean_fmt="{:.2f}",
    )
    ax.set_xlim(0, 1.03)
    ax.set_xlabel("Coeficiente de clustering (C)")
    ax.set_ylabel(r"$P(C \geq c)$")
    ax.set_title(title, pad=12)

    _save_figure(fig, output_path)


def plot_weight_edges(
    G: nx.Graph,
    output_path: str | Path,
    title: str = "CCDF — Distribuição de Distância dos Enlaces (km)",
) -> None:
    """Plota a CCDF das distâncias físicas (pesos em km) das arestas do grafo."""
    distancias = [float(dados["distance_km"]) for _, _, dados in G.edges(data=True) if "distance_km" in dados]

    if not distancias:
        print("[Network Analysis] Erro: Nenhum atributo 'weight'/'distance_km' encontrado nas arestas.")
        return

    apply_nature_style()

    max_x = float(np.max(distancias))
    fig, ax = plt.subplots(figsize=(10, 6.5))
    _draw_nature_ccdf(
        ax,
        distancias,
        curve_label="Distância dos enlaces",
        log_x=False,
        log_y=False,
        mean_fmt="{:.1f}",
        unit="km",
    )
    ax.set_xlim(0, max_x * 1.03)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel("Distância entre estações (km)")
    ax.set_ylabel(r"$P(D \geq d)$")
    ax.set_title(title, pad=12)

    _save_figure(fig, output_path)


def compute_centralities(G: nx.Graph) -> pd.DataFrame:
    """Calcula Grau, Proximidade, Intermediação e Autovetor e consolida em um DataFrame."""
    print("[Network Analysis] Calculando centralidades (Grau, Proximidade, Intermediação, Autovetor)...")
    deg_cent = nx.degree_centrality(G)
    closeness_cent = nx.closeness_centrality(G, distance="weight")
    bet_cent = nx.betweenness_centrality(G, weight="weight")
    eig_cent = nx.eigenvector_centrality(G, max_iter=1000, tol=1e-6)

    dados_centralidade = []
    for node, attrs in G.nodes(data=True):
        dados_centralidade.append({
            "node_id": node,
            "latitude": float(attrs.get("latitude", np.nan)),
            "longitude": float(attrs.get("longitude", np.nan)),
            "grau_absoluto": G.degree(node),
            "centralidade_grau": deg_cent[node],
            "centralidade_closeness": closeness_cent[node],
            "centralidade_betweeness": bet_cent[node],
            "centralidade_autovetor": eig_cent[node],
        })

    df_centralidades = (pd.DataFrame(dados_centralidade).reset_index(drop=True))
    print(f"[Network Analysis] Centralidades consolidadas para {len(df_centralidades):,} estações.")
    return df_centralidades


def plot_centralities(
    G: nx.Graph,
    report_dir: str | Path,
    scope_tag: str,
    scope_label: str,
    df_centralidades: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Plota as 4 centralidades das estações em duas visões complementares:
      1) Painel 2x2 com a CCDF de cada centralidade no estilo Nature (ccdf_centralidades_<uf>)
      2) Painel 2x2 com a distribuição geográfica das centralidades (mapa_centralidades_<uf>)
    """
    if df_centralidades is None:
        df_centralidades = compute_centralities(G)

    report_dir = Path(report_dir)
    apply_nature_style()

    metricas = [
        ("centralidade_grau", "Centralidade por Grau", r"$P(C_D \geq c)$", False, "{:.3f}", "upper right"),
        ("centralidade_closeness", "Centralidade por Proximidade (Closeness)", r"$P(C_C \geq c)$", False, "{:.4f}", "lower left"),
        ("centralidade_betweeness", "Centralidade por passagem (Betweeness)", r"$P(C_B \geq c)$", True, "{:.3f}", "upper right"),
        ("centralidade_autovetor", "Centralidade por Autovetor", r"$P(C_E \geq c)$", True, "{:.3f}", "lower left"),
    ]

    # --- 1. Painel 2x2 de CCDFs das Centralidades ---
    fig_ccdf, axes_ccdf = plt.subplots(2, 2, figsize=(19, 14))
    panel_letters = ["a", "b", "c", "d"]
    for ax, letter, (col, nome, ylabel, use_log_y, fmt, leg_loc) in zip(axes_ccdf.flat, panel_letters, metricas):
        vals = df_centralidades[col].values.astype(float)
        _draw_nature_ccdf(
            ax,
            vals,
            curve_label="CCDF empírica",
            log_x=False,
            log_y=use_log_y,
            mean_fmt=fmt,
            legend_loc=leg_loc,
        )
        max_v = float(vals.max())
        ax.set_xlim(0, max_v * 1.04 if max_v > 0 else 1.0)
        if not use_log_y:
            ax.set_ylim(-0.02, 1.03)
        ax.set_xlabel(nome)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{letter}   {nome}", loc="left", pad=10)

    fig_ccdf.suptitle(f"Distribuição das Centralidades ({scope_label})", y=0.98)
    fig_ccdf.tight_layout(rect=[0, 0, 1, 0.95], pad=1.8)
    _save_figure(fig_ccdf, report_dir / f"ccdf_centralidades_{scope_tag}.png")

    # --- 2. Painel 2x2 Espacial (Mapa Geográfico colorido por Centralidade) ---
    apply_nature_style()
    fig_map, axes_map = plt.subplots(2, 2, figsize=(20, 18))

    pos = {n: (float(d["longitude"]), float(d["latitude"])) for n, d in G.nodes(data=True)}
    segs = [[pos[u], pos[v]] for u, v in G.edges()]
    is_large = G.number_of_nodes() > 5000
    node_size = 4 if is_large else 28
    edge_alpha = 0.06 if is_large else 0.16

    for ax, letter, (col, nome, _, _, _, _) in zip(axes_map.flat, panel_letters, metricas):
        ax.add_collection(
            LineCollection(segs, colors="#9AA5B1", linewidths=0.35, alpha=edge_alpha, zorder=1, rasterized=True)
        )
        df_ord = df_centralidades.sort_values(by=col, ascending=True)
        sc = ax.scatter(
            df_ord["longitude"],
            df_ord["latitude"],
            c=df_ord[col],
            cmap="viridis",
            s=node_size,
            alpha=0.92,
            zorder=3,
            rasterized=True,
        )
        cbar = fig_map.colorbar(sc, ax=ax, fraction=0.04, pad=0.03)
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(labelsize=18)

        ax.set_title(f"{letter}   {nome}", loc="left", pad=10)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_aspect("equal")

    fig_map.suptitle(f"Distribuição Espacial das Centralidades ({scope_label})", y=0.98)
    fig_map.tight_layout(rect=[0, 0, 1, 0.95], pad=1.8)
    _save_figure(fig_map, report_dir / f"mapa_centralidades_{scope_tag}.png")

    return df_centralidades

def plot_assortativity(
    G: nx.Graph,
    output_path: str | Path,
    title: str = "Assortatividade e Correlação de Grau",
) -> None:
    """
    Plota a análise de assortatividade de grau em dois painéis estilo Nature/Barabási:
      a) Grau médio dos vizinhos k_nn(k) em log-log (log-binning + IC 95%, ajuste ~ k^mu e linha neutra <k²>/<k>)
      b) Matriz de probabilidade conjunta de graus nas extremidades das arestas (e_{k1, k2})
    """
    if G.number_of_edges() == 0:
        print("[Network Analysis] Aviso: Grafo sem arestas para cálculo de assortatividade.")
        return

    apply_nature_style()

    r_deg = float(nx.degree_assortativity_coefficient(G))
    knn_dict = nx.average_neighbor_degree(G)

    nodes = list(G.nodes())
    ks = np.array([G.degree(n) for n in nodes], dtype=float)
    knns = np.array([knn_dict[n] for n in nodes], dtype=float)

    valid = (ks > 0) & (knns > 0)
    ks = ks[valid]
    knns = knns[valid]

    # 1. Log-binning com intervalo de confiança de 95% (erro padrão da média em cada bin)
    k_min, k_max = float(ks.min()), float(ks.max())
    bins = np.logspace(np.log10(k_min), np.log10(k_max), 11)
    bin_k, bin_knn, bin_ci_low, bin_ci_high = [], [], [], []
    for i in range(len(bins) - 1):
        if i == len(bins) - 2:
            mask = (ks >= bins[i]) & (ks <= bins[i + 1])
        else:
            mask = (ks >= bins[i]) & (ks < bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            mean_val = float(knns[mask].mean())
            se_val = float(knns[mask].std(ddof=1) / np.sqrt(cnt)) if cnt > 1 else 0.0
            bin_k.append(float(ks[mask].mean()))
            bin_knn.append(mean_val)
            bin_ci_low.append(max(mean_val - 1.96 * se_val, mean_val * 0.2))
            bin_ci_high.append(mean_val + 1.96 * se_val)

    bin_k_arr = np.asarray(bin_k)
    bin_knn_arr = np.asarray(bin_knn)
    ci_low_arr = np.asarray(bin_ci_low)
    ci_high_arr = np.asarray(bin_ci_high)

    # 2. Ajuste em lei de potência k_nn(k) = a * k^mu sobre as médias por grau k
    unique_k = np.unique(ks)
    mean_knn_k = np.array([knns[ks == k].mean() for k in unique_k])
    if len(unique_k) >= 2:
        mu, log_a = np.polyfit(np.log10(unique_k), np.log10(mean_knn_k), 1)
    else:
        mu, log_a = 0.0, float(np.log10(mean_knn_k[0]))
    k_fit = np.logspace(np.log10(k_min), np.log10(k_max), 100)
    knn_fit = (10.0 ** log_a) * (k_fit ** mu)

    # 3. Expectativa analítica de rede neutra (modelo de configuração: <k²>/<k>)
    knn_neutro = float(np.mean(ks ** 2) / np.mean(ks))

    # 4. Matriz simétrica de correlação conjunta e_{k1, k2}
    k_max_int = int(k_max)
    n_bins_mat = min(20, max(5, k_max_int))
    edges_mat = np.linspace(0.5, k_max_int + 0.5, n_bins_mat + 1)
    u_degs = [G.degree(u) for u, v in G.edges()]
    v_degs = [G.degree(v) for u, v in G.edges()]
    all_k1 = np.asarray(u_degs + v_degs, dtype=float)
    all_k2 = np.asarray(v_degs + u_degs, dtype=float)
    hist_2d, _, _ = np.histogram2d(all_k1, all_k2, bins=[edges_mat, edges_mat])
    e_ij = hist_2d / hist_2d.sum() if hist_2d.sum() > 0 else hist_2d

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19, 7.8))

    # --- Painel a: Correlação k_nn(k) em escala log-log ---
    is_large = len(ks) > 5000
    ax1.scatter(
        ks,
        knns,
        color="#9AA5B1",
        s=6 if is_large else 22,
        alpha=0.18 if is_large else 0.32,
        zorder=1,
        rasterized=True,
        label="Estações",
    )
    ax1.fill_between(
        bin_k_arr,
        ci_low_arr,
        ci_high_arr,
        color=NATURE_PALETTE["blue"],
        alpha=0.18,
        linewidth=0,
        zorder=2,
    )
    ax1.plot(
        bin_k_arr,
        bin_knn_arr,
        color=NATURE_PALETTE["blue"],
        linewidth=2.2,
        marker="o",
        markersize=6.5,
        zorder=4,
        label="Média log-bin (IC 95%)",
    )
    ax1.plot(
        k_fit,
        knn_fit,
        color=NATURE_PALETTE["slate"],
        linestyle="-.",
        linewidth=2.2,
        zorder=5,
        label=rf"Ajuste $\sim k^{{{mu:.2f}}}$ ($r = {r_deg:.2f}$)",
    )
    ax1.axhline(
        knn_neutro,
        color=NATURE_PALETTE["red_ref"],
        linestyle="--",
        linewidth=1.6,
        alpha=0.85,
        zorder=3,
        label=rf"Rede neutra ($\langle k^2 \rangle / \langle k \rangle = {knn_neutro:.1f}$)",
    )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    # Mantém rótulos numéricos limpos no eixo Y quando o intervalo cobre poucas ordens de grandeza
    y_ticks_candidates = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000], dtype=float)
    y_lo, y_hi = float(knns.min()) * 0.75, max(float(knns.max()), knn_neutro) * 1.25
    ax1.set_ylim(y_lo, y_hi)
    valid_yticks = y_ticks_candidates[(y_ticks_candidates >= y_lo) & (y_ticks_candidates <= y_hi)]
    if len(valid_yticks) >= 3:
        ax1.set_yticks(valid_yticks)
        ax1.yaxis.set_major_formatter(ScalarFormatter())
        ax1.yaxis.set_minor_formatter(NullFormatter())

    ax1.set_xlabel("Grau da estação (k)")
    ax1.set_ylabel(r"Grau médio dos vizinhos $k_{nn}(k)$")
    ax1.set_title("a   Correlação de Vizinhança", loc="left", pad=12)
    leg = ax1.legend(loc="lower right", frameon=True, fontsize=17)
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_alpha(0.88)
    leg.get_frame().set_edgecolor("none")

    # --- Painel b: Matriz conjunta e_{k1, k2} ---
    im = ax2.imshow(
        e_ij,
        origin="lower",
        extent=[0.5, k_max_int + 0.5, 0.5, k_max_int + 0.5],
        cmap="Blues",
        aspect="equal",
        interpolation="nearest",
    )
    ax2.plot(
        [0.5, k_max_int + 0.5],
        [0.5, k_max_int + 0.5],
        color=NATURE_PALETTE["red_ref"],
        linestyle="--",
        linewidth=1.4,
        alpha=0.75,
    )
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=18)
    cbar.set_label(r"Probabilidade $e_{k_1, k_2}$")
    ax2.set_xlabel(r"Grau $k_2$")
    ax2.set_ylabel(r"Grau $k_1$")
    ax2.set_title(r"b   Matriz de Correlação ($e_{k_1, k_2}$)", loc="left", pad=12)

    fig.suptitle(f"{title} — r = {r_deg:.3f}", y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.93], pad=1.8)
    _save_figure(fig, output_path)


# ------------------------------------------------------------------------------
# Próximas funções de plotagem de Redes Complexas (mesmo padrão de assinatura):
#   - plot_robustness(G: nx.Graph, output_path: str | Path, title: str = ...) -> None
#   - plot_louvain_communities(G: nx.Graph, output_path: str | Path, demands: np.ndarray | None = None, ...) -> None
# ------------------------------------------------------------------------------


def generate_network_analysis_plots(
    G: nx.Graph,
    scope_tag: str,
    scope_label: str,
    demands: np.ndarray | None = None,
) -> None:
    """Orquestra a geração de todos os gráficos de Redes Complexas em reports/<uf>/network_analysis/."""
    report_dir = Path("reports") / scope_tag / "network_analysis"
    report_dir.mkdir(parents=True, exist_ok=True)

    plot_degree_ccdf(G,output_path=report_dir / f"ccdf_grau_{scope_tag}.png",title=f"Distribuição de Graus ({scope_label})",)
    plot_clustering_coeficiente(G,output_path=report_dir / f"ccdf_clustering_{scope_tag}.png",title=f"Coeficiente de Clustering ({scope_label})",)
    plot_weight_edges(G,output_path=report_dir / f"ccdf_distancias_{scope_tag}.png",title=f"Distância dos Enlaces ({scope_label})",)
    df_centralidades = plot_centralities(G,report_dir=report_dir,scope_tag=scope_tag,scope_label=scope_label,)
    csv_path = report_dir / f"centralidades_{scope_tag}.csv"
    df_centralidades.to_csv(csv_path, index=False)
    print(f"[Network Analysis] Tabela de centralidades salva em: {csv_path}")

    plot_assortativity(G,output_path=report_dir / f"assortatividade_{scope_tag}.png",title=f"Assortatividade de Grau ({scope_label})",)

    return df_centralidades
