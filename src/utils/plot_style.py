"""Configuração centralizada do estilo visual padrão das figuras do artigo (Liberation Sans, 22pt, #3F3F3FD8)."""
from __future__ import annotations
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
logging.getLogger("fontTools").setLevel(logging.ERROR)

from pathlib import Path
import matplotlib.pyplot as plt

try:
    import seaborn as sns
except ImportError:
    sns = None


def apply_publication_style() -> None:
    """Applies the standard publication style and typography (Liberation Sans, 22pt, #3F3F3FD8)."""
    if sns is not None:
        sns.set_theme(
            style="white",
            font="Liberation Sans",
        )
    else:
        plt.style.use("default")
        plt.rcParams["axes.facecolor"] = "white"
        plt.rcParams["figure.facecolor"] = "white"

    plt.rcParams.update({
        "font.family": "Liberation Sans",
        "font.sans-serif": ["Liberation Sans"],
        "font.size": 22,
        "axes.titlesize": 22,
        "axes.labelsize": 22,
        "xtick.labelsize": 22,
        "ytick.labelsize": 22,
        "legend.fontsize": 20,
        "legend.title_fontsize": 22,
        "figure.titlesize": 22,
        "text.color": "#3F3F3FD8",
        "axes.labelcolor": "#3F3F3FD8",
        "xtick.color": "#3F3F3FD8",
        "ytick.color": "#3F3F3FD8",
        "axes.edgecolor": "#3F3F3FD8",
        "axes.linewidth": 1.5,
        "font.weight": 700,
        "axes.labelweight": 700,
        "axes.titleweight": 700,
        "figure.titleweight": 700,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
    })


# Paleta de cores inspirada em artigos da Nature (azul-aço, cinza-ardósia e vermelho referência)
NATURE_PALETTE = {
    "blue": "#1F77B4",
    "slate": "#526473",
    "red_ref": "#D62728",
    "gray_ref": "#7F8C8D",
    "text": "#2B3035",
}


def apply_nature_style() -> None:
    """
    Aplica o estilo minimalista padrão Nature mantendo exatamente a mesma fonte
    do restante do artigo (apply_publication_style: Liberation Sans, 22pt, #3F3F3FD8, peso 700),
    alterando apenas a estrutura dos eixos (sem bordas superior/direita, sem grade, ticks externos e legenda sem moldura).
    """
    apply_publication_style()
    plt.rcParams.update({
        "legend.frameon": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.grid": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 6.0,
        "ytick.major.size": 6.0,
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "xtick.minor.size": 3.5,
        "ytick.minor.size": 3.5,
        "xtick.minor.width": 1.0,
        "ytick.minor.width": 1.0,
    })


def save_publication_figure(
    fig: plt.Figure,
    path: Path | str,
    dpi: int = 300,
    save_png: bool = False,
) -> tuple[Path, Path | None]:
    """Salva a figura em formato vetorial (.pdf) e, opcionalmente, raster (.png)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = p.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")

    png_path = None
    if save_png:
        png_path = p.with_suffix(".png")
        fig.savefig(png_path, bbox_inches="tight", dpi=dpi)

    return pdf_path, png_path