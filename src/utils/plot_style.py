"""Configuração centralizada do estilo visual padrão das figuras do artigo (Liberation Sans, 22pt, #3F3F3FD8)."""
from __future__ import annotations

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
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_publication_figure(fig: plt.Figure, path: Path | str, dpi: int = 300) -> tuple[Path, Path]:
    """Salva a figura em formato vetorial (.pdf) e raster (.png, 300 DPI)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = p.with_suffix(".pdf")
    png_path = p.with_suffix(".png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=dpi)
    return pdf_path, png_path
