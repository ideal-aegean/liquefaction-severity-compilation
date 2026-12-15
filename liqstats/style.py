"""Figure style (Springer Nature artwork specification) and output helpers.

119 mm wide (small-format column), Arial 7-8 pt, no titles in the artwork,
colour-blind-safe colours (Paul Tol) with markers or line styles carrying the
same distinction. Each figure is saved as a 600 dpi RGB TIFF (LZW) for
submission and a 300 dpi PNG preview. Every dash and minus sign is a plain
hyphen-minus, as in the manuscript.
"""
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from .data import FIGURES  # noqa: E402

MM = 1 / 25.4
W = 119 * MM

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0, "patch.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 600,
    "axes.unicode_minus": False,
})

BLUE, RED, GREEN, YELLOW, CYAN, PURPLE, GREY = (
    "#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB")
GRADE = ["#D9D9D9", "#FEC44F", "#EC7014", "#8C2D04"]   # grades 0-3
IDX_C = {"LPI": BLUE, "LSN": RED}


def panel(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=8,
            fontweight="bold", ha="right", va="bottom")


def save(fig, name):
    """figures/<name>.tif (600 dpi) and figures/<name>.png (300 dpi)."""
    FIGURES.mkdir(exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=600, facecolor="white",
                bbox_inches="tight", pad_inches=0.03)
    buf.seek(0)
    Image.open(buf).convert("RGB").save(FIGURES / f"{name}.tif",
                                        compression="tiff_lzw", dpi=(600, 600))
    fig.savefig(FIGURES / f"{name}.png", dpi=300, facecolor="white",
                bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  {name} written")
