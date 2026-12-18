"""Publication-quality figure helpers for self-contained notebooks.

Embed this cell (identically) in every volume before the first plotting cell.
Cross-platform CJK font chain + colorblind-safe palette + quality gates.
No project-specific names: configure SEMANTIC_COLORS for your domain.
"""
import io
import pathlib
import platform
import warnings

import matplotlib.pyplot as plt
from matplotlib import font_manager
from IPython.display import Image, display

# --- Cross-platform CJK font chain (runtime picks the first registered) ---
_CJK_CANDIDATES = [
    "PingFang SC", "Heiti SC",                      # macOS
    "Microsoft YaHei",                              # Windows
    "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Micro Hei",  # Linux
    "Arial Unicode MS",                             # broad fallback
]
_FONT_FILES = {
    "Darwin": ["/System/Library/Fonts/PingFang.ttc",
               "/System/Library/Fonts/STHeiti Light.ttc",
               "/Library/Fonts/Arial Unicode.ttf"],
    "Windows": ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"],
    "Linux": ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"],
}
_INSTALL_HINT = {
    "Darwin": "CJK fonts ship with macOS; if missing, install PingFang/Heiti.",
    "Windows": "Install Microsoft YaHei (ships with zh Windows) or Noto Sans CJK.",
    "Linux": "sudo apt-get install fonts-noto-cjk  (or wqy-microhei)",
}


def _ensure_cjk_font() -> str:
    avail = {f.name for f in font_manager.fontManager.ttflist}
    for name in _CJK_CANDIDATES:
        if name in avail:
            return name
    for p in _FONT_FILES.get(platform.system(), []):
        if pathlib.Path(p).exists():
            try:
                font_manager.fontManager.addfont(p)
                return font_manager.FontProperties(fname=p).get_name()
            except Exception:
                continue
    warnings.warn("No CJK font found. " + _INSTALL_HINT.get(platform.system(), "")
                  + " Figure quality gate will fail until installed.")
    return "DejaVu Sans"


# --- Okabe-Ito colorblind-safe palette; configure semantics for your domain ---
OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442",
             "#0072B2", "#D55E00", "#CC79A7", "#000000"]
SERIES_COLORS = OKABE_ITO[:7]          # ordered series (methods, tiers, ...)
SEMANTIC_COLORS = {                    # example semantics — rename for your domain
    "category_a": "#D55E00",
    "category_b": "#009E73",
    "category_c": "#0072B2",
    "input": "#4D4D4D",
    "flagged": "#F0E442",
    "removed": "#000000",              # use with x-marker/hatch, never color alone
}


def pub_style() -> str:
    """Apply the shared publication style; returns the selected CJK font name."""
    cjk = _ensure_cjk_font()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [cjk, "PingFang SC", "Heiti SC", "Microsoft YaHei",
                            "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 150, "savefig.dpi": 200,
        "figure.constrained_layout.use": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#333333", "axes.labelcolor": "#111111",
        "xtick.color": "#333333", "ytick.color": "#333333",
        "axes.grid": True, "grid.color": "#DDDDDD",
        "grid.linewidth": 0.6, "grid.alpha": 0.7, "axes.axisbelow": True,
        "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
        "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 1.8,
    })
    return cjk


def finish_ax(ax, grid_axis: str = "y"):
    ax.grid(axis=grid_axis, color="#DDDDDD", linewidth=0.6, alpha=0.7)
    ax.grid(axis=("x" if grid_axis == "y" else "y"), visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def show_fig(fig, dpi: int = 200):
    """Backend-independent embedding at uniform dpi."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    display(Image(data=buf.getvalue()))


def assert_no_glyph_warnings(fig):
    """Quality gate: fail loudly on missing-glyph/font-fallback warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.canvas.draw()
    bad = [str(w.message) for w in caught
           if "Glyph" in str(w.message) or "findfont" in str(w.message)]
    assert not bad, f"Missing glyph / font fallback warnings: {bad}"
