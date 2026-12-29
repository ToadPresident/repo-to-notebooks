"""Publication-quality figure helpers for self-contained notebooks.

Embed this cell (identically) in every volume before the first plotting cell.
Never put a top-level CJK font assertion before core computation cells; keep
font selection non-crashing in pub_style() and check glyphs when rendering
figures. When plotting CJK text with assert_no_glyph_warnings(), document the
system CJK font prerequisite (e.g., fonts-noto-cjk on Linux) in the notebook's
environment/dependency section.
No project-specific names: configure SEMANTIC_COLORS for your domain.
"""
import io
import os
import pathlib
import platform
import warnings

import matplotlib.pyplot as plt
from matplotlib import font_manager
from IPython.display import Image, display

# --- Cross-platform CJK font chain (runtime picks the first registered) ---
_CJK_CANDIDATES = [
    "PingFang SC", "Heiti SC", "Hiragino Sans GB", "STHeiti",  # macOS
    "Microsoft YaHei", "SimHei",                               # Windows
    "Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC",  # Linux
    "WenQuanYi Micro Hei", "WenQuanYi Zen Hei",                # Linux fallback
]
_CJK_FALLBACKS = ["Arial Unicode MS"]               # broad fallback after native files
_FONT_FILES = {
    "Darwin": ["/System/Library/Fonts/PingFang.ttc",
               "/System/Library/Fonts/STHeiti Light.ttc",
               "/Library/Fonts/Arial Unicode.ttf"],
    "Windows": ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
                "C:/Windows/Fonts/simsun.ttc"],
    "Linux": ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"],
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
    for name in _CJK_FALLBACKS:
        if name in avail:
            return name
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
        "font.sans-serif": [cjk, *_CJK_CANDIDATES, *_CJK_FALLBACKS, "DejaVu Sans"],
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


def assert_no_glyph_warnings(fig, *, strict: bool | None = None):
    """Quality gate: fail loudly on missing-glyph/font-fallback warnings.

    Set strict=False or R2N_ALLOW_MISSING_CJK=1 on bare headless environments
    without CJK fonts to warn instead of aborting execution.
    """
    if strict is None:
        strict = os.environ.get("R2N_ALLOW_MISSING_CJK", "0") != "1"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.canvas.draw()
    bad = [str(w.message) for w in caught
           if "Glyph" in str(w.message) or "findfont" in str(w.message)]
    if bad:
        hint = _INSTALL_HINT.get(platform.system(), "")
        msg = f"Missing glyph / font fallback warnings: {bad}" + (f" ({hint})" if hint else "")
        if strict:
            raise AssertionError(msg)
        warnings.warn(msg)


# --- Venue figure-size bundles for paper export -----------------------------
# Values verified against tueplots (MIT, https://github.com/pnkraemer/tueplots,
# figsizes.py / fontsizes.py). Pure rcParams dicts — no dependency, no LaTeX.
# NOTE: venue sizes target the final paper (captions may be 7–8 pt). For
# notebook DISPLAY keep pub_style() (>=8 pt readability floor); apply
# venue_style() only when exporting figures for the manuscript.
_GOLDEN_RATIO = (5.0 ** 0.5 - 1.0) / 2.0
VENUE_WIDTHS_IN = {
    ("icml", "half"): 3.25, ("icml", "full"): 6.75,
    ("aistats", "half"): 3.25, ("aistats", "full"): 6.75,
    ("cvpr", "half"): 3.25, ("cvpr", "full"): 6.875,
    ("aaai", "half"): 3.3, ("aaai", "full"): 6.975,
    ("neurips", "single"): 5.5, ("iclr", "single"): 5.5,
    ("eccv", "single"): 4.8, ("jmlr", "single"): 6.0, ("tmlr", "single"): 6.5,
}
VENUE_BASE_PT = {"icml": 9, "aistats": 10, "cvpr": 9, "aaai": 10,
                 "neurips": 10, "iclr": 10, "eccv": 9, "jmlr": 10.95, "tmlr": 10}


def venue_style(venue: str, column: str = "half", nrows: int = 1,
                ncols: int = 1, smaller: int = 1) -> dict:
    """tueplots-compatible paper-export bundle (figsize + font sizes).

    smaller=1 matches tueplots defaults (base-1); use smaller=0 for the
    venue's nominal base size. Merge via plt.rcParams.update(venue_style(...)).
    """
    width = VENUE_WIDTHS_IN[(venue, column)]
    height = _GOLDEN_RATIO * (width / ncols) * nrows
    base = VENUE_BASE_PT[venue] - smaller
    return {
        "figure.figsize": (width, height),
        "figure.constrained_layout.use": True,
        "savefig.pad_inches": 0.015,
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "legend.fontsize": base - 2,
        "xtick.labelsize": base - 2, "ytick.labelsize": base - 2,
    }
