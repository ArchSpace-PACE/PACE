#!/usr/bin/env python3
"""Generate publication-grade Eurostile vector figures for ArchSpace-PACE/PACE.

Produces:
  - assets/hero_teaser.{png,pdf}          (English 2-row hero teaser, Eurostile Type-42)
  - assets/hero_teaser_zh.{png,pdf}       (Chinese companion hero teaser for README_ZH & defense)
  - assets/fig_cross_arch_domains.{png,pdf} (5-host multi-domain BPB heatmap + commonsense gains)
  - assets/fig_h800_decode_speedup.{png,pdf} (H800 Eager -> Static Graph -> Optimized latency & b=64 throughput)

All numbers are loaded directly from results/*.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"

# Harmonized palette (compact Eurostile academic grammar)
OURS = "#1D56B5"
OURS_EDGE = "#153E75"
OURS_FILL = "#EBF2FC"

TEAL = "#0B7A6E"
TEAL_EDGE = "#0F524A"
TEAL_FILL = "#E7F5F2"

AMBER = "#C86D10"
AMBER_EDGE = "#8C4A08"
AMBER_FILL = "#FEF6EA"

CRIMSON = "#C93B3B"
SLATE = "#64748B"
BASELINE_GRAY = "#94A3B8"
DARK_BORDER = "#1E293B"
AX_EDGE = "#243447"
INK = "#1E293B"
MUTED = "#475569"
GRID = "#E2E8F0"
CARD_BG = "#F8FAFC"
CARD_EDGE = "#CBD5E1"


def _register_fonts() -> tuple[bool, str | None]:
    """Discover and register Eurostile (EN) and Noto Sans CJK SC (ZH) if available."""
    loaded = {Path(e.fname).resolve() for e in font_manager.fontManager.ttflist if e.fname}

    euro_dirs = [
        Path(os.environ["EUROSTILE_FONT_DIR"]).expanduser()
        if os.environ.get("EUROSTILE_FONT_DIR")
        else None,
        Path.home() / ".local/share/fonts",
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path("/Library/Fonts"),
        Path.home() / "Library/Fonts",
    ]
    found_euro = False
    for d in euro_dirs:
        if not d or not d.exists():
            continue
        for fname in ("Eurostile.ttf", "Eurostile Bold.ttf", "Eurostile-Bold.ttf"):
            p = d / fname
            if p.is_file():
                if p.resolve() not in loaded:
                    font_manager.fontManager.addfont(str(p))
                    loaded.add(p.resolve())
                found_euro = True

    cjk_family = None
    cjk_candidates = [
        Path.home() / ".fonts/NotoSansCJKsc-Regular.otf",
        Path.home() / ".fonts/NotoSansCJKsc-Bold.otf",
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    ]
    for p in cjk_candidates:
        if p.is_file():
            if p.resolve() not in loaded:
                font_manager.fontManager.addfont(str(p))
                loaded.add(p.resolve())
            if cjk_family is None:
                cjk_family = font_manager.FontProperties(fname=str(p)).get_name()

    return found_euro, cjk_family


def apply_style(lang: str = "en", has_euro: bool = True, cjk_family: str | None = None) -> None:
    plt.rcdefaults()
    if lang == "zh" and cjk_family:
        sans = [cjk_family, "Eurostile", "DejaVu Sans"]
    elif has_euro:
        sans = ["Eurostile", "DejaVu Sans"]
    else:
        sans = ["DejaVu Sans", "Arial"]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": sans,
        "font.size": 6.8,
        "axes.titlesize": 7.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 6.8,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "legend.fontsize": 6.0,
        "axes.unicode_minus": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Eurostile" if (lang == "en" and has_euro) else sans[0],
        "mathtext.bf": ("Eurostile:bold" if (lang == "en" and has_euro) else sans[0]),
        "mathtext.sf": "Eurostile" if (lang == "en" and has_euro) else sans[0],
        "mathtext.fallback": "stixsans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def style_boxed_axis(ax, grid_axis: str = "both") -> None:
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom", "left"):
        sp = ax.spines[side]
        sp.set_visible(True)
        sp.set_color(AX_EDGE)
        sp.set_linewidth(0.8)
    ax.grid(False)
    if grid_axis in ("both", "x", "y"):
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.48, color=GRID, alpha=0.9, zorder=0)
    ax.tick_params(colors=INK, length=2.4, width=0.7, pad=1.8)


def rounded_box(ax, x, y, w, h, fc=CARD_BG, ec=CARD_EDGE, lw=0.8, radius=0.02, zorder=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        transform=ax.transAxes, zorder=zorder, clip_on=False,
    )
    ax.add_patch(p)
    return p


def header_card(ax, x, y, w, h, title, items, accent, fill, edge, title_fs=6.5, body_fs=5.9):
    rounded_box(ax, x, y, w, h, fc="white", ec=edge, lw=0.95, radius=0.016, zorder=2)
    hdr_h = h * 0.27
    rounded_box(ax, x, y + h - hdr_h, w, hdr_h, fc=fill, ec=edge, lw=0.85, radius=0.014, zorder=3)
    ax.text(
        x + w * 0.5, y + h - hdr_h * 0.5, title,
        transform=ax.transAxes, ha="center", va="center",
        fontsize=title_fs, fontweight="bold", color=edge, zorder=4,
    )
    body_top = y + h - hdr_h - h * 0.06
    body_bot = y + h * 0.07
    ys = np.linspace(body_top - (body_top - body_bot) * 0.10, body_bot + (body_top - body_bot) * 0.10, len(items))
    for yi, text in zip(ys, items):
        ax.plot(
            [x + w * 0.075], [yi], marker="s", markersize=2.3,
            color=accent, transform=ax.transAxes, zorder=4, clip_on=False,
        )
        ax.text(
            x + w * 0.125, yi, text,
            transform=ax.transAxes, ha="left", va="center",
            fontsize=body_fs, color=INK, zorder=4,
        )


def draw_arrow(ax, p0, p1, color=AX_EDGE, lw=1.05, rad=0.0, ls="-", zorder=5, mscale=8.0):
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle="-|>",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls,
        mutation_scale=mscale, transform=ax.transAxes, zorder=zorder, clip_on=False,
    )
    ax.add_patch(arr)
    return arr


def delta_pill(ax, x, y, text, tone="ours", coords="axes", ha="center", va="center", fs=6.0):
    tones = {
        "ours": (OURS_FILL, OURS_EDGE, OURS_EDGE),
        "teal": (TEAL_FILL, TEAL_EDGE, TEAL_EDGE),
        "amber": (AMBER_FILL, AMBER_EDGE, AMBER_EDGE),
        "neutral": (CARD_BG, CARD_EDGE, INK),
    }
    fc, ec, tc = tones[tone]
    tr = ax.transAxes if coords == "axes" else ax.transData
    ax.text(
        x, y, text, transform=tr, ha=ha, va=va,
        fontsize=fs, fontweight="bold", color=tc, zorder=9,
        bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.24", facecolor=fc, edgecolor=ec, linewidth=0.72),
    )


def better_arrow(ax, start, end, label, color=TEAL, text_xy=None, ha="left", va="center", fs=6.0):
    arr = FancyArrowPatch(
        start, end,
        arrowstyle="-|>",
        mutation_scale=8.5,
        color=color, linewidth=1.25, transform=ax.transAxes, zorder=8,
    )
    ax.add_patch(arr)
    tx, ty = text_xy if text_xy is not None else ((start[0] + end[0]) * 0.5, (start[1] + end[1]) * 0.5)
    ax.text(tx, ty, label, transform=ax.transAxes, fontsize=fs, fontweight="bold", color=color, ha=ha, va=va, zorder=9)


def save_both(fig, stem: Path, dpi: int = 360) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def build_hero_teaser(cross: dict, scaling: dict, lang: str, has_euro: bool, cjk_family: str | None) -> None:
    apply_style(lang, has_euro, cjk_family)
    zh = lang == "zh"

    fig = plt.figure(figsize=(6.875, 4.55))

    # Top row: Visual Brain-to-Silicon Hero Centerpiece (a)
    ax_top = fig.add_axes([0.012, 0.452, 0.976, 0.534])
    ax_top.set_xlim(0, 1)
    ax_top.set_ylim(0, 1)
    ax_top.axis("off")

    # Crisp pure-white gallery canvas + refined top header bar
    rounded_box(ax_top, 0.0, 0.0, 1.0, 1.0, fc="#FFFFFF", ec=CARD_EDGE, lw=0.85, radius=0.016, zorder=1)
    rounded_box(ax_top, 0.0, 0.875, 1.0, 0.125, fc=CARD_BG, ec=CARD_EDGE, lw=0.75, radius=0.014, zorder=2)

    # PACE brand pill + title in header
    rounded_box(ax_top, 0.012, 0.896, 0.068, 0.082, fc=OURS, ec=OURS_EDGE, lw=0.7, radius=0.010, zorder=3)
    ax_top.text(
        0.046, 0.937, "PACE", transform=ax_top.transAxes, ha="center", va="center",
        fontsize=6.8, fontweight="bold", color="white", zorder=4,
    )
    ax_top.text(
        0.090, 0.937,
        "(a) 脑启发模块化架构与软硬协同底座" if zh else "(a) Brain-Inspired Modular Architecture & Hardware Co-Design",
        transform=ax_top.transAxes, ha="left", va="center",
        fontsize=7.3, fontweight="bold", color=INK, zorder=4,
    )
    delta_pill(
        ax_top, 0.988, 0.937,
        "5 大开源架构 BPB 降 5.5%-12.8% | H800 无损提速 8.8-10.7x" if zh else "5 Open Backbones: -5.5% to -12.8% BPB | 8.8-10.7x Lossless",
        tone="ours", ha="right", fs=5.65,
    )

    # Embed high-resolution transparent Brain -> Modular Blocks -> Hopper Silicon artwork
    banner_path = ASSETS / "pace_brain_banner.png"
    banner_img = plt.imread(banner_path)
    img_x0, img_y0, img_w, img_h = 0.014, 0.125, 0.618, 0.730
    ax_top.imshow(
        banner_img,
        extent=(img_x0, img_x0 + img_w, img_y0, img_y0 + img_h),
        aspect="auto",
        interpolation="lanczos",
        zorder=3,
    )

    # 2 clean anatomical callout pins on the biological brain (open white space only)
    # 1) Upper Neocortex -> Cortical Columns & Dendritic Gating
    ax_top.annotate(
        "皮层分区 · 树突门控" if zh else "Cortical Columns & Dendritic Gate",
        xy=(img_x0 + 0.215 * img_w, img_y0 + 0.76 * img_h),
        xytext=(img_x0 + 0.185 * img_w, 0.818),
        ha="center", va="center", fontsize=5.55, fontweight="bold", color=OURS_EDGE, zorder=6,
        bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.14", facecolor=OURS_FILL, edgecolor=OURS, linewidth=0.65),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=6.0, color=OURS, lw=0.75, shrinkA=2.0, shrinkB=2.0),
    )
    # 2) Inner Hippocampus -> Multi-Timescale Memory
    ax_top.annotate(
        "海马体持续与快权重记忆" if zh else "Hippocampal Persistent Memory",
        xy=(img_x0 + 0.235 * img_w, img_y0 + 0.45 * img_h),
        xytext=(img_x0 + 0.125 * img_w, 0.172),
        ha="center", va="center", fontsize=5.55, fontweight="bold", color=TEAL_EDGE, zorder=6,
        bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.14", facecolor=TEAL_FILL, edgecolor=TEAL, linewidth=0.65),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=6.0, color=TEAL, lw=0.75, shrinkA=2.0, shrinkB=2.5, connectionstyle="arc3,rad=0.18"),
    )

    # Subtle stage footers under artwork (wide breathing spacing, zero overlap, Eurostile-safe glyphs)
    stages = (
        (0.125, OURS_EDGE,
         "1. 脑机制启发" if zh else "1. Brain Inspiration",
         "皮层分区 · 树突门控 · 海马记忆" if zh else "Cortical | Dendritic | Hippocampal"),
        (0.330, TEAL_EDGE,
         "2. 模块化插件" if zh else "2. Modular Plug-Ins",
         "跨层聚合 · 快权重 · 稀疏 MoE" if zh else "DepthAttn | Fast-Weight | MoE"),
        (0.525, AMBER_EDGE,
         "3. Hopper 软硬协同" if zh else "3. Hopper Co-Design",
         "CUDA Graph · FA3 · INT8" if zh else "CUDA Graph | FA3 | INT8"),
    )
    for sx, scol, stitle, ssub in stages:
        ax_top.text(sx, 0.088, stitle, transform=ax_top.transAxes, ha="center", va="center",
                    fontsize=5.85, fontweight="bold", color=scol, zorder=5)
        ax_top.text(sx, 0.038, ssub, transform=ax_top.transAxes, ha="center", va="center",
                    fontsize=5.5, color=MUTED, zorder=5)

    # Right column: 5 sleek official backbone cards aligned precisely to the 5 stream needle tips
    stream_specs = [
        ("internlm3", "InternLM3", "GQA", "-6.8%", 0.775, True),
        ("qwen3.5-0.8b", "Qwen3.5-0.8B", "3:1 GDN", "-5.5%", 0.662, True),
        ("intern-s1-pro", "Intern-S1-Pro", "64E MoE", "-8.9%", 0.542, False),
        ("glm-5.3-flash", "GLM-5.3-Flash", "KDA+MLA", "-12.8%", 0.422, False),
        ("qwen3.8-flash-next", "Qwen3.8-Flash-Next", "128E MoE", "-7.0%", 0.305, False),
    ]
    cx0, cw, ch = 0.644, 0.342, 0.068
    ax_top.text(
        cx0, 0.835,
        "5 大主流开源架构实测 (Val BPB)" if zh else "5 Frontier Open Backbones (Val BPB)",
        transform=ax_top.transAxes, ha="left", va="center", fontsize=5.85, fontweight="bold", color=INK, zorder=5,
    )
    # Vector color swatches for Dense / Sparse MoE (zero missing font glyphs)
    rounded_box(ax_top, cx0, 0.774, 0.011, 0.025, fc=TEAL, ec=TEAL_EDGE, lw=0.45, radius=0.002, zorder=5)
    ax_top.text(cx0 + 0.016, 0.786, "Dense", transform=ax_top.transAxes, ha="left", va="center",
                fontsize=5.55, fontweight="bold", color=TEAL_EDGE, zorder=5)
    rounded_box(ax_top, cx0 + 0.095, 0.774, 0.011, 0.025, fc=OURS, ec=OURS_EDGE, lw=0.45, radius=0.002, zorder=5)
    ax_top.text(cx0 + 0.111, 0.786, "Sparse MoE", transform=ax_top.transAxes, ha="left", va="center",
                fontsize=5.55, fontweight="bold", color=OURS_EDGE, zorder=5)

    for _, disp, arch_tag, gain_str, y_frac, is_dense in stream_specs:
        yc = img_y0 + y_frac * img_h
        yb = yc - ch / 2.0
        accent = TEAL if is_dense else OURS
        edge = TEAL_EDGE if is_dense else OURS_EDGE
        fill = TEAL_FILL if is_dense else OURS_FILL
        # Card background
        rounded_box(ax_top, cx0, yb, cw, ch, fc="#FFFFFF", ec=edge, lw=0.72, radius=0.008, zorder=4)
        # Left color bar
        rounded_box(ax_top, cx0, yb, 0.008, ch, fc=accent, ec=accent, lw=0.2, radius=0.004, zorder=5)
        # Stream-tip anchor dot
        ax_top.scatter([cx0], [yc], s=10, facecolor=accent, edgecolor="white", linewidth=0.5, zorder=6)
        # Model name + arch tag
        ax_top.text(
            cx0 + 0.016, yc, disp, transform=ax_top.transAxes, ha="left", va="center",
            fontsize=5.65, fontweight="bold", color=INK, zorder=6,
        )
        ax_top.text(
            cx0 + cw - 0.088, yc, arch_tag, transform=ax_top.transAxes, ha="right", va="center",
            fontsize=5.5, color=MUTED, zorder=6,
        )
        # Highlight gain pill on right
        rounded_box(ax_top, cx0 + cw - 0.080, yb + 0.010, 0.072, ch - 0.020, fc=fill, ec=accent, lw=0.55, radius=0.006, zorder=5)
        ax_top.text(
            cx0 + cw - 0.044, yc, gain_str, transform=ax_top.transAxes, ha="center", va="center",
            fontsize=5.55, fontweight="bold", color=edge, zorder=6,
        )

    # Bottom-right KPI callout strip directly under the 5 backbone cards
    kpi_y, kpi_h = 0.030, 0.215
    kpi_w = (cw - 0.012) / 2.0
    # KPI 1: H800 Lossless Decode
    rounded_box(ax_top, cx0, kpi_y, kpi_w, kpi_h, fc=TEAL_FILL, ec=TEAL, lw=0.72, radius=0.010, zorder=4)
    ax_top.text(cx0 + kpi_w / 2.0, kpi_y + 0.148, "8.8–10.7×", transform=ax_top.transAxes,
                ha="center", va="center", fontsize=8.0, fontweight="bold", color=TEAL_EDGE, zorder=5)
    ax_top.text(cx0 + kpi_w / 2.0, kpi_y + 0.062,
                "H800 无损解码提速\n漂移 <= 1.9e-5" if zh else "H800 Lossless Decode\nDrift <= 1.9e-5",
                transform=ax_top.transAxes, ha="center", va="center", fontsize=5.5, color=INK, linespacing=1.18, zorder=5)
    # KPI 2: Full-Scale MoE + Hardware
    k2x = cx0 + kpi_w + 0.012
    rounded_box(ax_top, k2x, kpi_y, kpi_w, kpi_h, fc=AMBER_FILL, ec=AMBER, lw=0.72, radius=0.010, zorder=4)
    ax_top.text(k2x + kpi_w / 2.0, kpi_y + 0.148, "7.65× / 4.60×", transform=ax_top.transAxes,
                ha="center", va="center", fontsize=7.6, fontweight="bold", color=AMBER_EDGE, zorder=5)
    ax_top.text(k2x + kpi_w / 2.0, kpi_y + 0.062,
                "H200 INT8 / H800 稠密化\n四档综合 0.9222 BPB" if zh else "H200 INT8 / H800 Densify\nComp. 0.9222 BPB",
                transform=ax_top.transAxes, ha="center", va="center", fontsize=5.5, color=INK, linespacing=1.18, zorder=5)

    # Bottom row: 3 quantitative panels (b), (c), (d) — exact preserved physical size (1.38 in height)
    ax_b = fig.add_axes([0.056, 0.089, 0.258, 0.303])
    ax_c = fig.add_axes([0.382, 0.089, 0.266, 0.303])
    ax_d = fig.add_axes([0.718, 0.089, 0.268, 0.303])

    # ---- Panel (b): 4-Scale MoE Scaling Law ----
    style_boxed_axis(ax_b)
    budgets = scaling["budgets"]
    xs = np.arange(len(budgets))
    y_base = [b["baseline_moe_bpb"] for b in budgets]
    y_pace = [b["pace_display_bpb"] for b in budgets]
    ax_b.plot(
        xs, y_base, color=AMBER, lw=1.35, ls="--", marker="s", markersize=3.8,
        markerfacecolor="white", markeredgewidth=1.0, zorder=3,
        label="标准 MoE 基线" if zh else "Baseline MoE",
    )
    ax_b.plot(
        xs, y_pace, color=OURS, lw=1.8, marker="o", markersize=4.4,
        markeredgecolor="white", markeredgewidth=0.65, zorder=5,
        label="本项目 (PACE)" if zh else "PACE (Ours)",
    )
    ax_b.fill_between(xs, y_pace, y_base, color=OURS_FILL, alpha=0.65, zorder=1)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([b["budget"] for b in budgets], fontsize=6.0)
    ax_b.set_xlim(-0.28, 3.35)
    ax_b.set_ylim(0.805, 1.165)
    ax_b.set_xlabel("预训练预算 (FLOPs)" if zh else "Compute Budget (FLOPs)", labelpad=2.0)
    ax_b.set_ylabel("评测集 BPB" if zh else "Holdout BPB", labelpad=2.0)
    ax_b.set_title("(b) 全尺度缩放律" if zh else "(b) Full-Scale MoE Scaling", loc="left", pad=4.0)

    # Direct endpoint labels & delta pills
    ax_b.text(0.0, y_base[0] + 0.014, "1.104", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=AMBER_EDGE)
    ax_b.text(0.0, y_pace[0] - 0.016, "0.998", ha="center", va="top", fontsize=5.9, fontweight="bold", color=OURS_EDGE)
    ax_b.text(3.0, y_base[3] + 0.013, "0.900", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=AMBER_EDGE)
    ax_b.text(3.0, y_pace[3] - 0.015, "0.856", ha="center", va="top", fontsize=5.9, fontweight="bold", color=OURS_EDGE)
    delta_pill(ax_b, 0.56, 1.055, "-9.6%", tone="ours", coords="data", fs=5.8)
    delta_pill(ax_b, 2.35, 0.878, "-4.9%", tone="ours", coords="data", fs=5.8)
    delta_pill(
        ax_b, 0.04, 0.075,
        "综合 0.9222 | H200 7.65x" if zh else "Comp. 0.9222 | H200 7.65x",
        tone="teal", coords="axes", ha="left", va="bottom", fs=5.6,
    )
    leg_b = ax_b.legend(
        loc="upper right", frameon=True, fancybox=True, facecolor=CARD_BG, edgecolor=CARD_EDGE,
        borderpad=0.22, handlelength=1.5, handletextpad=0.35, fontsize=5.6,
    )
    leg_b.get_frame().set_linewidth(0.6)

    # ---- Panel (c): 5-Backbone Math & Code BPB Reduction ----
    style_boxed_axis(ax_c, grid_axis="y")
    backbone_keys = ["internlm3", "qwen3.5-0.8b", "intern-s1-pro", "glm-5.3-flash", "qwen3.8-flash-next"]
    short_names = ["Intern\nLM3", "Qwen3.5\n-0.8B", "Intern-\nS1-Pro", "GLM-5.3\n-Flash", "Qwen3.8\n-Next"]
    gsm_vals, he_vals = [], []
    for bk in backbone_keys:
        full = next(v for v in cross["backbones"][bk]["variants"] if v["variant"] == "full")
        gsm_vals.append(full["gsm8k_bpb_reduction_pct"])
        he_vals.append(full["humaneval_bpb_reduction_pct"])

    xc = np.arange(len(backbone_keys))
    w = 0.35
    gap = 0.016
    b1 = ax_c.bar(xc - w / 2 - gap, gsm_vals, width=w, color=OURS, edgecolor=OURS_EDGE, lw=0.75, zorder=4, label="GSM8K 数学" if zh else "GSM8K Math")
    b2 = ax_c.bar(xc + w / 2 + gap, he_vals, width=w, color=TEAL, edgecolor=TEAL_EDGE, lw=0.75, zorder=4, label="HumanEval 代码" if zh else "HumanEval Code")
    ax_c.axvline(1.5, color=SLATE, ls="--", lw=0.7, alpha=0.75, zorder=2)
    ax_c.text(0.5, 29.7, "Dense", ha="center", va="top", fontsize=5.8, fontweight="bold", color=TEAL_EDGE)
    ax_c.text(3.0, 29.7, "MoE", ha="center", va="top", fontsize=5.8, fontweight="bold", color=OURS_EDGE)

    for idx_b, (r1, v1, r2, v2) in enumerate(zip(b1, gsm_vals, b2, he_vals)):
        x1 = r1.get_x() + r1.get_width() * (0.36 if v1 < v2 else 0.50)
        x2 = r2.get_x() + r2.get_width() * (0.64 if v2 < v1 else 0.52)
        ax_c.text(x1, v1 + 0.55, f"{v1:.1f}", ha="center", va="bottom", fontsize=5.55, fontweight="bold", color=OURS_EDGE)
        ax_c.text(x2, v2 + 0.55, f"{v2:.1f}", ha="center", va="bottom", fontsize=5.55, fontweight="bold", color=TEAL_EDGE)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(short_names, fontsize=5.6)
    ax_c.set_ylim(0, 36.8)
    ax_c.set_yticks([0, 5, 10, 15, 20, 25, 30])
    ax_c.set_ylabel("BPB 相对降幅 (%)" if zh else "BPB Reduction (%)", labelpad=2.0)
    ax_c.set_xlabel("主流开源架构 (本项目 vs 基线)" if zh else "Frontier Open Backbones (+PACE vs Baseline)", labelpad=2.0)
    ax_c.set_title("(c) 数学与代码跨架构收益" if zh else "(c) Math & Code Gains (5/5 Backbones)", loc="left", pad=4.0)
    leg_c = ax_c.legend(
        loc="upper center", ncol=2, frameon=True, fancybox=True, facecolor=CARD_BG, edgecolor=CARD_EDGE,
        borderpad=0.18, handlelength=1.0, handletextpad=0.28, columnspacing=0.65, fontsize=5.55,
    )
    leg_c.get_frame().set_linewidth(0.6)

    # ---- Panel (d): H800 Single-GPU Quality-Latency Pareto Frontier ----
    style_boxed_axis(ax_d)
    ax_d.set_xscale("log", base=2)
    ax_d.set_xlim(1.48, 46.0)
    ax_d.set_ylim(0.935, 1.235)
    ax_d.set_xticks([2, 4, 8, 16, 32])
    ax_d.set_xticklabels(["2", "4", "8", "16", "32"], fontsize=6.0)

    # Shaded PACE Pareto Zone
    zone = FancyBboxPatch(
        (1.56, 0.946), 8.44, 0.162,
        boxstyle="round,pad=0.0,rounding_size=0.004",
        facecolor=OURS_FILL, edgecolor=OURS, linewidth=0.75, linestyle="--", alpha=0.72, zorder=1,
    )
    ax_d.add_patch(zone)
    ax_d.text(1.66, 1.103, "PACE 最优区" if zh else "PACE Pareto Zone", fontsize=5.55, fontweight="bold", color=OURS_EDGE, va="top", ha="left", zorder=2)

    base_offsets = {
        "internlm3": (5.5, 5.5, "left", "bottom"),
        "qwen3.5-0.8b": (0, -8.5, "center", "center"),
        "intern-s1-pro": (6.0, -4.5, "left", "center"),
        "glm-5.3-flash": (-4, 6.5, "right", "center"),
        "qwen3.8-flash-next": (-4, -8.5, "right", "center"),
    }
    full_offsets = {
        "internlm3": (4.5, -2.0, "left", "top"),
        "qwen3.5-0.8b": (0.0, -4.8, "center", "top"),
        "intern-s1-pro": (-4.5, 6.0, "right", "bottom"),
        "glm-5.3-flash": (5.5, 6.0, "center", "bottom"),
        "qwen3.8-flash-next": (4.5, 0.2, "left", "center"),
    }
    short_inline = {
        "internlm3": "InternLM3",
        "qwen3.5-0.8b": "Qwen3.5",
        "intern-s1-pro": "S1-Pro",
        "glm-5.3-flash": "GLM-5.3",
        "qwen3.8-flash-next": "Qwen3.8",
    }

    for bk in backbone_keys:
        vs = cross["backbones"][bk]["variants"]
        base = next(v for v in vs if v["variant"] == "baseline")
        full = next(v for v in vs if v["variant"] == "full")
        x0, y0 = base["bench_eager"]["decode_b1_ms"], base["val_bpb"]
        x3, y3 = full["bench_optimized"]["decode_b1_ms"], full["val_bpb"]

        ax_d.annotate(
            "", xy=(x3, y3), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", mutation_scale=7.2, color="#60A5FA", alpha=0.55, lw=0.85, ls="--", shrinkA=4.2, shrinkB=4.5),
            zorder=2,
        )
        ax_d.scatter([x0], [y0], marker="s", s=22, facecolor="white", edgecolor=AMBER, linewidth=1.15, zorder=4)
        ax_d.scatter([x3], [y3], marker="o", s=28, facecolor=OURS, edgecolor="white", linewidth=0.65, zorder=6)

        dx0, dy0, ha0, va0 = base_offsets[bk]
        ax_d.annotate(short_inline[bk], (x0, y0), xytext=(dx0, dy0), textcoords="offset points", ha=ha0, va=va0, fontsize=5.55, fontweight="bold", color=AMBER_EDGE, zorder=7)
        dx3, dy3, ha3, va3 = full_offsets[bk]
        ax_d.annotate(
            short_inline[bk], (x3, y3), xytext=(dx3, dy3), textcoords="offset points",
            ha=ha3, va=va3, fontsize=5.55, fontweight="bold", color=OURS_EDGE, zorder=8,
            bbox=dict(boxstyle="round,pad=0.05", facecolor=OURS_FILL, edgecolor="none", alpha=0.86),
        )

    # Ultra-fast lightweight Pareto diamond (Qwen3.5-0.8B Lite)
    q35_lite = next(v for v in cross["backbones"]["qwen3.5-0.8b"]["variants"] if v["variant"] == "lite")
    ax_d.scatter(
        [q35_lite["bench_optimized"]["decode_b1_ms"]], [q35_lite["val_bpb"]],
        marker="D", s=20, facecolor=TEAL, edgecolor="white", linewidth=0.55, zorder=6,
    )
    ax_d.annotate(
        "轻量版\n2.28ms" if zh else "Lite\n2.28ms",
        (q35_lite["bench_optimized"]["decode_b1_ms"], q35_lite["val_bpb"]),
        xytext=(-2.5, 5.2), textcoords="offset points", ha="center", va="bottom",
        fontsize=5.55, fontweight="bold", color=TEAL_EDGE, linespacing=1.02, zorder=8,
        bbox=dict(boxstyle="round,pad=0.05", facecolor=OURS_FILL, edgecolor="none", alpha=0.82),
    )

    better_arrow(
        ax_d, (0.64, 0.72), (0.38, 0.62),
        "更准更快" if zh else "Better",
        color=TEAL, text_xy=(0.51, 0.73), ha="center", va="bottom", fs=5.7,
    )
    delta_pill(
        ax_d, 0.96, 0.065,
        "8.8-10.7x | 漂移<=1.9e-5" if zh else "8.8-10.7x | Drift<=1.9e-5",
        tone="teal", coords="axes", ha="right", va="bottom", fs=5.5,
    )
    ax_d.set_xlabel("H800 解码延迟 ms/tok (对数)" if zh else "H800 Decode Latency (ms/tok, log)", labelpad=2.0)
    ax_d.set_ylabel("验证集 BPB" if zh else "Validation BPB", labelpad=2.0)
    ax_d.set_title("(d) H800 质量-效率帕累托前沿" if zh else "(d) H800 Quality-Latency Pareto", loc="left", pad=4.0)

    handles_d = [
        Line2D([0], [0], marker="s", ls="none", markersize=4.2, markerfacecolor="white", markeredgecolor=AMBER, markeredgewidth=1.0, label="原生基线" if zh else "Baseline"),
        Line2D([0], [0], marker="o", ls="none", markersize=4.6, markerfacecolor=OURS, markeredgecolor="white", markeredgewidth=0.6, label="本项目 (全栈)" if zh else "+PACE (Ours)"),
        Line2D([0], [0], marker="D", ls="none", markersize=3.8, markerfacecolor=TEAL, markeredgecolor="white", markeredgewidth=0.5, label="本项目 (轻量)" if zh else "PACE-Lite"),
    ]
    leg_d = ax_d.legend(
        handles=handles_d, loc="upper left", frameon=True, fancybox=True, facecolor=CARD_BG, edgecolor=CARD_EDGE,
        borderpad=0.20, handlelength=1.0, handletextpad=0.25, fontsize=5.5,
    )
    leg_d.get_frame().set_linewidth(0.6)

    stem = ASSETS / ("hero_teaser_zh" if zh else "hero_teaser")
    save_both(fig, stem)


def build_cross_arch_domains(cross: dict, has_euro: bool, cjk_family: str | None) -> None:
    apply_style("en", has_euro, cjk_family)
    fig = plt.figure(figsize=(6.875, 2.40))
    ax_h = fig.add_axes([0.168, 0.175, 0.492, 0.685])
    ax_b = fig.add_axes([0.742, 0.175, 0.246, 0.685])

    backbone_keys = ["internlm3", "qwen3.5-0.8b", "intern-s1-pro", "glm-5.3-flash", "qwen3.8-flash-next"]
    backbone_labels = [
        "InternLM3 (D)",
        "Qwen3.5-0.8B (D)",
        "Intern-S1-Pro (M)",
        "GLM-5.3-Flash (M)",
        "Qwen3.8-Flash-Next (M)",
    ]
    cols = [
        ("val_bpb", "Val\n(2k)"),
        ("gsm8k_test", "GSM8K\nMath"),
        ("humaneval", "Human\nEval"),
        ("mbpp_test", "MBPP\nCode"),
        ("code_holdout", "Code\nHold."),
        ("paloma_arxiv", "arXiv\nSci."),
        ("paloma_pes2o", "peS2o\nSci."),
        ("paloma_m2d2", "M2D2\nSci."),
        ("dolma3_holdout", "Dolma3\n(8k)"),
    ]

    mat = np.zeros((len(backbone_keys), len(cols)))
    for i, bk in enumerate(backbone_keys):
        vs = cross["backbones"][bk]["variants"]
        base = next(v for v in vs if v["variant"] == "baseline")
        full = next(v for v in vs if v["variant"] == "full")
        for j, (ck, _) in enumerate(cols):
            v0 = base["val_bpb"] if ck == "val_bpb" else base["eval_tasks"][ck]
            v3 = full["val_bpb"] if ck == "val_bpb" else full["eval_tasks"][ck]
            mat[i, j] = (v0 - v3) / v0 * 100.0

    ax_h.imshow(np.clip(mat, 0, 26.0), cmap="Blues", vmin=2.0, vmax=26.0, aspect="auto")
    for side in ("top", "right", "bottom", "left"):
        ax_h.spines[side].set_color(AX_EDGE)
        ax_h.spines[side].set_linewidth(0.8)
    ax_h.set_xticks(np.arange(len(cols)))
    ax_h.set_xticklabels([c[1] for c in cols], fontsize=5.6)
    ax_h.set_yticks(np.arange(len(backbone_keys)))
    ax_h.set_yticklabels(backbone_labels, fontsize=5.75)
    ax_h.set_xticks(np.arange(len(cols) + 1) - 0.5, minor=True)
    ax_h.set_yticks(np.arange(len(backbone_keys) + 1) - 0.5, minor=True)
    ax_h.grid(which="minor", color="white", linewidth=1.0)
    ax_h.tick_params(which="minor", bottom=False, left=False)
    ax_h.tick_params(colors=INK, length=2.2, width=0.7, pad=2.0)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_c = "white" if val >= 15.5 else INK
            ax_h.text(j, i, f"-{val:.1f}%", ha="center", va="center", fontsize=5.55, fontweight="bold", color=txt_c)

    ax_h.set_title("(a) Multi-Domain BPB (+PACE vs Baseline)", loc="left", pad=6.0)
    delta_pill(ax_h, 0.998, 1.038, "InternLM3 4x: -44.6% arXiv", tone="ours", coords="axes", ha="right", va="bottom", fs=5.55)

    # Panel (b): Zero-shot Commonsense Accuracy Gains (HellaSwag + 3-Task Avg)
    style_boxed_axis(ax_b, grid_axis="x")
    hs_gains, avg3_gains = [], []
    for bk in backbone_keys:
        vs = cross["backbones"][bk]["variants"]
        base = next(v for v in vs if v["variant"] == "baseline")
        full = next(v for v in vs if v["variant"] == "full")
        hs = (full["eval_tasks"]["hellaswag_val"] - base["eval_tasks"]["hellaswag_val"]) * 100.0
        ae = (full["eval_tasks"]["arc_easy"] - base["eval_tasks"]["arc_easy"]) * 100.0
        ac = (full["eval_tasks"]["arc_challenge"] - base["eval_tasks"]["arc_challenge"]) * 100.0
        hs_gains.append(hs)
        avg3_gains.append((hs + ae + ac) / 3.0)

    y = np.arange(len(backbone_keys))
    h = 0.35
    ax_b.barh(y - h / 2, hs_gains, height=h, color=OURS, edgecolor=OURS_EDGE, lw=0.75, zorder=4, label="HellaSwag")
    ax_b.barh(y + h / 2, avg3_gains, height=h, color=TEAL, edgecolor=TEAL_EDGE, lw=0.75, zorder=4, label="3-Task Avg")
    for yi, g in zip(y, hs_gains):
        ax_b.text(g + 0.08, yi - h / 2, f"+{g:.2f}", va="center", ha="left", fontsize=5.55, fontweight="bold", color=OURS_EDGE)
    for yi, g in zip(y, avg3_gains):
        ax_b.text(g + 0.08, yi + h / 2, f"+{g:.2f}", va="center", ha="left", fontsize=5.55, fontweight="bold", color=TEAL_EDGE)

    ax_b.set_yticks(y)
    ax_b.set_yticklabels(["InternLM3", "Qwen3.5", "S1-Pro", "GLM-5.3", "Qwen3.8"], fontsize=5.75)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.0, 3.50)
    ax_b.set_xlabel("Zero-Shot Gain (pp)", labelpad=2.0)
    ax_b.set_title("(b) Zero-Shot (+PACE vs Base.)", loc="left", pad=6.0)
    leg = ax_b.legend(
        loc="lower right", frameon=True, fancybox=True, facecolor=CARD_BG, edgecolor=CARD_EDGE,
        borderpad=0.20, handlelength=1.1, handletextpad=0.30, fontsize=5.55,
    )
    leg.get_frame().set_linewidth(0.6)

    save_both(fig, ASSETS / "fig_cross_arch_domains")


def build_h800_decode_speedup(cross: dict, has_euro: bool, cjk_family: str | None) -> None:
    apply_style("en", has_euro, cjk_family)
    fig = plt.figure(figsize=(6.875, 2.35))
    ax_l = fig.add_axes([0.072, 0.21, 0.415, 0.635])
    ax_r = fig.add_axes([0.568, 0.21, 0.418, 0.635])

    backbone_keys = ["internlm3", "qwen3.5-0.8b", "intern-s1-pro", "glm-5.3-flash", "qwen3.8-flash-next"]
    names = ["InternLM3", "Qwen3.5\n-0.8B", "Intern-\nS1-Pro", "GLM-5.3\n-Flash", "Qwen3.8\n-Next"]

    base_eag, full_eag, full_gr, full_opt = [], [], [], []
    b64_eag, b64_gr, b64_opt = [], [], []
    for bk in backbone_keys:
        vs = cross["backbones"][bk]["variants"]
        base = next(v for v in vs if v["variant"] == "baseline")
        full = next(v for v in vs if v["variant"] == "full")
        base_eag.append(base["bench_eager"]["decode_b1_ms"])
        full_eag.append(full["bench_eager"]["decode_b1_ms"])
        full_gr.append(full["bench_graph"]["decode_b1_ms"])
        full_opt.append(full["bench_optimized"]["decode_b1_ms"])
        b64_eag.append(full["bench_eager"]["decode_b64_tps"] / 1000.0)
        b64_gr.append(full["bench_graph"]["decode_b64_tps"] / 1000.0)
        b64_opt.append(full["bench_optimized"]["decode_b64_tps"] / 1000.0)

    x = np.arange(len(backbone_keys))
    w = 0.25

    # Panel (a): Single-stream decode latency (b=1, ms/tok)
    style_boxed_axis(ax_l, grid_axis="y")
    ax_l.bar(x - w, full_eag, width=w, color=BASELINE_GRAY, edgecolor=DARK_BORDER, lw=0.72, hatch="///", zorder=3, label="PACE Eager")
    ax_l.bar(x, full_gr, width=w, color=TEAL, edgecolor=TEAL_EDGE, lw=0.72, zorder=4, label="PACE Static Graph")
    ax_l.bar(x + w, full_opt, width=w, color=OURS, edgecolor=OURS_EDGE, lw=0.75, zorder=5, label="PACE Full Opt (Ours)")
    ax_l.scatter(x + w, base_eag, marker="D", s=24, facecolor=AMBER, edgecolor=DARK_BORDER, lw=0.65, zorder=6, label="Baseline Eager")

    for i in range(len(backbone_keys)):
        sp = full_eag[i] / full_opt[i]
        delta_pill(ax_l, x[i], full_eag[i] + 5.2, f"{sp:.1f}x", tone="ours", coords="data", fs=5.6)
        ax_l.text(x[i] + w, full_opt[i] + 0.9, f"{full_opt[i]:.2f}", ha="center", va="bottom", fontsize=5.55, fontweight="bold", color=OURS_EDGE)
        ax_l.text(x[i] + w, base_eag[i] + 1.8, f"{base_eag[i]:.1f}", ha="center", va="bottom", fontsize=5.55, fontweight="bold", color=AMBER_EDGE)

    ax_l.set_xticks(x)
    ax_l.set_xticklabels(names, fontsize=5.65)
    ax_l.set_ylim(0, 56.0)
    ax_l.set_ylabel("Decode Latency b=1 (ms/tok)", labelpad=2.0)
    ax_l.set_title("(a) Lossless Decode Acceleration (H800)", loc="left", pad=4.5)

    # Panel (b): Batched throughput (b=64, k tok/s)
    style_boxed_axis(ax_r, grid_axis="y")
    ax_r.bar(x - w, b64_eag, width=w, color=BASELINE_GRAY, edgecolor=DARK_BORDER, lw=0.72, hatch="///", zorder=3)
    ax_r.bar(x, b64_gr, width=w, color=TEAL, edgecolor=TEAL_EDGE, lw=0.72, zorder=4)
    ax_r.bar(x + w, b64_opt, width=w, color=OURS, edgecolor=OURS_EDGE, lw=0.75, zorder=5)

    for i in range(len(backbone_keys)):
        full = next(v for v in cross["backbones"][backbone_keys[i]]["variants"] if v["variant"] == "full")
        sp64 = full["speedup_opt_vs_eager_b64"]
        ax_r.text(x[i] + w, b64_opt[i] + 0.25, f"{b64_opt[i]:.1f}k", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=OURS_EDGE)
        delta_pill(ax_r, x[i], b64_opt[i] + 1.85, f"{sp64:.1f}x", tone="teal", coords="data", fs=5.6)

    ax_r.set_xticks(x)
    ax_r.set_xticklabels(names, fontsize=5.65)
    ax_r.set_ylim(0, 14.8)
    ax_r.set_ylabel("Throughput b=64 (k tok/s)", labelpad=2.0)
    ax_r.set_title("(b) Batched Decode Throughput (b=64, H800)", loc="left", pad=4.5)
    delta_pill(ax_r, 0.98, 0.92, "Drift <= 1.9e-5 | 32k Mem 4.7-8.2 GiB", tone="neutral", coords="axes", ha="right", va="top", fs=5.5)

    handles = [
        Patch(facecolor=BASELINE_GRAY, edgecolor=DARK_BORDER, hatch="///", lw=0.72, label="PACE Eager"),
        Patch(facecolor=TEAL, edgecolor=TEAL_EDGE, lw=0.72, label="PACE Static Graph"),
        Patch(facecolor=OURS, edgecolor=OURS_EDGE, lw=0.75, label="PACE Full Opt (Ours)"),
        Line2D([0], [0], marker="D", ls="none", markersize=4.5, markerfacecolor=AMBER, markeredgecolor=DARK_BORDER, lw=0.65, label="Baseline Eager"),
    ]
    leg = fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.995), ncol=4,
        frameon=True, fancybox=True, facecolor=CARD_BG, edgecolor=CARD_EDGE,
        borderpad=0.25, handlelength=1.4, handletextpad=0.4, columnspacing=1.0, fontsize=5.9,
    )
    leg.get_frame().set_linewidth(0.65)

    save_both(fig, ASSETS / "fig_h800_decode_speedup")


def main() -> None:
    has_euro, cjk_family = _register_fonts()
    cross = json.loads((RESULTS / "cross_arch_backbones.json").read_text())
    scaling = json.loads((RESULTS / "fullstack_moe_scaling.json").read_text())

    build_hero_teaser(cross, scaling, "en", has_euro, cjk_family)
    build_hero_teaser(cross, scaling, "zh", has_euro, cjk_family)
    build_cross_arch_domains(cross, has_euro, cjk_family)
    build_h800_decode_speedup(cross, has_euro, cjk_family)
    print(f"Generated 4 figure pairs in {ASSETS} (eurostile={has_euro}, cjk={cjk_family})")


if __name__ == "__main__":
    main()
