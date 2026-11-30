"""Figures of the slides on the state of the ICML draft, from the facts of experiments/implicit_weights.

The data, colours and line styles are those of Figure 2 of paper_icml (paper_icml/figures/make_figures.py), drawn with
larger fonts for the slides:

  icml_networks.png: (a) S_alpha and (b) the root mean square bias net of the Monte Carlo error against n at the second
      truths for the eight large networks of one seed and the Gaussian process plug-in without and with the
      augmentation along alpha_0 (tau = 0.1), and (c) the mean S_alpha per first truth of the 24 large networks at
      n = 500 against S_tr(c) at the fitted c;
  icml_augmented.png: S_alpha against n at the second truths for the four groups of large networks of E24 (trained on
      the training prior or on the augmented prior, without or with the propensity column) beside the plug-in with
      tau = 0 and 0.1, on the training prior and under strong confounding;
  icml_overview.png and icml_blocktest.png: Figure 1 and the figure of the block test of the paper as images.

icml_weights.png and icml_s1.png are not produced by this script: they are the figure of the networks and the figure of
the five pretraining variants of the current manuscript (branch antigravity, figure functions figure_networks and
figure_appendix_s1 of paper_icml/figures/make_figures.py), redrawn with descriptive legend labels and converted with
pdftoppm -r 220.

Run from this folder with the Python environment of the paper figures: python make_figures_icml.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER_FIGURES = HERE.parents[1] / "paper_icml" / "figures"
sys.path.insert(0, str(PAPER_FIGURES))

import make_figures as M  # noqa: E402  (sets the matplotlib style of the paper)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

plt = M.plt
plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "axes.titlesize": 15, "legend.fontsize": 14,
                     "xtick.labelsize": 13, "ytick.labelsize": 13, "lines.linewidth": 2.0, "lines.markersize": 7,
                     "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9,
                     "xtick.major.size": 4, "ytick.major.size": 4, "savefig.pad_inches": 0.05})
LABELLED = [40, 80, 250, 500, 1000, 2000]
BIG = {"markersize": 8.0}


def styled(style: dict) -> dict:
    """A line style of the paper with larger markers for the slides."""
    out = dict(style)
    out["markersize"] = out.get("markersize", 4) * 1.8
    return out


def s_alpha_axis(ax) -> None:
    ax.axhline(0, color=M.GRAY, linestyle=(0, (1, 1.5)), linewidth=1.0)
    ax.set_ylim(-0.6, 0.02)
    ax.set_yticks([-0.6, -0.4, -0.2, 0])
    ax.set_yticklabels([r"$-0.6$", r"$-0.4$", r"$-0.2$", "0"])
    ax.set_ylabel(r"$S_\alpha$")


def title_below(ax, text: str) -> None:
    ax.text(0.5, -0.30, text, transform=ax.transAxes, ha="center", va="top")


def networks_figure(F: dict) -> None:
    fs, fb, fe = F["scale"], F["e18"]["part_b"], F["e20"]["part_e"]["second"]
    fo = F["overlap"]
    small, scaled = [40, 80], [100, 250, 500, 2000]
    ns = small + scaled
    ns_gp = sorted(int(n) for n in fe)
    fig = plt.figure(figsize=(13.0, 5.0))
    ax_s = fig.add_axes((0.06, 0.36, 0.33, 0.60))
    ax_b = fig.add_axes((0.47, 0.36, 0.30, 0.60))
    ax_c = fig.add_axes((0.83, 0.36, 0.165, 0.60))
    for p in M.PRIORS:
        col = M.PRIOR_COLOUR[p]
        s_net = ([fb["small"][p][str(n)]["s_alpha"]["value"] for n in small]
                 + [fb["scaled"][p][str(n)]["s_alpha"]["value"] for n in scaled])
        rms_net = ([fb["small"][p][str(n)]["rms_bias_net"]["value"] for n in small]
                   + [fs[f"trend/seed1000/{p}/plugin/{n}"]["rms_bias_net"] for n in scaled])
        gp = [fe[str(n)][p]["alpha"]["taus"]["0"] for n in ns_gp]
        aug = [fe[str(n)][p]["alpha"]["taus"]["0.1"] for n in ns_gp]
        ax_s.plot(ns, s_net, color=col, zorder=4, **styled(M.NETWORK_STYLE))
        ax_s.plot(ns_gp, [c["s_alpha"]["value"] for c in gp], color=col, zorder=3, **styled(M.GP_STYLE))
        ax_s.plot(ns_gp, [c["s_alpha"]["value"] for c in aug], color=col, zorder=2, **styled(M.AUGMENTED_STYLE))
        ax_b.plot(ns, rms_net, color=col, zorder=4, **styled(M.NETWORK_STYLE))
        ax_b.plot(ns_gp, [c["rms_bias_net"]["value"] for c in gp], color=col, zorder=3, **styled(M.GP_STYLE))
        ax_b.plot(ns_gp, [c["rms_bias_net"]["value"] for c in aug], color=col, zorder=2, **styled(M.AUGMENTED_STYLE))
    s_alpha_axis(ax_s)
    M.log_n_axis(ax_s, ns_gp, LABELLED)
    ax_b.set_yscale("log")
    ax_b.set_ylim(0.004, 0.65)
    ax_b.yaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3]))
    ax_b.yaxis.set_minor_locator(NullLocator())
    ax_b.set_yticklabels(["0.01", "0.03", "0.1", "0.3"])
    ax_b.set_ylabel(r"standard deviations of $Y$")
    M.log_n_axis(ax_b, ns_gp, LABELLED)
    lo, hi = -0.65, 0.05
    ax_c.plot([lo, hi], [lo, hi], color=M.GRAY, linestyle=(0, (4, 2)), linewidth=1.0, zorder=1)
    for p in M.PRIORS:
        truths = fo["groups"]["large24"]["sizes"]["500"][p]["per_truth"]
        for x, y, o in zip(truths["reference_c_star"], truths["s_alpha"], truths["o_min"], strict=True):
            face = "white" if o > fo["fixed_c"] else M.PRIOR_COLOUR[p]
            ax_c.plot([x], [y], color=M.PRIOR_COLOUR[p], marker="o", markersize=7, markerfacecolor=face,
                      markeredgewidth=1.2, linestyle="none", zorder=3)
    for axis in (ax_c.xaxis, ax_c.yaxis):
        axis.set_major_locator(FixedLocator([-0.6, -0.4, -0.2, 0]))
        axis.set_ticklabels([r"$-0.6$", r"$-0.4$", r"$-0.2$", "0"])
    ax_c.set_xlim(lo, hi)
    ax_c.set_ylim(lo, hi)
    ax_c.set_xlabel(r"$S_{\mathrm{tr}}(c)$ at the fitted $c$")
    ax_c.set_ylabel(r"$S_\alpha$")
    ax_c.grid(color=M.GRID, linewidth=0.7)
    ax_c.set_axisbelow(True)
    for ax in (ax_s, ax_b):
        M.value_grid(ax)
        ax.set_xlabel(r"sample size $n$")
    title_below(ax_s, r"(a) $S_\alpha$, second truths")
    title_below(ax_b, "(b) root mean square bias, second truths")
    title_below(ax_c, r"(c) first truths, $n=500$")
    handles = [Line2D([], [], color=M.PRIOR_COLOUR[p], marker="o", markersize=8, linewidth=2.0,
                      label=M.PRIOR_NAME[p]) for p in M.PRIORS]
    handles += [Line2D([], [], color="black", label="eight large networks", **styled(M.NETWORK_STYLE)),
                Line2D([], [], color="black", label=r"GP plug-in ($\tau=0$)", **styled(M.GP_STYLE)),
                Line2D([], [], color="black", label=r"GP augmented along $\alpha_0$ ($\tau=0.1$)",
                       **styled(M.AUGMENTED_STYLE)),
                Line2D([], [], color="black", marker="o", markersize=7, markerfacecolor="white", markeredgewidth=1.2,
                       linestyle="none", label=r"(c) propensities in $(0.05,0.95)$")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), handlelength=2.6,
               columnspacing=2.0)
    fig.savefig(HERE / "figures" / "icml_networks.png", dpi=150)
    plt.close(fig)


def augmented_figure(F: dict) -> None:
    f24, f24gp = F["e24"]["groups"], F["e24"]["gp"]["second_truths"]
    ns_24 = sorted({int(k.split("/n")[1]) for k in f24["base"] if k.startswith("second/train/n")})
    fig = plt.figure(figsize=(13.0, 5.0))
    axes = {"train": fig.add_axes((0.065, 0.38, 0.41, 0.58)), "hard": fig.add_axes((0.575, 0.38, 0.41, 0.58))}
    for p, ax in axes.items():
        col = M.PRIOR_COLOUR[p]
        for tau, style in (("0", M.GP_STYLE), ("0.1", M.AUGMENTED_STYLE)):
            ax.plot(ns_24, [f24gp[f"{p}/n{n}/tau{tau}"]["s_alpha"]["value"] for n in ns_24], color=col, zorder=2,
                    alpha=0.75, **styled(style))
        for group, style in M.E24_STYLE.items():
            ax.plot(ns_24, [f24[group][f"second/{p}/n{n}"]["s_alpha"]["value"] for n in ns_24], color=col,
                    zorder=3, **styled(style))
        s_alpha_axis(ax)
        M.log_n_axis(ax, ns_24, LABELLED)
        M.value_grid(ax)
        ax.set_xlabel(r"sample size $n$")
        title_below(ax, f"({'a' if p == 'train' else 'b'}) {M.PRIOR_NAME[p]}, second truths")
    groups = [Line2D([], [], color="black", label=f"networks: {M.E24_NAME[g]}", **styled(M.E24_STYLE[g]))
              for g in M.E24_STYLE]
    groups += [Line2D([], [], color="black", label=r"GP plug-in ($\tau=0$)", **styled(M.GP_STYLE)),
               Line2D([], [], color="black", label=r"GP augmented ($\tau=0.1$)", **styled(M.AUGMENTED_STYLE))]
    fig.legend(handles=groups, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), handlelength=3.0,
               columnspacing=2.0)
    fig.savefig(HERE / "figures" / "icml_augmented.png", dpi=150)
    plt.close(fig)


def schematics() -> None:
    for pdf, png in (("overview_a.pdf", "icml_overview"), ("overview_b.pdf", "icml_blocktest")):
        subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(PAPER_FIGURES / pdf),
                        str(HERE / "figures" / png)], check=True)


def main() -> None:
    F = M.load(M.FACTS)
    networks_figure(F)
    augmented_figure(F)
    schematics()
    print("written icml_networks.png, icml_augmented.png, icml_overview.png and icml_blocktest.png")


if __name__ == "__main__":
    main()
