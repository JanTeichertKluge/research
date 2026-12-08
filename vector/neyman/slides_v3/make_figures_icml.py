"""Figures of the slides on the state of the ICML draft, from the facts of experiments/implicit_weights.

The panels are those of Figure 1 of paper_icml (figure_networks with overlay=True in paper_icml/figures/make_figures.py,
written to networks_overlay.pdf), drawn with the data access, colours and line styles of that script and with larger
fonts for the slides, one figure per slide:

  icml_networks.png: panels (a) and (b) of Figure 1, S_alpha and the root mean square bias net of the Monte Carlo
      error against n at the 32 laws (second truths) per prior, for the eight large networks of one seed
      (facts_e18.json part_b at 40 and 80 rows and at 100 to 2,000 rows, facts_scale.json) and for the Gaussian process
      plug-in without and with the augmentation along alpha_0 with tau = 0.1 (facts_e20.json part_e);
  icml_weights.png: panel (c) of Figure 1, the weights of the rows, the mean of (2D - 1) w against the mean of 1 / pi
      in the eight intervals of the propensity at the 128 laws (third truths) per prior and n = 500, for the three
      networks trained on the training prior and the three trained on the augmented prior, without the propensity
      column (facts_e28.json, weights_of_rows, groups base and aug), with the line of inverse propensity weighting
      labelled in the plot and without the values of the coarse projection;
  icml_augmented.png: panels (d) and (e) of Figure 1, labelled (a) and (b), S_alpha against n at the 32 laws per prior
      for the four groups of the 2x2 design (trained on the training prior or on the augmented prior, without or with
      the propensity column, facts_e24.json groups) beside the Gaussian process plug-in with tau = 0 and 0.1
      (facts_e24.json gp).

The current paper has no overview figure, so this script does not produce icml_overview.png, which is an older image.

Run from this folder with the Python environment of the paper figures: python make_figures_icml.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "paper_icml" / "figures"))

import make_figures as M  # noqa: E402  (sets the matplotlib style of the paper)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

plt = M.plt
# Times New Roman has the metrics of Liberation Serif and stands in for it where the latter is not installed
plt.rcParams.update({"font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 15, "axes.labelsize": 15, "axes.titlesize": 15, "legend.fontsize": 14,
                     "xtick.labelsize": 13, "ytick.labelsize": 13, "lines.linewidth": 2.0, "lines.markersize": 7,
                     "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9,
                     "xtick.major.size": 4, "ytick.major.size": 4, "savefig.pad_inches": 0.05})
# 80 and 100 lie too close on the logarithmic axis for two labels, as in the paper
LABELLED = [40, 80, 250, 500, 1000, 2000]
# descriptive names of the four groups of the 2x2 design in place of the short names of the paper
E24_LABEL = {"base": "training prior, no column", "base_m": "training prior, propensity column",
             "aug": "augmented prior, no column", "aug_m": "augmented prior, propensity column"}
WEIGHT_GROUPS = ("base", "aug")
WEIGHT_LABEL = {"base": "networks trained on the training prior", "aug": "networks trained on the augmented prior"}


def styled(style: dict, factor: float = 1.8) -> dict:
    """A line style of the paper with larger markers for the slides."""
    return {**style, "markersize": style.get("markersize", 4) * factor}


def inch_axes(fig, x: float, y: float, w: float, h: float):
    """Axes placed in inches from the lower left corner of the figure."""
    width, height = fig.get_size_inches()
    return fig.add_axes((x / width, y / height, w / width, h / height))


def s_alpha_axis(ax) -> None:
    ax.axhline(0, color=M.GRAY, linestyle=(0, (1, 1.5)), linewidth=1.0)
    ax.set_ylim(-0.6, 0.02)
    ax.set_yticks([-0.6, -0.4, -0.2, 0])
    ax.set_yticklabels([r"$-0.6$", r"$-0.4$", r"$-0.2$", "0"])
    ax.set_ylabel(r"$S_\alpha$")


def n_axis(ax, ns: list[int]) -> None:
    M.log_n_axis(ax, ns, LABELLED)
    M.value_grid(ax)
    ax.set_xlabel(r"sample size $n$")


def networks_panels(F: dict, ax_s, ax_b) -> None:
    """Panels (a) and (b) of Figure 1."""
    fs, fb, fe = F["scale"], F["e18"]["part_b"], F["e20"]["part_e"]["second"]
    small, scaled = [40, 80], [100, 250, 500, 2000]
    ns = small + scaled
    ns_gp = sorted(int(n) for n in fe)
    for p in M.PRIORS:
        col = M.PRIOR_COLOUR[p]
        s_net = ([fb["small"][p][str(n)]["s_alpha"]["value"] for n in small]
                 + [fb["scaled"][p][str(n)]["s_alpha"]["value"] for n in scaled])
        rms_net = ([fb["small"][p][str(n)]["rms_bias_net"]["value"] for n in small]
                   + [fs[f"trend/seed1000/{p}/plugin/{n}"]["rms_bias_net"] for n in scaled])
        gp = [fe[str(n)][p]["alpha"]["taus"]["0"] for n in ns_gp]
        aug = [fe[str(n)][p]["alpha"]["taus"]["0.1"] for n in ns_gp]
        for ax, net, key in ((ax_s, s_net, "s_alpha"), (ax_b, rms_net, "rms_bias_net")):
            ax.plot(ns, net, color=col, zorder=4, **styled(M.NETWORK_STYLE))
            ax.plot(ns_gp, [c[key]["value"] for c in gp], color=col, zorder=3, **styled(M.GP_STYLE))
            ax.plot(ns_gp, [c[key]["value"] for c in aug], color=col, zorder=2, **styled(M.AUGMENTED_STYLE))
    s_alpha_axis(ax_s)
    ax_b.set_yscale("log")
    ax_b.set_ylim(0.004, 0.65)
    ax_b.yaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3]))
    ax_b.yaxis.set_minor_locator(NullLocator())
    ax_b.set_yticklabels(["0.01", "0.03", "0.1", "0.3"])
    ax_b.set_ylabel(r"standard deviations of $Y$")
    for ax in (ax_s, ax_b):
        n_axis(ax, ns_gp)


def weights_panel(F: dict, ax, marker: float) -> None:
    """Panel (c) of Figure 1 with overlay, with the markers of the paper scaled by marker, the line of inverse
    propensity weighting labelled along the line and without the values of the coarse projection."""
    f28 = F["e28"]["weights_of_rows"]["groups"]
    lo, hi, top = 0.75, 65, 40
    ax.plot([lo, hi], [lo, hi], color=M.GRAY, linestyle=(0, (4, 2)), linewidth=1.2, zorder=1)
    for k, p in enumerate(M.PRIORS):
        for j, group in enumerate(WEIGHT_GROUPS):
            x, y, err = M.profile_points(f28[group][f"{p}/n500"]["bins"].values())
            ax.errorbar(x, y, yerr=err, color=M.PRIOR_COLOUR[p], elinewidth=1.0, capsize=3.0, capthick=1.0,
                        zorder=4 - k - 0.5 * j, **styled(M.E24_STYLE[group], marker))
    for axis, scale in ((ax.xaxis, ax.set_xscale), (ax.yaxis, ax.set_yscale)):
        scale("log")
        axis.set_major_locator(FixedLocator([1, 3, 10, 30]))
        axis.set_minor_locator(NullLocator())
        axis.set_ticklabels(["1", "3", "10", "30"])
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, top)
    ax.set_xlabel(r"mean of $1/\pi(Z_i)$")
    ax.set_ylabel(r"mean of $(2D_i-1)w_i$")
    ax.grid(color=M.GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    # the label of the line of equality stands above the line and the points, at the angle of the line on the page
    (x0, y0), (x1, y1) = ax.transData.transform([(1.0, 1.0), (10.0, 10.0)])
    ax.text(2.5, 3.9, "inverse propensity weighting", rotation=math.degrees(math.atan2(y1 - y0, x1 - x0)),
            rotation_mode="anchor", ha="left", va="bottom", fontsize=13)


def prior_handles() -> list[Line2D]:
    return [Line2D([], [], color=M.PRIOR_COLOUR[p], marker="o", markersize=8, label=M.PRIOR_NAME[p])
            for p in M.PRIORS]


def networks_figure(F: dict) -> None:
    # in inches: two rows of the legend at the bottom, then the tick labels, axis labels and titles, then the panels
    width, panel, under, legend = 10.1, 2.4, 0.90, 0.85
    fig = plt.figure(figsize=(width, legend + under + panel + 0.1))
    bottom = legend + under
    ax_s = inch_axes(fig, 0.80, bottom, 4.10, panel)
    ax_b = inch_axes(fig, 5.85, bottom, 4.10, panel)
    networks_panels(F, ax_s, ax_b)
    titles = [r"(a) $S_\alpha$, 32 laws", "(b) root mean square bias, 32 laws"]
    for ax, title in zip((ax_s, ax_b), titles, strict=True):
        M.panel_title(ax, title, -0.64 / panel)
    height = fig.get_size_inches()[1]
    rows = [prior_handles(),
            [Line2D([], [], color="black", label="eight large networks", **styled(M.NETWORK_STYLE)),
             Line2D([], [], color="black", label=r"Gaussian process plug-in ($\tau=0$)", **styled(M.GP_STYLE)),
             Line2D([], [], color="black", label=r"augmented along $\alpha_0$, $\tau=0.1$",
                    **styled(M.AUGMENTED_STYLE))]]
    for k, handles in enumerate(rows):
        fig.legend(handles=handles, loc="lower center", ncol=len(handles),
                   bbox_to_anchor=(0.5, (0.40 - 0.40 * k) / height), handlelength=2.8, columnspacing=2.0)
    fig.savefig(HERE / "figures" / "icml_networks.png", dpi=150)
    plt.close(fig)


def weights_figure(F: dict) -> None:
    # in inches: three rows of the legend at the bottom, then the tick labels and the axis label, then the panel
    width, panel, under, legend = 7.0, 4.0, 0.75, 1.25
    fig = plt.figure(figsize=(width, legend + under + panel + 0.1))
    ax = inch_axes(fig, 0.95, legend + under, 5.95, panel)
    weights_panel(F, ax, 1.8)
    height = fig.get_size_inches()[1]
    rows = [prior_handles()] + [[Line2D([], [], color="black", label=WEIGHT_LABEL[g], **styled(M.E24_STYLE[g]))]
                                for g in WEIGHT_GROUPS]
    for k, handles in enumerate(rows):
        fig.legend(handles=handles, loc="lower center", ncol=len(handles),
                   bbox_to_anchor=(0.5, (0.80 - 0.40 * k) / height), handlelength=2.8, columnspacing=1.6)
    fig.savefig(HERE / "figures" / "icml_weights.png", dpi=150)
    plt.close(fig)


def augmented_figure(F: dict) -> None:
    f24, f24gp = F["e24"]["groups"], F["e24"]["gp"]["second_truths"]
    ns_24 = sorted({int(k.split("/n")[1]) for k in f24["base"] if k.startswith("second/train/n")})
    width, panel, under, legend = 13.0, 3.0, 0.90, 0.85
    fig = plt.figure(figsize=(width, legend + under + panel + 0.1))
    axes = {"train": inch_axes(fig, 0.80, legend + under, 5.70, panel),
            "hard": inch_axes(fig, 7.25, legend + under, 5.70, panel)}
    for k, (p, ax) in enumerate(axes.items()):
        col = M.PRIOR_COLOUR[p]
        for tau, style in (("0", M.GP_STYLE), ("0.1", M.AUGMENTED_STYLE)):
            ax.plot(ns_24, [f24gp[f"{p}/n{n}/tau{tau}"]["s_alpha"]["value"] for n in ns_24], color=col, zorder=2,
                    **styled(style))
        for group, style in M.E24_STYLE.items():
            ax.plot(ns_24, [f24[group][f"second/{p}/n{n}"]["s_alpha"]["value"] for n in ns_24], color=col,
                    zorder=3, **styled(style))
        s_alpha_axis(ax)
        n_axis(ax, ns_24)
        M.panel_title(ax, rf"({'ab'[k]}) $S_\alpha$ of the four groups, {M.PRIOR_NAME[p]}, 32 laws", -0.64 / panel)
    height = fig.get_size_inches()[1]
    groups = [Line2D([], [], color="black", label=E24_LABEL[g], **styled(M.E24_STYLE[g])) for g in M.E24_STYLE]
    groups += [Line2D([], [], color="black", label=r"Gaussian process plug-in ($\tau=0$)", **styled(M.GP_STYLE)),
               Line2D([], [], color="black", label=r"augmented along $\alpha_0$, $\tau=0.1$",
                      **styled(M.AUGMENTED_STYLE))]
    # the legend fills its three columns from the top, so the four groups take the first two columns
    fig.legend(handles=groups, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.0), handlelength=3.0, columnspacing=2.0)
    fig.savefig(HERE / "figures" / "icml_augmented.png", dpi=150)
    plt.close(fig)


def main() -> None:
    F = M.load(M.FACTS)
    networks_figure(F)
    weights_figure(F)
    augmented_figure(F)
    print("written icml_networks.png, icml_weights.png and icml_augmented.png")


if __name__ == "__main__":
    main()
