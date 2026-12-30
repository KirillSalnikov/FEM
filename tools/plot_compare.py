#!/usr/bin/env python3
"""Compare angular Mueller matrices. The two inputs must use the same physical units."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, FuncFormatter

from compare_mbs import angular_error, table

INK = "#112e44"
BLUE = "#1f5397"
TEAL = "#00685f"
ORANGE = "#d15616"
RED = "#9c2935"
MUTED = "#456079"
LINE = "#d4dfe8"
STYLE = {"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
         "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": LINE,
         "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
         "axes.labelcolor": INK, "axes.unicode_minus": True}


def number(x, digits=3):
    return f"{x:.{digits}g}".replace(".", ",").replace("e-0", "e−").replace("e-", "e−")


def page(title, subtitle, category, index, legend=()):
    fig = plt.figure(figsize=(16.5, 11.68))
    fig.text(.05, .947, category, fontsize=12, color=TEAL, weight="bold")
    fig.text(.955, .947, f"{index:02d}", ha="right", fontsize=12, color=TEAL)
    fig.text(.05, .891, title, size=22, weight="bold", color=INK)
    fig.text(.05, .852, subtitle, size=12, color=MUTED)
    if legend:
        fig.legend(handles=legend, bbox_to_anchor=(.96, .945), loc="upper right",
                   handlelength=2.9, fontsize=11, framealpha=1., edgecolor="#afc7d8")
    return fig


def grid(ax, theta):
    if len(theta) > 1:
        ax.set_xlim(theta[0], theta[-1])
    if theta[0] == 0 and theta[-1] == 180:
        ax.xaxis.set_major_locator(FixedLocator(np.arange(0, 181, 30)))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: number(x, 4)))
    ax.tick_params(length=2.5, labelsize=9, pad=2)
    ax.grid(color="#e1e9ef", linewidth=.65)


def summary(meta):
    return (f"Максимум  {number(meta['max_pct'], 4)}%   ·   {meta['worst_element']} "
            f"при {number(meta['theta_deg'], 5)}°         Медиана по углам  "
            f"{number(meta['median_angle_max_pct'], 4)}%         Порог "
            f"{number(meta['tolerance_pct'])}% выдержан на "
            f"{meta['angles_passing']} из {meta['points']} углов")


def plot_pair(pdf, fem, mbs, title, note="", method="FEM", reference="MBS-fast",
              tolerance=1., start=1):
    """Add two pages, with one panel per matrix element. Return all comparison statistics."""
    meta = angular_error(fem, mbs, tolerance)
    test, ref = table(fem), table(mbs)
    theta = test["theta_deg"]
    legend = [Line2D([], [], lw=2.5, color=BLUE, label=reference),
              Line2D([], [], lw=1.8, color=ORANGE, ls=(0, (5, 2)), label=method)]
    caption = (f"{title}     /     " + r"$ka_{\rm eq}=$" + f"{meta['ka']:g}"
               + f"     /     {meta['points']} угл.     /     {meta['elements']} общих элементов")
    stats = summary(meta)
    for error in (False, True):
        hdr = "Расхождение по углам" if error else "Матрица Мюллера"
        text = (r"$e_{ij}=100\,|M_{ij}^{(1)}-M_{ij}^{(2)}|/M_{11}^{(2)}$"
                + f"     (1) {method}      (2) {reference}     •     Верхняя подпись показывает максимум и угол."
                if error else "Интенсивность показана в исходных единицах. Остальные элементы разделены на собственное "
                              r"$M_{11}$ каждой программы.")
        fig = page(hdr, text, caption, start + int(error), () if error else legend)
        mat = fig.add_gridspec(4, 4, left=.08, right=.959, bottom=.131, top=.793,
                               hspace=.60, wspace=.34)
        for i in range(16):
            ax = fig.add_subplot(mat[i//4, i%4])
            ij = f"{i//4+1}{i%4+1}"
            key = "M" + ij
            label = (r"$e_{"+ij+r"}$, %" if error else
                     r"$M_{"+ij+r"}$" + (r"$\,/\, M_{11}$" if i else ""))
            ax.set_title(label, loc="left", fontsize=11.8, pad=5, color=INK)
            if key not in test or key not in ref:
                ax.axis("off")
                ax.text(.5, .5, "Нет общего столбца", ha="center",
                        va="center", color=MUTED, transform=ax.transAxes)
                continue
            grid(ax, theta)
            floor = max(np.abs(mat0[key]/mat0["M11"]).max() for mat0 in (test, ref))
            if floor < 1.e-13:
                ax.set_ylim(-1., 1.)
                ax.set_yticks([0])
                ax.axhline(0., color=TEAL, lw=1.3)
                message = r"обе величины $<10^{-13}\,M_{11}$"
                ax.text(.5, .71, message, ha="center", fontsize=9.4, transform=ax.transAxes, color=MUTED)
                continue
            if error:
                e = 100. * np.abs(test[key] - ref[key]) / ref["M11"]
                j = e.argmax()
                top = max(e[j], 1.e-12)
                if top >= .3*tolerance:
                    top = max(top, tolerance)
                    ax.axhline(tolerance, color=BLUE, ls=(0, (4, 3)), lw=.9)
                ax.set_ylim(0, 1.13*top)
                ax.fill_between(theta, 0, e, color=TEAL, alpha=.10)
                ax.plot(theta, e, lw=1.35, color=TEAL)
                ax.scatter(theta[j], e[j], s=21, color=RED, edgecolor="white", lw=.55,
                           clip_on=False, zorder=4)
                ax.set_title(f"{number(e[j])}% при {number(theta[j], 5)}°", loc="right", pad=5,
                             fontsize=10.4, color=RED if e[j] > tolerance else MUTED)
            else:
                if i == 0:
                    ax.set_yscale("log")
                for data, handle in zip((ref, test), legend):
                    y = data[key]/data["M11"] if i else data[key]
                    ax.plot(theta, y, color=handle.get_color(), lw=1.65 if data is ref else 1.2,
                            ls="-" if data is ref else (0, (5, 2)), marker="." if len(y) < 3 else None)
        fig.text(.51, .090, "Угол рассеяния θ, градусы", ha="center", color=INK, size=11)
        fig.text(.05, .053, stats, fontsize=12.3, weight="bold", color=INK)
        fig.text(.05, .023, note or "Медиана вычислена по максимальному расхождению общих элементов "
                 "на каждом угле. Расхождение характеризует согласие двух расчётов.", color=MUTED, fontsize=11)
        pdf.savefig(fig)
        plt.close(fig)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fem", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--title", default="Сравнение по углам")
    parser.add_argument("--method", default="FEM")
    parser.add_argument("--reference-label", default="MBS-fast")
    parser.add_argument("--limit-pct", type=float, default=1.)
    parser.add_argument("--output", type=Path, required=True)
    arg = parser.parse_args()
    if arg.output.suffix.lower() != ".pdf":
        parser.error("use a .pdf path")
    if arg.output.exists() and any(arg.output.samefile(src) for src in (arg.fem, arg.reference)):
        parser.error("the report cannot replace an input")
    # Validate both diagrams before opening a possibly existing report.
    angular_error(arg.fem, arg.reference, arg.limit_pct)
    arg.output.parent.mkdir(exist_ok=True, parents=True)
    with plt.rc_context(STYLE), PdfPages(arg.output, metadata={"Title": arg.title}) as pdf:
        stats = plot_pair(pdf, arg.fem, arg.reference, arg.title, method=arg.method,
                          reference=arg.reference_label, tolerance=arg.limit_pct)
    print(summary(stats))


if __name__ == "__main__":
    main()
