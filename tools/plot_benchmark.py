#!/usr/bin/env python3
"""Regenerate the orientation / T-matrix comparison from measured process times."""
import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from plot_compare import INK, BLUE, ORANGE, TEAL, RED, MUTED, STYLE, number

DOCS = Path(__file__).resolve().parents[1] / "docs"


def measurements(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = {row["case"]: row for row in rows}
    if not data or len(data) != len(rows):
        raise ValueError("empty table or duplicate case name")
    for row in rows:
        a, b = map(float, [row["fem_wall_s"], row["mbs_wall_s"]])
        passed = int(row["pass_1pct"])
        if (min(a, b) <= 0 or not np.isfinite(a+b) or
                (row["speedup"] and not np.isclose(float(row["speedup"]), b/a)) or
                not 0 <= passed <= int(row["angles"]) or
                (passed == int(row["angles"])) != (float(row["max_pct"]) <= 1)):
            raise ValueError("inconsistent results in " + row["case"])
    return data


def series(rows, key):
    return np.array([float(r[key]) for r in rows])


def axes(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=14, fontweight="bold", color=INK, loc="left", pad=12)
    ax.set_xlabel(xlabel, labelpad=5)
    ax.set_ylabel(ylabel, labelpad=7)
    ax.grid(color="#e1e9ef", linewidth=.8)
    ax.tick_params(length=3)


def ticks(axis, values):
    axis.set_major_locator(FixedLocator(values))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(lambda x, _: number(x, 5)))


def times(ax, rows, yticks):
    x = series(rows, "ka")
    for key, color, name in (("mbs_wall_s", BLUE, "MBS-fast"), ("fem_wall_s", ORANGE, "FEM")):
        ax.loglog(x, series(rows, key), "-o", label=name, lw=2.2, ms=6, color=color)
    ticks(ax.xaxis, x)
    ticks(ax.yaxis, yticks)
    ax.set_ylim(yticks[0]*.85, yticks[-1]*1.18)
    ax.margins(x=.07)
    ax.legend(loc="upper left", framealpha=1., ncol=2, edgecolor="#afc7d8")


def overview(data):
    fig, axs = plt.subplots(2, 2, figsize=(13.6, 9.1))
    fig.subplots_adjust(left=.086, right=.966, top=.856, bottom=.147, wspace=.23, hspace=.51)
    fig.text(.045, .953, "Столбик и другие формы   /   Усреднение по ориентациям",
             fontsize=20, color=INK, weight="bold")
    fig.text(.045, .912, "RTX 3090 Ti     •     181 угол     •     n = 1,3116     •     λ = 0,532 мкм     "
             "•     полное время процесса, включая запуск и запись", color=MUTED, size=11)
    direct = [data[f"col{x}"] for x in (40, 80, 200, 400)]
    tm = [data[f"T{x}"] for x in (10, 20, 40, 80)]
    ka = r"Размер $ka_{\rm eq}$"
    axes(axs[0, 0], "Численное среднее   ·   допуск 1%", ka, "Время, с")
    times(axs[0, 0], direct, [.5, 1, 5, 20, 100, 500, 2000])
    axes(axs[0, 1], "Построение, усреднение и запись T-матрицы", ka, "Время, с")
    times(axs[0, 1], tm, [.5, 1, 2, 5, 10, 20])

    ax = axs[1, 0]
    axes(ax, "Расхождение численных средних", ka, r"Доля от $M_{11}$ MBS-fast, %")
    x = series(direct, "ka")
    ax.axhline(1., color=RED, linestyle="--", lw=1.5)
    for name, key, color in (("Максимум", "max_pct", ORANGE), ("Медиана", "median_pct", TEAL)):
        ax.semilogx(x, series(direct, key), "-o", lw=2.2, ms=6, color=color, label=name)
    ax.set_ylim(0, 1.33)
    ticks(ax.yaxis, [0, .25, .5, .75, 1, 1.25])
    ticks(ax.xaxis, x)
    ax.margins(x=.07)
    ax.legend(loc="center left", ncol=2, framealpha=1., edgecolor="#afc7d8")

    ax = axs[1, 1]
    shapes = [("col200", "Столбик"), ("cube200", "Куб"), ("d6200", "Дрокстал"),
              ("hollow200", "Полый"), ("tip6200", "Пуля"), ("tetra200", "Тетраэдр")]
    rows = [data[k] for k, _ in shapes]
    axes(ax, r"Отношение времён при $ka_{\rm eq}=200$", "Время MBS-fast / время FEM", "")
    values = series(rows, "speedup")
    passed = series(rows, "pass_1pct") == series(rows, "angles")
    bars = ax.barh([n for _, n in shapes], values, color=np.where(passed, TEAL, "#889eb1"), height=.61)
    ax.invert_yaxis()
    ax.grid(False, axis="y")
    ax.set_xlim(0, max(values)*1.36)
    ax.axvline(100., lw=1.25, ls="--", color=INK)
    for bar, value, row in zip(bars, values, rows):
        ax.text(max(100., value)+3, bar.get_y()+.5*bar.get_height(),
                f"{number(value, 3)}×  ·  {row['pass_1pct']}", color=INK, va="center", size=10)
    fig.text(.045, .059, "Слева внизу взят максимум по 16 элементам на каждом угле. Справа указаны "
             "отношение времён и число углов с расхождением до 1% из 181.", size=10.4, color=INK)
    fig.text(.045, .029, "Зелёные полосы означают прохождение всех углов. Серые показывают случаи "
             "превышения порога. Вверху справа порядки разложения двух кодов совпадают.", size=10.4, color=MUTED)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DOCS/"benchmark.csv")
    parser.add_argument("--output", type=Path, default=DOCS/"benchmark.svg")
    opt = parser.parse_args()
    if opt.output.resolve() == opt.csv.resolve():
        parser.error("output cannot replace the measurements")
    metadata = {"Date": None} if opt.output.suffix == ".svg" else None
    with plt.rc_context({**STYLE, "svg.hashsalt": "fem-bench", "svg.fonttype": "none"}):
        fig = overview(measurements(opt.csv))
        fig.savefig(opt.output, facecolor="white", metadata=metadata)
        plt.close(fig)
    if metadata:
        lines = opt.output.read_text().splitlines()
        opt.output.write_text("".join(line.rstrip() + "\n" for line in lines))


if __name__ == "__main__":
    main()
