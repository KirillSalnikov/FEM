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
    sizes = [40, 80, 200, 400]
    if "col1000_pairs" in data:
        sizes.append(1000)
    direct = [data[f"col{x}_pairs"] for x in sizes]
    tm = [data[f"T{x}_ring"] for x in (10, 20, 40, 80)]
    ka = r"Размер $ka_{\rm eq}$"
    axes(axs[0, 0], "Столбик   ·   усреднение по направлениям", ka, "Время, с")
    time_ticks = [.5, 1, 5, 20, 100, 500, 2000]
    while time_ticks[-1] < max(series(direct, "mbs_wall_s")):
        time_ticks.append(time_ticks[-1]*5)
    times(axs[0, 0], direct, time_ticks)
    axes(axs[0, 1], "Построение, усреднение и запись T-матрицы", ka, "Время, с")
    times(axs[0, 1], tm, [.5, 1, 2, 5, 10, 20])

    ax = axs[1, 0]
    axes(ax, "Расхождение численных средних", ka, r"Доля от $M_{11}$ MBS-fast, %")
    x = series(direct, "ka")
    ax.axhline(1., color=RED, linestyle="--", lw=1.5)
    for name, key, color in (("Максимум", "max_pct", ORANGE), ("Медиана", "median_pct", TEAL)):
        ax.semilogx(x, series(direct, key), "-o", lw=2.2, ms=6, color=color, label=name)
    limit = max(1.25, np.ceil(4*max(series(direct, "max_pct")))/4)
    ax.set_ylim(0, limit+.08)
    ticks(ax.yaxis, np.arange(0., limit+.01, .25 if limit <= 1.5 else .5))
    ticks(ax.xaxis, x)
    ax.margins(x=.07)
    ax.legend(loc="center left", ncol=2, framealpha=1., edgecolor="#afc7d8")

    ax = axs[1, 1]
    shapes = [("col200_pairs", "Столбик"), ("cube200", "Куб"), ("d6200", "Дрокстал"),
              ("hollow200", "Полый"), ("tip6200", "Пуля"), ("tetra200", "Тетраэдр")]
    rows = [data[k] for k, _ in shapes]
    axes(ax, r"Отношение времён при $ka_{\rm eq}=200$", "Время MBS-fast / время FEM", "")
    values = series(rows, "speedup")
    passed = series(rows, "pass_1pct") == series(rows, "angles")
    bars = ax.barh([n for _, n in shapes], values, color=np.where(passed, TEAL, "#889eb1"), height=.61)
    ax.invert_yaxis()
    ax.grid(False, axis="y")
    ax.set_xlim(0, max(values)*1.54)
    ax.axvline(100., lw=1.25, ls="--", color=INK)
    for bar, value, row in zip(bars, values, rows):
        ax.text(max(100., value)+3, bar.get_y()+.5*bar.get_height(),
                f"{number(value, 3)}×  ·  {row['pass_1pct']}", color=INK, va="center", size=10)
    fig.text(.045, .059, "Слева у столбика допуски FEM 0,65% и MBS-fast 1%. Внизу слева для каждого угла "
             "взят максимум по 16 элементам. Пунктир отмечает 1%.", size=10.4, color=INK)
    fig.text(.045, .029, "Справа внизу указаны отношение времён и число углов в пределах 1% из 181. "
             "Серый цвет отмечает случаи с превышением хотя бы на одном угле.", size=10.4, color=MUTED)
    return fig


def windows(data, path):
    """Show every checked angle, including those outside the original maxima."""
    with path.open(newline="") as stream:
        points = list(csv.DictReader(stream))
    groups = []
    labels = {"col": "Столбик", "cube": "Куб", "tetra": "Тетраэдр",
              "tip6": "Пуля", "d6": "Дрокстал", "elbow": "Г-образная призма"}
    for row in points:
        key, angle = row["case"], int(row["theta_deg"])
        if any(data[key][field] != row[field] for field in ("shape", "ka")):
            raise ValueError(f"{key} does not match the main table")
        if not groups or groups[-1][-1]["case"] != key or int(groups[-1][-1]["theta_deg"])+1 != angle:
            groups.append([])
        groups[-1].append(row)
    if not groups or len({(p["case"], p["theta_deg"]) for p in points}) != len(points):
        raise ValueError("empty windows or duplicate angles")
    base, tight = "F_vs_M1_pct", "F_vs_M04_pct"
    for field in (base, tight):
        values = series(points, field)
        if not (np.isfinite(values).all() and (values >= 0).all()):
            raise ValueError("invalid error in " + field)
    fig, panels = plt.subplots(1, len(groups), sharey=True, squeeze=False, figsize=(13.6, 6.4),
                               gridspec_kw={"width_ratios": [len(g) for g in groups]})
    fig.subplots_adjust(left=.077, right=.965, top=.646, bottom=.233, wspace=.23)
    fig.text(.044, .925, "Как уточнение MBS-fast влияет на расхождение с FEM",
             fontsize=18, color=INK, weight="bold")
    fig.text(.044, .86, "Проверка выбранных углов с неизменным решением FEM. На каждом угле учтены все 16 элементов.",
             color=MUTED, size=11.2)
    ymax = max(max(series(points, f)) for f in (base, tight))
    ylim = max(1.2, np.ceil(5*ymax)/5+.04)
    for ax, rows in zip(panels[0], groups):
        coord = np.arange(len(rows))
        label = labels[rows[0]["shape"]]
        ax.set_title(label+"\n$ka="+rows[0]["ka"]+"$", size=10.4, weight="bold", color=INK, pad=8)
        for field, offset, color, label in ((base, -.19, BLUE, "MBS-fast   ·   допуск 1%   ·   GPU"),
                                              (tight, .19, ORANGE, "MBS-fast   ·   допуск 0,4%   ·   CPU")):
            ax.bar(coord+offset, series(rows, field), width=.35, color=color, label=label)
        ax.axhline(1., color=RED, linestyle="--", linewidth=1.1)
        ax.set_ylim(0, ylim)
        ax.set_xlim(-.58, len(rows)-.42)
        ax.set_xticks(coord, [p["theta_deg"]+"°" for p in rows], size=9.4, rotation=35)
        ticks(ax.yaxis, np.arange(0., ylim+.001, .2))
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color="#e1e9ef", lw=.8)
    panels[0, 0].set_ylabel(r"Максимум $|\Delta M_{ij}|/M_{11}^{\rm MBS}$, %", labelpad=8)
    handles, labels = panels[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(.040, .792), ncol=2,
               frameon=True, edgecolor="#afc7d8", fontsize=10.3)
    fig.text(.077, .113, "Угол рассеяния θ. В каждом окне показаны соседние углы с шагом 1°. Пунктир отмечает 1%.",
             color=INK, size=11)
    fig.text(.077, .054, "Выборочные расчёты на CPU проверяют чувствительность к опорному решению. Для отдельных углов расхождение выросло.",
             color=MUTED, size=10.4)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DOCS/"benchmark.csv")
    parser.add_argument("--windows", type=Path, help="plot selected-angle checks from a second CSV")
    parser.add_argument("--output", type=Path)
    opt = parser.parse_args()
    if not opt.output:
        opt.output = DOCS/("benchmark_windows.svg" if opt.windows else "benchmark.svg")
    if opt.output.resolve() == opt.csv.resolve() or (opt.windows and opt.output.resolve() == opt.windows.resolve()):
        parser.error("output cannot replace the measurements")
    metadata = {"Date": None} if opt.output.suffix == ".svg" else None
    with plt.rc_context({**STYLE, "svg.hashsalt": "fem-bench", "svg.fonttype": "none"}):
        data = measurements(opt.csv)
        fig = windows(data, opt.windows) if opt.windows else overview(data)
        fig.savefig(opt.output, facecolor="white", metadata=metadata)
        plt.close(fig)
    if metadata:
        lines = opt.output.read_text().splitlines()
        opt.output.write_text("".join(line.rstrip() + "\n" for line in lines))


if __name__ == "__main__":
    main()
