"""用 11 个温阻数据点拟合直线，生成报告图 6。"""

from pathlib import Path
from statistics import linear_regression

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

TEMPERATURES = (10.2, 15.0, 19.9, 25.0, 30.0, 34.9, 40.0, 45.0, 50.0, 55.0, 59.9)
RESISTANCES_MOHM = (4.696, 4.769, 4.861, 4.961, 5.050, 5.138, 5.231, 5.328, 5.424, 5.526, 5.619)
ALPHA_REF = 4.33e-3


def main():
    slope, intercept = linear_regression(TEMPERATURES, RESISTANCES_MOHM)
    alpha = slope / intercept
    error = abs(alpha - ALPHA_REF) / ALPHA_REF * 100

    available_fonts = set(font_manager.get_font_names())
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC", "SimSun"):
        if name in available_fonts:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            point_label, line_label = "实测数据", "线性拟合"
            error_label = f"相对误差：{error:.2f}%"
            break
    else:
        point_label, line_label = "Measured", "Linear fit"
        error_label = f"Relative error: {error:.2f}%"

    fig, ax = plt.subplots(figsize=(6.4, 3.25), layout="constrained")
    edges = (min(TEMPERATURES), max(TEMPERATURES))
    ax.plot(edges, [slope * t + intercept for t in edges], lw=1.4, color="#375D79", label=line_label)
    ax.scatter(TEMPERATURES, RESISTANCES_MOHM, s=29, color="white", edgecolor="#173955",
               linewidth=1.2, zorder=3, label=point_label)
    ax.set(xlabel=r"$t$ / °C", ylabel=r"$R_t$ / m$\Omega$", xlim=(7, 63), ylim=(4.61, 5.69))
    ax.set_xticks(range(10, 61, 10))
    ax.set_yticks([4.7, 4.9, 5.1, 5.3, 5.5])
    ax.grid(color="#DDE4EA", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", frameon=False)
    ax.text(0.97, 0.08, error_label, transform=ax.transAxes, ha="right", va="bottom")

    path = Path(__file__).resolve().parent / "figures" / "图6.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"slope={slope * 1e-3:.9g} ohm/degC, intercept={intercept * 1e-3:.9g} ohm")
    print(f"alpha={alpha:.9g} 1/K, relative error={error:.2f}%")


if __name__ == "__main__":
    main()
