"""换算 Cu50 温阻数据，拟合直线并生成报告的图 4。"""

from pathlib import Path
from statistics import correlation, linear_regression

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

TEMPERATURES = (14.2, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0)
VOLTAGES_MV = (0.0, 58.0, 85.2, 111.1, 137.3, 162.3, 187.0, 211, 236)
SUPPLY_V = 6.0
BALANCE_R_OHM = 55.5
ALPHA_REF = 4.28e-3  # Cu50 分度，R(100 °C) / R(0 °C) = 1.4280


def fit_data():
    voltages = tuple(mv / 1000 for mv in VOLTAGES_MV)
    increments = tuple(4 * BALANCE_R_OHM * u / (SUPPLY_V - 2 * u) for u in voltages)
    resistances = tuple(BALANCE_R_OHM + increment for increment in increments)
    fit = linear_regression(TEMPERATURES, resistances)
    return increments, resistances, fit.slope, fit.intercept


def main():
    increments, resistances, slope, intercept = fit_data()
    alpha = slope / intercept
    r_squared = correlation(TEMPERATURES, resistances) ** 2
    error = abs(alpha - ALPHA_REF) / ALPHA_REF * 100

    available_fonts = set(font_manager.get_font_names())
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC", "SimSun"):
        if name in available_fonts:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            point_label, line_label, extrap_label = "实验数据", "线性拟合", "外推至 0 °C"
            break
    else:
        point_label, line_label, extrap_label = "Measurements", "Linear fit", "Extrapolation to 0 °C"

    fig, ax = plt.subplots(figsize=(6.4, 3.05), layout="constrained")
    lo, hi = TEMPERATURES[0], TEMPERATURES[-1]
    ax.scatter(TEMPERATURES, resistances, s=31, color="white", edgecolor="#173955",
               linewidth=1.2, zorder=3, label=point_label)
    ax.plot([lo, hi], [slope * lo + intercept, slope * hi + intercept],
            lw=1.45, color="#375D79", label=line_label)
    ax.plot([0, lo], [intercept, slope * lo + intercept], linestyle="--",
            lw=1.45, color="#375D79", label=extrap_label)
    ax.set(xlabel=r"$t$ / °C", ylabel=r"$R_t$ / $\Omega$", xlim=(-2, 63), ylim=(51.6, 66.0))
    ax.set_xticks(range(0, 61, 10))
    ax.set_yticks(range(52, 67, 2))
    ax.grid(color="#DDE4EA", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.text(0.97, 0.09,
            rf"$R_t/\Omega = {slope:.5f}\,(t/\mathrm{{^\circ C}}) + {intercept:.3f}$"
            "\n" + rf"$R^2 = {r_squared:.5f}$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=10, linespacing=1.35)

    path = Path(__file__).resolve().parent / "figures" / "图4.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("Delta R (ohm):", " & ".join(f"{r:.2f}" for r in increments))
    print("R_t (ohm):", " & ".join(f"{r:.2f}" for r in resistances))
    print(f"slope={slope:.9g} ohm/degC, intercept={intercept:.9g} ohm, R^2={r_squared:.7f}")
    print(f"alpha={alpha:.9g} 1/K, relative error={error:.2f}%")


if __name__ == "__main__":
    main()
