"""用报告原始数据生成图5--图7；运行 python draw.py（依赖 numpy、matplotlib）。
输出位于本脚本同目录 figures/，同时提供 PNG 和矢量 PDF。
图5/6横轴为标准读数，纵轴为改装读数；图7使用原表头电流。
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "figures"
I_G = np.array([1.00, 2.00, 3.00, 4.00, 5.00])  # mA
I_B = np.array([0.95, 2.05, 3.00, 3.95, 5.00])  # mA
V_G = np.array([1.00, 2.00, 3.00, 4.00, 4.50])  # V
V_B = np.array([0.95, 1.95, 2.95, 4.00, 4.50])  # V
R_X = np.array([2692.0, 1236.0, 709.0, 463.0, 308.2,
                204.0, 133.0, 78.0, 34.0, 0.0])  # ohm
I_HEAD = np.array([0.10, 0.20, 0.30, 0.40, 0.50,
                   0.60, 0.70, 0.80, 0.90, 1.00])  # mA
I_FS = 1.00
R_MID = 308.2


def configure_style():
    """无中文字体时使用英文标签，避免缺字。"""
    available = {font.name for font in font_manager.fontManager.ttflist}
    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "SimSun"]
    font = next((name for name in candidates if name in available), None)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ([font] if font else []) + ["DejaVu Sans"],
        "font.size": 11, "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelsize": 12, "legend.fontsize": 10,
        "pdf.fonttype": 42, "savefig.dpi": 300,
    })
    return font is not None


def save(fig, number):
    for suffix in ("png", "pdf"):
        target = OUTPUT / f"图{number}.{suffix}"
        fig.savefig(target, bbox_inches="tight", facecolor="white")
        print(target)
    plt.close(fig)


def calibration_plot(standard, converted, symbol, unit, number, chinese):
    fig, ax = plt.subplots(figsize=(6.8, 3.7), layout="constrained")
    ideal = np.array([0.0, 5.0])
    ax.plot(ideal, ideal, "--", color="0.45", linewidth=1.25,
            label=("理想关系" if chinese else "Ideal") + rf"  $ {symbol}_G={symbol}_B $")
    ax.plot(standard, converted, "o-", color="#2166a5", linewidth=1.25,
            markersize=5, label="校准数据" if chinese else "Calibration data", zorder=3)
    ax.set(xlim=(0, 5.2), ylim=(0, 5.2), xticks=np.arange(6), yticks=np.arange(6))
    ax.set_xlabel(("标准读数 " if chinese else "Standard reading ") + rf"$ {symbol}_B $ / {unit}")
    ax.set_ylabel(("改装读数 " if chinese else "Converted reading ") + rf"$ {symbol}_G $ / {unit}")
    ax.grid(True, color="0.9", linewidth=0.7)
    ax.legend(loc="upper left", frameon=False)
    save(fig, number)


def ohmmeter_plot(chinese):
    fig, ax = plt.subplots(figsize=(6.8, 3.9), layout="constrained")
    resistance = np.linspace(0, 2800, 1000)
    current = I_FS * R_MID / (R_MID + resistance)
    ax.plot(resistance, current, color="#2166a5", linewidth=1.6,
            label=("中值电阻模型" if chinese else "Midscale model")
            + r"  $I=I_g R_{\mathrm{mid}}/(R_{\mathrm{mid}}+R_x)$")
    order = np.argsort(R_X)
    ax.scatter(R_X[order], I_HEAD[order], color="#c65b30", s=29,
               edgecolors="white", linewidths=0.5, zorder=4,
               label="实验数据" if chinese else "Measured data")
    ax.plot([0, R_MID, R_MID], [0.5, 0.5, 0], ":", color="0.45", linewidth=1)
    ax.annotate(("半偏点" if chinese else "Midscale") + "\n"
                + r"$(308.2\,\Omega,\ 0.50\,\mathrm{mA})$",
                xy=(R_MID, 0.5), xytext=(660, 0.64),
                arrowprops={"arrowstyle": "->", "color": "0.35"}, fontsize=10)
    ax.set(xlim=(0, 2800), ylim=(0, 1.05), xticks=np.arange(0, 2801, 400),
           yticks=np.arange(0, 1.01, 0.2))
    ax.set_xlabel(("被测电阻 " if chinese else "Resistance ") + r"$R_x$ / $\Omega$")
    ax.set_ylabel(("原表头电流 " if chinese else "Meter-head current ") + r"$I$ / mA")
    ax.grid(True, color="0.9", linewidth=0.7)
    ax.legend(loc="upper right", frameon=False)
    # 无穷大不是有限横坐标；开路时 I 趋于零，不另造测量点。
    save(fig, 7)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    chinese = configure_style()
    calibration_plot(I_B, I_G, "I", "mA", 5, chinese)
    calibration_plot(V_B, V_G, "V", "V", 6, chinese)
    ohmmeter_plot(chinese)
    print(f"Current: max error = {np.max(np.abs(I_G - I_B)):.2f} mA")
    print(f"Voltage: max error = {np.max(np.abs(V_G - V_B)):.2f} V")


if __name__ == "__main__":
    main()
