"""Calculate and plot the Franck-Hertz report using explicit least squares.

Run: python draw.py
Update the calculation paragraphs in the report as well:
    python draw.py --update-report
The original measurement tables in the .tex file are the data source.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import fsum, isclose, sqrt
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "弗兰克赫兹实验报告.tex"
REFERENCE = 11.60
BLUE, ORANGE = "#4472C4", "#ED7D31"


@dataclass(frozen=True)
class Fit:
    count: int
    sx: float
    sxx: float
    sy: float
    sxy: float
    denominator: float
    slope: float
    intercept: float


def least_squares(x: list[float], y: list[float]) -> Fit:
    """Use the summation formula; no regression fitting API is used."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("A fit needs matching x/y lists with at least two points")
    count = len(x)
    sx, sy = fsum(x), fsum(y)
    sxx = fsum(t * t for t in x)
    sxy = fsum(t * u for t, u in zip(x, y))
    denominator = count * sxx - sx * sx
    if denominator <= 0:
        raise ValueError("The peak indices must not all be equal")
    slope = (count * sxy - sx * sy) / denominator
    intercept = (sy - slope * sx) / count
    # Independent normal-equation checks catch errors in the summation formula.
    residuals = [u - slope * t - intercept for t, u in zip(x, y)]
    assert isclose(fsum(residuals), 0.0, abs_tol=1e-9)
    assert isclose(fsum(t * r for t, r in zip(x, residuals)), 0.0, abs_tol=1e-9)
    return Fit(count, sx, sxx, sy, sxy, denominator, slope, intercept)


def row_values(section: str, prefix: str) -> list[float]:
    values = []
    for line in section.splitlines():
        if line.strip().startswith(prefix):
            cells = line.split("&")[1:]
            for cell in cells:
                cell = cell.split(r"\\", 1)[0].strip()
                if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", cell):
                    raise ValueError(f"Empty or invalid raw-data cell: {line}")
                values.append(float(cell))
    return values


def read_measurements(source: str):
    automatic = []
    for title in ("第一组自动测量数据", "第二组自动测量数据"):
        section = source.split(r"\caption{" + title + "}", 1)[1].split(r"\end{table}", 1)[0]
        peaks = row_values(section, r"$U_{")
        if len(peaks) != 7:
            raise ValueError(f"Expected seven automatic peaks: {title}")
        automatic.append(peaks)
    manual = source.split(r"\begin{longtable}", 1)[1].split(r"\end{longtable}", 1)[0]
    voltage, current = row_values(manual, r"$U_{"), row_values(manual, r"$I_{")
    if len(voltage) != len(current) or any(b <= a for a, b in zip(voltage, voltage[1:])):
        raise ValueError("Manual data must have paired values in ascending voltage order")
    return automatic, voltage, current


def read_peaks(voltage: list[float], current: list[float]):
    """Find interior maxima; use the voltage midpoint of an equal-height plateau.

    The endpoints cannot establish a complete peak. Plateau midpoints are
    inferred peak positions, not additional measured samples.
    """
    peaks = []
    left = 1
    while left < len(current) - 1:
        right = left
        while right + 1 < len(current) and current[right + 1] == current[left]:
            right += 1
        if right < len(current) - 1 and current[left] > current[left - 1] and current[right] > current[right + 1]:
            peaks.append(((voltage[left] + voltage[right]) / 2, current[left]))
        left = right + 1
    if len(peaks) != 7:
        raise ValueError(f"Expected seven complete manual peaks, found {len(peaks)}; inspect the data")
    return peaks


def relative_error(value: float) -> float:
    return abs(value - REFERENCE) / REFERENCE * 100


def configure_plots():
    """Use an Office-style XY chart: numeric x axis, markers and straight lines.

    This reproduces the chart style in Python; it does not use Excel. Trendline
    coefficients continue to come from the explicit least-squares formula.
    """
    installed = {font.name for font in font_manager.fontManager.ttflist}
    names = [name for name in ("Microsoft YaHei", "Calibri", "Arial", "SimHei", "SimSun") if name in installed]
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": names + ["DejaVu Sans"],
        "axes.unicode_minus": False, "font.size": 12, "axes.labelsize": 12,
        "axes.titlesize": 15, "axes.titleweight": "normal", "axes.titlepad": 16,
        "legend.fontsize": 11, "text.color": "#404040",
        "axes.labelcolor": "#595959", "axes.edgecolor": "#BFBFBF",
        "xtick.color": "#595959", "ytick.color": "#595959",
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 300, "figure.facecolor": "white", "axes.facecolor": "white",
        "lines.solid_capstyle": "round",
    })


def style_axis(ax):
    # Office charts use light horizontal major gridlines and grey axes.
    ax.grid(False)
    ax.yaxis.grid(True, color="#D9D9D9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", which="both", length=0, pad=8)
    for name in ("left", "bottom"):
        ax.spines[name].set_color("#BFBFBF")
        ax.spines[name].set_linewidth(0.8)


def finish_chart(fig, path):
    fig.patch.set_edgecolor("#D9D9D9")
    fig.patch.set_linewidth(1)
    fig.savefig(path, facecolor="white", edgecolor="#D9D9D9")
    plt.close(fig)


def plot_fits(automatic, fits, mean, uncertainty, voltage, current, peaks, manual_fit):
    configure_plots()
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    n = np.arange(1, 8)
    line_n = np.linspace(1, 7, 200)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))
    for j, (ax, y, fit, color) in enumerate(zip(axes, automatic, fits, (BLUE, ORANGE)), 1):
        ax.scatter(n, y, s=42, color=color, edgecolors=color, linewidths=0.5,
                   label="峰值电压", zorder=3)
        ax.plot(line_n, fit.slope * line_n + fit.intercept, color=color,
                linewidth=2, linestyle=(0, (1.5, 2)), label="线性（峰值电压）")
        ax.set(xlabel="峰值序号 n", ylabel="峰值电压 U / V", title=f"第{j}组自动测量",
               xticks=np.arange(0, 9), yticks=np.arange(0, 101, 20), xlim=(0, 8), ylim=(0, 100))
        ax.text(0.04, 0.94, f"U = ({fit.slope:.2f}n + {fit.intercept:.2f}) V",
                transform=ax.transAxes, va="top", fontsize=12)
        ax.legend(loc="lower right", frameon=False)
        style_axis(ax)
    fig.text(0.5, 0.035,
             f"平均斜率 = {mean:.2f} V    A类标准不确定度 = {uncertainty:.2f} V    相对误差 = {relative_error(mean):.2f}%",
             ha="center", fontsize=12)
    fig.tight_layout(rect=(0.01, 0.085, 0.99, 0.99))
    finish_chart(fig, out / "图7.png")

    # A true XY chart: nonuniform 0.5/1.0 V steps retain their numeric spacing.
    # Every original sample is plotted; adjacent samples are joined directly.
    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    ax.plot(voltage, current, "o-", color=BLUE, markerfacecolor=BLUE,
            markeredgecolor=BLUE, markersize=3.5, markeredgewidth=0.5,
            linewidth=1.7, label="手动测量数据")
    peak_u, peak_i = zip(*peaks)
    ax.scatter(peak_u, peak_i, marker="D", s=33, color=ORANGE,
               edgecolors=ORANGE, zorder=4, label="七个峰位（平顶取中点）")
    for j, (u, i) in enumerate(peaks, 1):
        ax.annotate(f"{j}: {u:.2f} V", xy=(u, i), xytext=(0, 16),
                    textcoords="offset points", ha="center", fontsize=10.5,
                    arrowprops={"arrowstyle": "-", "color": "#A6A6A6", "lw": 0.7})
    ax.set(xlabel=r"加速电压 $U_{\mathrm{G2K}}$ / V",
           ylabel=r"阳极电流 $I_{\mathrm{A}}$ / nA", title="手动测量伏安特性曲线",
           xticks=np.arange(0, 101, 10), yticks=np.arange(0, 2001, 200),
           xlim=(0, 102), ylim=(0, 2000))
    ax.legend(loc="upper left", frameon=False)
    style_axis(ax)
    fig.tight_layout(pad=1.5)
    finish_chart(fig, out / "图8.png")

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.scatter(n, peak_u, s=42, color=BLUE, edgecolors=BLUE,
               linewidths=0.5, label="手动峰值电压", zorder=3)
    ax.plot(line_n, manual_fit.slope * line_n + manual_fit.intercept,
            color=BLUE, linewidth=2, linestyle=(0, (1.5, 2)), label="线性（手动峰值电压）")
    ax.text(0.04, 0.94,
            f"U = ({manual_fit.slope:.2f}n + {manual_fit.intercept:.2f}) V\n"
            f"斜率 = {manual_fit.slope:.2f} V\n相对误差 = {relative_error(manual_fit.slope):.2f}%",
            transform=ax.transAxes, va="top", linespacing=1.6)
    ax.set(xlabel="峰值序号 n", ylabel="峰值电压 U / V", title="手动测量峰位线性拟合",
           xticks=np.arange(0, 9), yticks=np.arange(0, 101, 20), xlim=(0, 8), ylim=(0, 100))
    ax.legend(loc="lower right", frameon=False)
    style_axis(ax)
    fig.tight_layout(pad=1.5)
    finish_chart(fig, out / "图9.png")


def substitute(template: str, values: dict) -> str:
    for key, value in values.items():
        template = template.replace("@@" + key + "@@", str(value))
    if "@@" in template:
        raise ValueError("Unresolved report template value")
    return template.strip() + "\n"


def report_blocks(fits, mean, uncertainty, peaks, manual_fit):
    f1, f2 = fits
    values = {
        "S1": f"{f1.sy:.2f}", "S2": f"{f2.sy:.2f}",
        "T1": f"{f1.sxy:.2f}", "T2": f"{f2.sxy:.2f}",
        "K1": f"{f1.slope:.2f}", "K2": f"{f2.slope:.2f}",
        "B1": f"{f1.intercept:.2f}", "B2": f"{f2.intercept:.2f}",
        "MEAN": f"{mean:.2f}", "UA": f"{uncertainty:.2f}",
        "EA": f"{relative_error(mean):.2f}",
        "SM": f"{manual_fit.sy:.2f}", "TM": f"{manual_fit.sxy:.2f}",
        "KM": f"{manual_fit.slope:.2f}", "BM": f"{manual_fit.intercept:.2f}",
        "EM": f"{relative_error(manual_fit.slope):.2f}",
        "PEAKU": " & ".join(f"{u:.2f}" for u, _ in peaks),
        "PEAKI": " & ".join(f"{i:.2f}" for _, i in peaks),
    }
    automatic = r"""
% BEGIN DRAW AUTO
    本实验采用电子碰撞激发，按实验要求，将两个亚稳态对应激发电位的平均值近似取为
    $U_0=11.60\,\mathrm{V}$，作为相对误差计算的理论参考值。
    以峰值序号$n$为自变量、峰值电压$U_n$为因变量，设
    $U_n=kn+b$，其中斜率$k$即由相邻峰的平均间隔确定的激发电位。
    对每组$N=7$个峰，按最小二乘法的求和公式计算：
    \begin{equation}
      k=\frac{N\sum nU_n-(\sum n)(\sum U_n)}
      {N\sum n^2-(\sum n)^2},\qquad
      b=\frac{\sum U_n-k\sum n}{N}.
      \label{eq:peak-fit}
    \end{equation}
    两组均有$\sum n=28$、$\sum n^2=140$，故分母为
    $7\times140-28^2=196$。各组电压的求和结果为：
    \begin{equation*}
      \begin{array}{c|c@{\qquad}c}
        & \sum U_n/\mathrm{V} & \sum nU_n/\mathrm{V} \\
        \text{第一组} & @@S1@@ & @@T1@@ \\
        \text{第二组} & @@S2@@ & @@T2@@
      \end{array}
    \end{equation*}
    将求和结果代入式\eqref{eq:peak-fit}，得到
    \begin{align*}
      k_1&=\frac{7\times@@T1@@-28\times@@S1@@}{196}
          =@@K1@@\,\mathrm{V}, &
      b_1&=\frac{@@S1@@-28k_1}{7}=@@B1@@\,\mathrm{V},\\
      k_2&=\frac{7\times@@T2@@-28\times@@S2@@}{196}
          =@@K2@@\,\mathrm{V}, &
      b_2&=\frac{@@S2@@-28k_2}{7}=@@B2@@\,\mathrm{V}.
    \end{align*}
    因而两组拟合直线分别为
    \begin{equation*}
      U_n^{(1)}=(@@K1@@n+@@B1@@)\,\mathrm{V},\qquad
      U_n^{(2)}=(@@K2@@n+@@B2@@)\,\mathrm{V}.
    \end{equation*}
    将两组斜率$k_1,k_2$作为两次激发电位的测量值，取平均得
    \begin{equation*}
      \overline{U}_{\mathrm{auto}}=\bar{k}
      =\frac{k_1+k_2}{2}=@@MEAN@@\,\mathrm{V}.
    \end{equation*}
    由两次测量值计算均值的A类标准不确定度（$m=2$）：
    \begin{equation*}
      u_A(\bar{k})=\sqrt{\frac{\sum_{j=1}^{m}(k_j-\bar{k})^2}{m(m-1)}}
      =\sqrt{\frac{(k_1-\bar{k})^2+(k_2-\bar{k})^2}{2(2-1)}}
      =@@UA@@\,\mathrm{V}.
    \end{equation*}
    自动测量结果（不确定度仅计A类，覆盖因子为1）及其相对误差为
    \begin{equation*}
      \boxed{\overline{U}_{\mathrm{auto}}=(@@MEAN@@\pm@@UA@@)\,\mathrm{V}},\qquad
      \delta_{\mathrm{auto}}
      =\frac{|\bar{k}-U_0|}{U_0}\times100\%=\boxed{@@EA@@\%}.
    \end{equation*}
    以上计算使用未舍入的斜率，最终结果保留两位小数。两组数据及公式拟合结果见图\ref{fig:auto-fit}。
    \begin{figure}[H]
      \centering
      \includegraphics[width=\textwidth]{figures/图7.png}
      \caption{两组自动测量的峰位拟合及激发电位计算结果}
      \label{fig:auto-fit}
    \end{figure}
% END DRAW AUTO
"""
    manual = r"""
% BEGIN DRAW MANUAL
    将表中的全部手动测量点按电压顺序描点并用直线连接，得到图\ref{fig:manual-curve}。
    在各个完整峰附近读取最大电流对应的电压；若相邻测量点电流相同、形成平顶，
    则以平顶两端电压的中点作为峰位估计值。
    第1、3、4个峰的平顶范围依次为$16.50\text{--}17.00\,\mathrm{V}$、
    $38.00\text{--}38.50\,\mathrm{V}$、$50.00\text{--}50.50\,\mathrm{V}$。
    这些中点是从曲线估计的峰位，并非新增的测量点。
    $100.00\,\mathrm{V}$处电流仍在上升，未形成完整的第8个峰，故共读取7个峰。
    \begin{figure}[H]
      \centering
      \includegraphics[width=\textwidth]{figures/图8.png}
      \caption{手动测量电流与电压的描点连线及七个峰位}
      \label{fig:manual-curve}
    \end{figure}
    \begin{table}[H]
      \centering
      \caption{从手动测量曲线读取的七个峰值}
      \begingroup
      \small
      \setlength{\tabcolsep}{5pt}
      \begin{tabular}{cccccccc}
        \toprule
        峰值序号$n$ & 1 & 2 & 3 & 4 & 5 & 6 & 7 \\
        \midrule
        峰位$U_n/\mathrm{V}$ & @@PEAKU@@ \\
        峰值电流$/\mathrm{nA}$ & @@PEAKI@@ \\
        \bottomrule
      \end{tabular}
      \endgroup
    \end{table}
    对这7个峰位同样采用式\eqref{eq:peak-fit}计算，求和得到
    \begin{equation*}
      \sum n=28,\quad \sum n^2=140,\quad
      \sum U_n=@@SM@@\,\mathrm{V},\quad
      \sum nU_n=@@TM@@\,\mathrm{V}.
    \end{equation*}
    代入斜率和截距公式得
    \begin{align*}
      k_{\mathrm{manual}}
        &=\frac{7\times@@TM@@-28\times@@SM@@}{7\times140-28^2}
        =@@KM@@\,\mathrm{V},\\
      b_{\mathrm{manual}}
        &=\frac{@@SM@@-28k_{\mathrm{manual}}}{7}
        =@@BM@@\,\mathrm{V}.
    \end{align*}
    因而拟合直线为$U_n=(@@KM@@n+@@BM@@)\,\mathrm{V}$，
    手动测量得到的激发电位为
    \begin{equation*}
      \boxed{U_{\mathrm{manual}}=k_{\mathrm{manual}}=@@KM@@\,\mathrm{V}}.
    \end{equation*}
    仍以$U_0=11.60\,\mathrm{V}$为理论参考值，使用未舍入的斜率计算相对误差：
    \begin{equation*}
      \delta_{\mathrm{manual}}
      =\frac{|k_{\mathrm{manual}}-U_0|}{U_0}\times100\%
      =\boxed{@@EM@@\%}.
    \end{equation*}
    手动测量的峰位与拟合直线见图\ref{fig:manual-fit}。
    \begin{figure}[H]
      \centering
      \includegraphics[width=0.90\textwidth]{figures/图9.png}
      \caption{手动测量七个峰位的线性拟合及相对误差}
      \label{fig:manual-fit}
    \end{figure}
% END DRAW MANUAL
"""
    return substitute(automatic, values), substitute(manual, values)


def update_report(source: str, blocks):
    auto, manual = blocks
    for tag, block, anchor in (
        ("AUTO", auto, r"    \subsubsection{手动测量}"),
        ("MANUAL", manual, r"  \subsection{误差分析（10分）}"),
    ):
        pattern = rf"% BEGIN DRAW {tag}\n.*?% END DRAW {tag}\n"
        if re.search(pattern, source, flags=re.S):
            source = re.sub(pattern, lambda _: block, source, flags=re.S)
        else:
            if source.count(anchor) != 1:
                raise ValueError(f"Report insertion anchor not unique: {anchor}")
            source = source.replace(anchor, block + "\n" + anchor, 1)
    with REPORT.open("w", encoding="utf-8", newline="") as stream:
        stream.write(source.replace("\n", "\r\n"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-report", action="store_true", help="Refresh generated calculation paragraphs in the .tex report")
    args = parser.parse_args()
    source = REPORT.read_text(encoding="utf-8")
    automatic, voltage, current = read_measurements(source)
    n = list(range(1, 8))
    fits = [least_squares(n, y) for y in automatic]
    mean = fsum(f.slope for f in fits) / len(fits)
    m = len(fits)
    uncertainty = sqrt(fsum((f.slope - mean) ** 2 for f in fits) / (m * (m - 1)))
    peaks = read_peaks(voltage, current)
    manual_fit = least_squares(n, [u for u, _ in peaks])
    plot_fits(automatic, fits, mean, uncertainty, voltage, current, peaks, manual_fit)
    if args.update_report:
        update_report(source, report_blocks(fits, mean, uncertainty, peaks, manual_fit))
    for j, fit in enumerate(fits, 1):
        print(f"Auto {j}: sum(U)={fit.sy:.2f}, sum(nU)={fit.sxy:.2f}, D={fit.denominator:.2f}, k={fit.slope:.2f} V, b={fit.intercept:.2f} V")
    print(f"Auto mean={mean:.2f} V, u_A(mean)={uncertainty:.2f} V, relative error={relative_error(mean):.2f}%")
    print(f"Manual samples: {len(voltage)}")
    print("Manual peaks (V): " + ", ".join(f"{u:.2f}" for u, _ in peaks))
    print(f"Manual: sum(U)={manual_fit.sy:.2f}, sum(nU)={manual_fit.sxy:.2f}, k={manual_fit.slope:.2f} V, b={manual_fit.intercept:.2f} V, relative error={relative_error(manual_fit.slope):.2f}%")
    print("Saved figures 7, 8, 9" + (" and updated report calculations." if args.update_report else "."))


if __name__ == "__main__":
    main()
