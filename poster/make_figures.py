"""
Figures for the BTP poster (42 x 21 in).

Usage:  python make_figures.py
Reads   ../report/data/metrics.csv                                   Nsight Compute, 2048x4096x2048, 4 kernels
        ../bottleneck_analysis/results/rtx4050/metrics_per_config.csv  Nsight Compute, 30 shapes (tiledMM, tiledTensorCoreMM)
        ../bottleneck_analysis/results/rtx4050/sweep_results.csv       timed sweep, 30 shapes (+ cuBLAS)
Writes  figures/*.svg
Note: the old tiled WMMA kernel row in metrics.csv is not used; tiledTensorCoreMM is the current kernel.
"""
import csv
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
BA = os.path.join(HERE, "..", "bottleneck_analysis", "results", "rtx4050")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ style
FONT = "Segoe UI" if any(f.name == "Segoe UI" for f in font_manager.fontManager.ttflist) else "Arial"
INK, INK2, GRID = "#1b1b1a", "#56554f", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
ORANGE_LT, ORANGE_DK = "#f6b796", "#b8461a"
plt.rcParams.update({
    "font.family": FONT, "font.size": 16, "axes.titlesize": 16, "axes.labelsize": 16,
    "xtick.labelsize": 14.5, "ytick.labelsize": 14.5, "legend.fontsize": 14.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "hatch.linewidth": 1.4,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.04, "svg.fonttype": "path",
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".svg"), transparent=True)
    plt.close(fig)


def fmt(v, _=None):
    return f"{v:g}"


# ------------------------------------------------------------------ data
FLOP = 2 * 2048 * 2048 * 4096
PEAK_FP32, PEAK_TC, PEAK_BW = 10906.0, 21811.0, 189.2   # GFLOP/s, GFLOP/s, GB/s (derived from the profiles)

base = {r["kernel"]: r for r in csv.DictReader(open(os.path.join(HERE, "..", "report", "data", "metrics.csv")))
        if r.get("kernel")}
mpc = list(csv.DictReader(open(os.path.join(BA, "metrics_per_config.csv"))))
new = next(r for r in mpc if r["kernel"] == "tensorCore" and (r["m"], r["n"], r["k"]) == ("2048", "2048", "4096"))

K = []   # name, engine, time_ms (Nsight Compute duration), dram bytes
for kern, name in (("naiveMatrixMulwoCoalc", "Naive\nuncoalesced"), ("naiveMatrixMulwCoalc", "Naive\ncoalesced"),
                   ("tiledMatrixMul", "tiledMM\n(shared mem.)"), ("tensorCoreMatrixMul", "WMMA\nTensor Core")):
    r = base[kern]
    K.append(dict(name=name, tc="Tensor" in r["engine"], t=float(r["time_ms"]),
                  dram=float(r["dram_rd"]) + float(r["dram_wr"])))
K.append(dict(name="tiledTensor-\nCoreMM", tc=True, t=float(new["duration_ms"]),
              dram=float(new["dram_bytes_rd"]) + float(new["dram_bytes_wr"])))
for k in K:
    k["gflops"] = FLOP / (k["t"] * 1e-3) / 1e9
    k["ai"] = FLOP / k["dram"]
    k["speedup"] = K[0]["t"] / k["t"]

# ------------------------------------------------- 1. kernel ladder throughput
fig, ax = plt.subplots(figsize=(5.4, 4.1))
y = list(range(len(K)))[::-1]
ax.barh(y, [k["gflops"] for k in K], height=0.62, color=[ORANGE if k["tc"] else BLUE for k in K])
for yy, k in zip(y, K):
    ax.text(k["gflops"] + 250, yy, f"{k['gflops']:,.0f}  ({k['speedup']:.0f}x)" if k["speedup"] >= 10
            else f"{k['gflops']:,.0f}  ({k['speedup']:.1f}x)", va="center", fontsize=14.5)
ax.set_yticks(y, [k["name"] for k in K], fontsize=13.5)
ax.set_xlim(0, 27500)
ax.set_ylim(-0.55, 5.3)
ax.grid(axis="y", visible=False)
ax.set_xlabel("GFLOP/s  (speed-up vs. naive)")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v else "0"))
ax.legend(handles=[Patch(color=BLUE, label="CUDA cores, FP32"), Patch(color=ORANGE, label="Tensor Cores, FP16")],
          loc="upper right", fontsize=13.5)
save(fig, "fig_throughput")

# ------------------------------------------------- 2. roofline
fig, ax = plt.subplots(figsize=(5.0, 4.1))
ridge_fp, ridge_tc = PEAK_FP32 / PEAK_BW, PEAK_TC / PEAK_BW
ax.plot([0.8, ridge_tc], [0.8 * PEAK_BW, PEAK_TC], color=INK2, lw=2)
ax.plot([ridge_fp, 4000], [PEAK_FP32] * 2, color=BLUE, lw=2.4, label="FP32 roof 10.9 TFLOP/s")
ax.plot([ridge_tc, 4000], [PEAK_TC] * 2, color=ORANGE, lw=2.4, label="Tensor Core roof 21.8")
pos = [(9.5, 150, "left", "Naive uncoal."), (9.5, 520, "left", "Naive coal."), (9.5, 1150, "left", "tiledMM"),
       (270, 4881, "right", "WMMA"), (1300, 2300, "center", "tiledTensor-\nCoreMM")]
for k, (lx, ly, ha, lab) in zip(K, pos):
    ax.scatter([k["ai"]], [k["gflops"]], s=110, color=ORANGE if k["tc"] else BLUE, edgecolor="white",
               linewidth=1.5, zorder=3)
    if lab.startswith("tiledTensor"):
        ax.annotate(lab, xy=(k["ai"], k["gflops"]), xytext=(lx, ly), fontsize=14, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=1.2, shrinkA=14, shrinkB=6))
    else:
        ax.text(lx, ly, lab, fontsize=14, ha=ha, va="center")
ax.text(1.0, 1100, "DRAM\n189 GB/s", fontsize=14, color=INK2, va="center")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.8, 4000)
ax.set_ylim(80, 300000)
ax.xaxis.set_major_formatter(FuncFormatter(fmt))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
ax.set_xlabel("Arithmetic intensity I (FLOP/byte)")
ax.set_ylabel("Performance P (GFLOP/s)")
ax.legend(loc="upper left", fontsize=13.5)
save(fig, "fig_roofline")

# ------------------------------------------------- 3. 30-shape speed-up, coloured by limiter
sw = list(csv.DictReader(open(os.path.join(BA, "sweep_results.csv"))))
cls = {r["config"]: r["bottleneck"] for r in mpc if r["kernel"] == "tensorCore"}
fig, ax = plt.subplots(figsize=(15.0, 3.55))
x = list(range(len(sw)))
labels, style = [], []


def kk(v):
    return f"{v // 1024}k" if v % 1024 == 0 and v >= 1024 else f"{v / 1024:.1f}k" if v >= 1024 else str(v)


for r in sw:
    m, n, k = int(r["m"]), int(r["n"]), int(r["k"])
    labels.append(f"{kk(m)}³" if r["group"] == "square" else f"{kk(m)}×{kk(n)}×{kk(k)}")
    c = cls[f"{r['group']} {m}x{n}x{k}"]
    style.append("few" if c.startswith("too few") else ("dram" if "DRAM" in c else "tc"))
sty = {"tc": dict(color=ORANGE, hatch=None, edgecolor=ORANGE),
       "few": dict(color=ORANGE_LT, hatch="//", edgecolor=ORANGE),
       "dram": dict(color=ORANGE_DK, hatch="..", edgecolor="#ffffff")}
sp = [float(r["speedup_tc_vs_tiledMM"]) for r in sw]
for xx, v, s in zip(x, sp, style):
    ax.bar(xx, v, width=0.72, linewidth=0.8, **sty[s])
    ax.text(xx, v + 0.35, f"{v:.0f}" if v >= 9.95 else f"{v:.1f}", ha="center", fontsize=12.5, color=INK)
cub = [float(r["speedup_cublas_tc_vs_fp32"]) for r in sw]
ax.scatter(x, cub, marker="D", s=46, color=INK, zorder=4)
groups = [("Square (M = N = K)", 0, 11), ("Rectangular", 12, 21), ("Llama-3-8B layers (tokens × N × K)", 22, 29)]
for name, a, b in groups:
    ax.text((a + b) / 2, 29.3, name, ha="center", fontsize=14.5, fontweight="bold", color=INK2)
    if a:
        ax.axvline(a - 0.5, color=INK2, lw=1, ls=":")
ax.set_xticks(x, labels, rotation=90, fontsize=13.5)
ax.set_xlim(-0.6, len(sw) - 0.4)
ax.set_ylim(0, 31)
ax.set_ylabel("Speed-up over tiledMM (x)")
ax.grid(axis="x", visible=False)
ax.legend(handles=[Patch(facecolor=ORANGE, edgecolor=ORANGE, label="tiledTensorCoreMM: Tensor-Core math bound"),
                   Patch(facecolor=ORANGE_DK, edgecolor="#ffffff", hatch="..", label="... and DRAM near its limit"),
                   Patch(facecolor=ORANGE_LT, edgecolor=ORANGE, hatch="//", label="too few blocks to fill 20 SMs"),
                   Line2D([], [], marker="D", ls="", color=INK, markersize=7,
                          label="cuBLAS: Tensor Cores vs. FP32 (hardware gain only)")],
          loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=4, fontsize=14, columnspacing=1.6,
          handletextpad=0.5)
save(fig, "fig_speedup30")


# ------------------------------------------------- numbers quoted on the poster
def geo(xs):
    return math.exp(sum(math.log(v) for v in xs) / len(xs))


big = [float(r["speedup_tc_vs_tiledMM"]) for r in sw if float(r["gflop"]) >= 10]
print("ladder:", [(k["name"].replace("\n", " "), round(k["t"], 3), round(k["gflops"]), round(k["speedup"], 1),
                   round(k["ai"])) for k in K])
print("tiledTC vs tiledMM at 2048x2048x4096 (ncu): %.1fx; vs WMMA %.1fx; %% TC peak %.0f" % (
    K[2]["t"] / K[4]["t"], K[3]["t"] / K[4]["t"], 100 * K[4]["gflops"] / PEAK_TC))
print("30-shape geomean %.2f (min %.2f max %.2f), >=10 GFLOP geomean %.2f (%d shapes)" % (
    geo(sp), min(sp), max(sp), geo(big), len(big)))
print("cuBLAS TC/FP32 geomean %.2f" % geo(cub), "| styles:", {s: style.count(s) for s in set(style)})
print("font:", FONT)
