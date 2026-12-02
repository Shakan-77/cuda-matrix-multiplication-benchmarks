"""
Extract key metrics from the Nsight Compute reports (*.ncu-rep) in the project
root and regenerate every figure used by the LaTeX report.

Usage (from the project root or anywhere):
    python report/scripts/build_figures.py [path\\to\\ncu.bat]

Outputs:
    report/data/metrics.csv   - one row per kernel, the numbers quoted in the report
    report/figures/*.pdf      - vector figures included by main.tex
"""
import csv
import io
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.dirname(HERE)
ROOT = os.path.dirname(REPORT)
FIG = os.path.join(REPORT, "figures")
DATA = os.path.join(REPORT, "data")
os.makedirs(FIG, exist_ok=True)
os.makedirs(DATA, exist_ok=True)

NCU = sys.argv[1] if len(sys.argv) > 1 else (
    r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.2.1\ncu.bat")

M, K, N = 2048, 4096, 2048
FLOP = 2.0 * M * N * K  # 34.36 GFLOP per GEMM
FP32_CORES = 2560        # 20 SMs x 128 FP32 lanes (AD107, RTX 4050 Laptop)

# (report file, short label, long label, engine, kernel-name prefix, instance index)
# The last entry is the optimised kernel, taken from the 30-shape sweep profile:
# its 13th tiledTensorCoreMatrixMul launch (index 12) is M=2048, N=2048, K=4096.
KERNELS = [
    ("profile_naiveMMwoCoalc", "Naive (uncoal.)", "Naive, uncoalesced", "CUDA core FP32", None, 0),
    ("profile_naiveMM", "Naive (coal.)", "Naive, coalesced", "CUDA core FP32", None, 0),
    ("profile_tiledMM", "Tiled SMEM", "Shared-memory tiled", "CUDA core FP32", None, 0),
    ("profile_tensorCoreMM", "WMMA", "WMMA Tensor Core", "Tensor Core FP16/FP32", None, 0),
    ("profile_tiledTensorCoreMM", "Tiled WMMA v1", "Tiled WMMA, first version", "Tensor Core FP16/FP32", None, 0),
    ("bottleneck_analysis/results/rtx4050/profile_sweep", "tiledTensorCoreMM", "tiledTensorCoreMM (optimised)",
     "Tensor Core FP16/FP32", "tiledTensorCoreMatrixMul", 12),
]

METRICS = {
    "time_ms": "gpu__time_duration.sum",
    "sm_clk_hz": "smsp__cycles_elapsed.avg.per_second",
    "dram_rd": "dram__bytes_read.sum",
    "dram_wr": "dram__bytes_write.sum",
    "sol_sm": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sol_mem": "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "sol_dram": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "l1_hit": "l1tex__t_sector_hit_rate.pct",
    "l2_hit": "lts__t_sector_hit_rate.pct",
    "occ_achieved": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "regs": "launch__registers_per_thread",
    "inst": "smsp__inst_executed.sum",
    "ipc": "sm__inst_executed.avg.per_cycle_active",
    "pipe_lsu": "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active",
    "pipe_fma": "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active",
    "pipe_tensor": "sm__pipe_tensor_op_hmma_cycles_active_v2.avg.pct_of_peak_sustained_active",
    "tensor_ops_pct": "sm__ops_path_tensor_src_fp16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed",
    "smem_conf_ld": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "warp_lat": "smsp__average_warp_latency_per_inst_issued.ratio",
}
UNIT_SCALE = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9,
              "ms": 1, "us": 1e-3, "ns": 1e-6, "s": 1e3,
              "hz": 1, "Khz": 1e3, "Mhz": 1e6, "Ghz": 1e9,
              "cycle/second": 1, "cycle/nsecond": 1e9, "cycle/usecond": 1e6}
STALLS = ["long_scoreboard", "lg_throttle", "mio_throttle", "barrier", "math_pipe_throttle"]


def num(s):
    s = s.replace(",", "").strip()
    return float(s) if s not in ("", "n/a") else 0.0


def load(report, kernel=None, index=0):
    path = os.path.join(ROOT, report + ".ncu-rep")
    out = subprocess.run([NCU, "--import", path, "--page", "raw", "--csv"],
                         capture_output=True, text=True, shell=False).stdout
    rows = list(csv.reader(io.StringIO(out.lstrip("\ufeff"))))
    head, units = rows[0], rows[1]
    data = [r for r in rows[2:] if len(r) == len(head)]
    if kernel:
        ki = head.index("Kernel Name")
        data = [r for r in data if r[ki].startswith(kernel)]
    vals = data[index]
    raw = {h: (u, v) for h, u, v in zip(head, units, vals)}
    d = {}
    for key, metric in METRICS.items():
        unit, v = raw.get(metric, ("", "0"))
        d[key] = num(v) * UNIT_SCALE.get(unit, 1)
    stalls = {}
    pre, suf = "smsp__average_warps_issue_stalled_", "_per_issue_active.ratio"
    for h, (u, v) in raw.items():
        if h.startswith(pre) and h.endswith(suf):
            stalls[h[len(pre):-len(suf)]] = num(v)
    d["stalls"] = stalls
    d["kernel"] = raw["Kernel Name"][1].split("(")[0]
    d["grid"] = raw["launch__grid_size"][1]
    d["block"] = raw["launch__block_size"][1]
    return d


rows = []
for rep, short, long_, eng, kern, idx in KERNELS:
    d = load(rep, kern, idx)
    d.update(report=rep, short=short, long=long_, engine=eng)
    d["gflops"] = FLOP / (d["time_ms"] * 1e-3) / 1e9
    d["dram_total"] = d["dram_rd"] + d["dram_wr"]
    d["ai"] = FLOP / d["dram_total"]
    d["dram_gbs"] = d["dram_total"] / (d["time_ms"] * 1e-3) / 1e9
    rows.append(d)

base = rows[0]["time_ms"]
for d in rows:
    d["speedup"] = base / d["time_ms"]

# Device ceilings derived from the reports themselves.
clk = max(d["sm_clk_hz"] for d in rows) or 2.13e9
PEAK_FP32 = FP32_CORES * 2 * clk / 1e9                    # GFLOP/s
tc = [d for d in rows if d["tensor_ops_pct"] > 0]
PEAK_TC = sum(d["gflops"] / (d["tensor_ops_pct"] / 100) for d in tc) / len(tc)
PEAK_BW = sum(d["dram_gbs"] / (d["sol_dram"] / 100) for d in rows) / len(rows)

with open(os.path.join(DATA, "metrics.csv"), "w", newline="") as f:
    cols = ["report", "kernel", "engine", "grid", "block", "time_ms", "gflops",
            "speedup", "dram_rd", "dram_wr", "ai", "dram_gbs", "sol_sm", "sol_mem",
            "sol_dram", "l1_hit", "l2_hit", "occ_achieved", "regs", "inst", "ipc",
            "pipe_lsu", "pipe_fma", "pipe_tensor", "tensor_ops_pct",
            "smem_conf_ld", "warp_lat"] + ["stall_" + s for s in STALLS]
    w = csv.writer(f)
    w.writerow(cols)
    for d in rows:
        w.writerow([d.get(c, d["stalls"].get(c[6:], 0) if c.startswith("stall_") else "")
                    for c in cols])
    w.writerow([])
    w.writerow(["peak_fp32_gflops", f"{PEAK_FP32:.0f}"])
    w.writerow(["peak_tc_fp16_fp32acc_gflops", f"{PEAK_TC:.0f}"])
    w.writerow(["peak_dram_gbs", f"{PEAK_BW:.1f}"])

for d in rows:
    print(f"{d['short']:16s} {d['time_ms']:8.2f} ms {d['gflops']:8.0f} GFLOP/s "
          f"x{d['speedup']:5.2f}  AI={d['ai']:7.1f}  DRAM={d['dram_gbs']:6.1f} GB/s")
print(f"Peaks: FP32 {PEAK_FP32:.0f} GFLOP/s, TC {PEAK_TC:.0f} GFLOP/s, DRAM {PEAK_BW:.1f} GB/s")

# ----------------------------------------------------------------- styling
SURFACE, INK, INK2, GRID = "#ffffff", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3, S4, S5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
ENGINE_COLOR = {"CUDA core FP32": S1, "Tensor Core FP16/FP32": S2}
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": SURFACE,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
labels = [d["short"] for d in rows]
TWO_LINE = {"Naive (uncoal.)": "Naive\n(uncoal.)", "Naive (coal.)": "Naive\n(coal.)", "Tiled SMEM": "Tiled\nSMEM",
            "Tiled WMMA v1": "Tiled\nWMMA v1", "tiledTensorCoreMM": "tiledTensor-\nCoreMM"}
labels2 = [TWO_LINE.get(s, s) for s in labels]
ypos = list(range(len(rows)))[::-1]


def engine_legend(ax, loc="lower right"):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=e) for e, c in ENGINE_COLOR.items()],
              loc=loc, fontsize=8)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=160)
    plt.close(fig)


# 1. Kernel time (log) --------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.6, 2.7))
ax.barh(ypos, [d["time_ms"] for d in rows], height=0.6,
        color=[ENGINE_COLOR[d["engine"]] for d in rows], edgecolor=SURFACE, linewidth=1)
ax.set_xscale("log")
ax.set_yticks(ypos, labels)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Kernel duration (ms, log scale)  -  lower is better")
for y, d in zip(ypos, rows):
    ax.text(d["time_ms"] * 1.08, y, f"{d['time_ms']:.2f} ms", va="center", fontsize=8, color=INK)
ax.set_xlim(1, 600)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
engine_legend(ax)
save(fig, "fig_time")

# 2. Throughput + speedup ----------------------------------------------------
fig, ax = plt.subplots(figsize=(5.6, 2.7))
ax.barh(ypos, [d["gflops"] for d in rows], height=0.6,
        color=[ENGINE_COLOR[d["engine"]] for d in rows], edgecolor=SURFACE, linewidth=1)
ax.set_yticks(ypos, labels)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Achieved throughput (GFLOP/s)  -  higher is better")
for y, d in zip(ypos, rows):
    ax.text(d["gflops"] + 60, y, f"{d['gflops']:,.0f}  ({d['speedup']:.1f}x)",
            va="center", fontsize=8, color=INK)
ax.set_xlim(0, 25500)
engine_legend(ax, loc="upper right")
save(fig, "fig_throughput")

# 3. Speed-of-light compute vs memory ---------------------------------------
fig, ax = plt.subplots(figsize=(5.6, 2.6))
x = range(len(rows))
w = 0.36
ax.bar([i - w / 2 - 0.01 for i in x], [d["sol_sm"] for d in rows], w, color=S1,
       label="Compute (SM) throughput")
ax.bar([i + w / 2 + 0.01 for i in x], [d["sol_mem"] for d in rows], w, color=S2,
       label="Memory throughput")
ax.set_xticks(list(x), labels2, fontsize=7.2)
ax.set_ylabel("% of peak (Speed of Light)")
ax.set_ylim(0, 115)
ax.grid(axis="x", visible=False)
for i, d in enumerate(rows):
    ax.text(i - w / 2, d["sol_sm"] + 2, f"{d['sol_sm']:.0f}", ha="center", fontsize=7, color=INK2)
    ax.text(i + w / 2, d["sol_mem"] + 2, f"{d['sol_mem']:.0f}", ha="center", fontsize=7, color=INK2)
ax.legend(loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.13))
save(fig, "fig_sol")

# 4. Pipe utilisation ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.6, 2.6))
w = 0.26
series = [("pipe_lsu", "LSU (load/store)", S1), ("pipe_fma", "FMA (FP32)", S2),
          ("pipe_tensor", "Tensor (HMMA)", S3)]
for j, (k, lab, c) in enumerate(series):
    off = (j - 1) * (w + 0.02)
    ax.bar([i + off for i in x], [d[k] for d in rows], w, color=c, label=lab)
    for i, d in enumerate(rows):
        if d[k] >= 0.5:
            ax.text(i + off, d[k] + 1.5, f"{d[k]:.0f}", ha="center", fontsize=6.5, color=INK2)
ax.set_xticks(list(x), labels2, fontsize=7.2)
ax.set_ylabel("Pipe utilisation (% of peak, active)")
ax.set_ylim(0, 112)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.13))
save(fig, "fig_pipes")

# 5. Warp-stall breakdown -----------------------------------------------------
fig, ax = plt.subplots(figsize=(5.6, 2.8))
cols = [S1, S2, S3, S4, S5, "#b9b8b2"]
names = ["Long scoreboard (global mem.)", "LG throttle", "MIO throttle", "Barrier",
         "Math-pipe throttle (unit busy)", "Other"]
left = [0.0] * len(rows)
for j, nm in enumerate(names):
    if j < len(STALLS):
        vals = [d["stalls"].get(STALLS[j], 0) for d in rows]
    else:
        vals = [max(d["warp_lat"] - sum(d["stalls"].get(s, 0) for s in STALLS), 0) for d in rows]
    ax.barh(ypos, vals, left=left, height=0.6, color=cols[j], edgecolor=SURFACE,
            linewidth=1, label=nm)
    left = [a + b for a, b in zip(left, vals)]
for y, d, tot in zip(ypos, rows, left):
    ax.text(tot + 2, y, f"{d['warp_lat']:.1f}", va="center", fontsize=8, color=INK)
ax.set_yticks(ypos, labels)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Warp cycles per issued instruction (by stall reason)")
ax.set_xlim(0, 185)
ax.legend(loc="lower right", fontsize=7.5)
save(fig, "fig_stalls")

# 6. Roofline -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.6, 3.4))
xs = [10 ** (i / 20) for i in range(-20, 81)]
ax.plot(xs, [min(PEAK_FP32, PEAK_BW * a) for a in xs], color=S1, lw=2,
        label=f"FP32 CUDA-core roof ({PEAK_FP32 / 1000:.1f} TFLOP/s)")
ax.plot(xs, [min(PEAK_TC, PEAK_BW * a) for a in xs], color=S2, lw=2, ls="--",
        label=f"FP16 Tensor-Core roof, FP32 acc. ({PEAK_TC / 1000:.1f} TFLOP/s)")
for d in rows:
    c = ENGINE_COLOR[d["engine"]]
    ax.scatter(d["ai"], d["gflops"], s=40, color=c, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    dy = {"Naive (coal.)": 0.72, "Tiled SMEM": 1.2, "Tiled WMMA v1": 0.72, "tiledTensorCoreMM": 1.35}.get(d["short"], 1.25)
    ax.annotate(d["short"], (d["ai"], d["gflops"]), xytext=(d["ai"] * 1.12, d["gflops"] * dy),
                fontsize=7.5, color=INK)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1, 1e4)
ax.set_ylim(50, 5e4)
ax.set_xlabel("Arithmetic intensity w.r.t. DRAM (FLOP/byte)")
ax.set_ylabel("Performance (GFLOP/s)")
ax.text(1.3, PEAK_BW * 1.3 * 1.5, f"DRAM {PEAK_BW:.0f} GB/s", rotation=0, fontsize=7.5, color=INK2)
ax.legend(loc="lower right", fontsize=7.5)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
save(fig, "fig_roofline")

# 7. DRAM traffic -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.6, 2.7))
ax.barh(ypos, [d["dram_total"] / 1e6 for d in rows], height=0.6,
        color=[ENGINE_COLOR[d["engine"]] for d in rows], edgecolor=SURFACE, linewidth=1)
ax.set_xscale("log")
ax.set_yticks(ypos, labels)
ax.grid(axis="y", visible=False)
ax.set_xlabel("DRAM traffic per GEMM (MB, read + write, log scale)")
for y, d in zip(ypos, rows):
    ax.text(d["dram_total"] / 1e6 * 1.1, y, f"{d['dram_total'] / 1e6:,.0f} MB", va="center",
            fontsize=8, color=INK)
ax.set_xlim(10, 3e4)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
engine_legend(ax)
save(fig, "fig_dram")
print("figures written to", FIG)
