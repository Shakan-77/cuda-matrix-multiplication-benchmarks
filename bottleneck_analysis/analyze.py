"""
Analyse a bottleneck sweep: tiledMM (FP32 CUDA cores) vs tiledTensorCoreMM (Tensor Cores).

Usage:
    python analyze.py results/<gpu_tag> [path/to/ncu]

Inputs (inside the results folder):
    sweep_results.csv        written by bottleneck_sweep.exe            (required)
    profile_sweep.ncu-rep    written by ncu ... bottleneck_sweep --profile (optional)

Outputs (same folder):
    metrics_per_config.csv   timing + profiler metrics, one row per config and kernel
    summary.txt              key numbers (geomean speed-ups, bottleneck counts, ...)
    fig_*.png / fig_*.pdf    figures
"""
import csv
import io
import math
import os
import shutil
import subprocess
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

if len(sys.argv) < 2:
    sys.exit(__doc__)
RES = sys.argv[1]
NCU = sys.argv[2] if len(sys.argv) > 2 else None
if NCU is None:
    for cand in (shutil.which("ncu"), shutil.which("ncu.bat"),
                 r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.2.1\ncu.bat"):
        if cand and os.path.exists(cand):
            NCU = cand
            break

# ------------------------------------------------------------------ timing data
sweep = []
with open(os.path.join(RES, "sweep_results.csv"), newline="") as f:
    for r in csv.DictReader(f):
        for key in list(r):
            if key not in ("gpu", "group"):
                r[key] = float(r[key])
        sweep.append(r)
GPU = sweep[0]["gpu"]
labels = [f"{r['group']} {int(r['m'])}x{int(r['n'])}x{int(r['k'])}" for r in sweep]


def geomean(xs):
    xs = [x for x in xs if x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


# ------------------------------------------------------------- profiler data
METRICS = {
    "duration_ms": "gpu__time_duration.sum",
    "sm_clock_hz": "gpc__cycles_elapsed.avg.per_second",
    "num_sms": "device__attribute_multiprocessor_count",
    "cc_major": "device__attribute_compute_capability_major",
    "cc_minor": "device__attribute_compute_capability_minor",
    "sol_sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sol_mem_pct": "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "l1_pct": "l1tex__throughput.avg.pct_of_peak_sustained_active",
    "l2_pct": "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_pct": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_bytes_rd": "dram__bytes_read.sum",
    "dram_bytes_wr": "dram__bytes_write.sum",
    "l2_bytes": "lts__t_bytes.sum",
    "l1_hit_pct": "l1tex__t_sector_hit_rate.pct",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "ipc": "sm__inst_executed.avg.per_cycle_active",
    "issue_active_pct": "sm__inst_issued.avg.pct_of_peak_sustained_active",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "theor_occupancy_pct": "sm__maximum_warps_per_active_cycle_pct",
    "regs_per_thread": "launch__registers_per_thread",
    "waves_per_sm": "launch__waves_per_multiprocessor",
    "warp_inst": "smsp__inst_executed.sum",
    "warp_latency": "smsp__average_warp_latency_per_inst_issued.ratio",
    "pipe_fma_pct": "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active",
    "pipe_lsu_pct": "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active",
    "pipe_alu_pct": "sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active",
    "pipe_tensor_pct": "sm__pipe_tensor_op_hmma_cycles_active_v2.avg.pct_of_peak_sustained_active",
    "tensor_fp16_fp32_pct": "sm__ops_path_tensor_src_fp16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed",
    "ffma_thread_inst": "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "shared_ld_inst": "smsp__inst_executed_op_shared_ld.sum",
    "global_ld_inst": "smsp__inst_executed_op_global_ld.sum",
    "ldgsts_inst": "smsp__inst_executed_op_ldgsts.sum",
    "ldsm_inst": "smsp__inst_executed_op_ldsm.sum",
    "smem_bank_conflicts": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "smem_wavefronts": "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum",
}
SCALE = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12,
         "ms": 1, "us": 1e-3, "usecond": 1e-3, "ns": 1e-6, "nsecond": 1e-6, "s": 1e3, "second": 1e3,
         "hz": 1, "Khz": 1e3, "Mhz": 1e6, "Ghz": 1e9}
STALL_PRE, STALL_SUF = "smsp__average_warps_issue_stalled_", "_per_issue_active.ratio"
KERNELS = {"tiledMM": "tiledMatrixMul", "tensorCore": "tiledTensorCoreMatrixMul"}
# Metric names change between GPU generations (e.g. Blackwell sm_100). If the preferred metric
# is missing, use the first of these columns that the report does contain.
FALLBACKS = {
    "pipe_tensor_pct": ("sm__pipe_tensor_op_hmma_cycles_active_v2.avg.pct_of_peak_sustained_active",
                        "sm__pipe_tensor_cycles_active_v2.avg.pct_of_peak_sustained_active",
                        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
                        "sm__inst_executed_pipe_tensor_op_hmma_v2.avg.pct_of_peak_sustained_active",
                        "sm__pipe_tensor_cycles_active_v2.avg.pct_of_peak_sustained_elapsed",
                        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"),
}
# Dense FP16-input / FP32-accumulate Tensor-Core FLOP per clock per SM, used only when the
# report has no sm__ops_path_tensor_src_fp16_dst_fp32 metric to measure the peak from.
TC_FLOP_PER_CLK_SM = [  # (compute capability, substring of GPU name or "", value)
    ((10, 0), "", 8192),     # B200 / GB200: full rate needs tcgen05.mma (mma.sync cannot reach it)
    ((10, 3), "", 8192),     # B300 / GB300
    ((9, 0), "", 4096),      # H100 / H200 (wgmma)
    ((8, 0), "", 2048),      # A100
    ((8, 9), "GeForce", 512),  # GeForce Ada: FP32 accumulate runs at half the FP16 rate
    ((12, 0), "GeForce", 512), # GeForce Blackwell
]


def num(s):
    s = (s or "").replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return float("nan")


prof = {}   # (config index, kernel key) -> dict
rep = os.path.join(RES, "profile_sweep.ncu-rep")
if os.path.exists(rep) and NCU:
    out = subprocess.run([NCU, "--import", rep, "--page", "raw", "--csv"],
                         capture_output=True, text=True).stdout
    rows = list(csv.reader(io.StringIO(out.lstrip("\ufeff"))))
    head, units = rows[0], rows[1]
    col = {h: i for i, h in enumerate(head)}
    count = defaultdict(int)
    for row in rows[2:]:
        if len(row) < len(head):
            continue
        name = row[col["Kernel Name"]]
        key = "tensorCore" if name.startswith(KERNELS["tensorCore"]) else (
            "tiledMM" if name.startswith(KERNELS["tiledMM"]) else None)
        if key is None:
            continue
        ci = count[key]
        count[key] += 1
        d = {}
        for k, metric in METRICS.items():
            if metric in col:
                i = col[metric]
                d[k] = num(row[i]) * SCALE.get(units[i], 1)
            else:
                d[k] = float("nan")
                for alt in FALLBACKS.get(k, ()):
                    if alt in col:
                        i = col[alt]
                        d[k] = num(row[i]) * SCALE.get(units[i], 1)
                        break
        d["stalls"] = {h[len(STALL_PRE):-len(STALL_SUF)]: num(row[i])
                       for h, i in col.items() if h.startswith(STALL_PRE) and h.endswith(STALL_SUF)}
        d["grid"] = row[col["launch__grid_size"]] if "launch__grid_size" in col else ""
        prof[(ci, key)] = d
    print(f"profiler rows: tiledMM={count['tiledMM']}, tensorCore={count['tensorCore']}")
else:
    print("no profile_sweep.ncu-rep (or ncu not found) - timing analysis only")

HAVE_PROF = len(prof) >= 2 * len(sweep)


def bottleneck(d):
    """Classify the limiter of one kernel launch from its profiler metrics."""
    st = d["stalls"]
    top = max(st, key=st.get) if st else "?"
    if d["waves_per_sm"] < 1:
        kind = "too few blocks to fill the GPU"
    elif d["pipe_tensor_pct"] > 0 and (d["tensor_fp16_fp32_pct"] > 70 or top == "math_pipe_throttle"):
        kind = "Tensor-Core math" + (" (DRAM near limit)" if d["dram_pct"] > 80 else "")
    elif d["sol_sm_pct"] < 60 and d["sol_mem_pct"] < 60:
        kind = "latency / occupancy"
    elif d["pipe_lsu_pct"] > 80:
        kind = "LSU / shared-memory instruction issue"
    elif d["dram_pct"] > 70:
        kind = "DRAM bandwidth"
    elif d["sol_mem_pct"] >= d["sol_sm_pct"]:
        kind = "memory pipeline (L1/L2)"
    else:
        kind = "compute pipeline"
    return kind, top


# --------------------------------------------------------- per-config table
out_rows = []
for ci, r in enumerate(sweep):
    for key, tcol in (("tiledMM", "t_tiledMM_ms"), ("tensorCore", "t_tensorCore_ms")):
        row = {"config": labels[ci], "group": r["group"], "m": int(r["m"]), "n": int(r["n"]),
               "k": int(r["k"]), "gflop": r["gflop"], "kernel": key, "time_ms": r[tcol],
               "tflops": r["gflop"] / r[tcol]}
        if HAVE_PROF:
            d = prof[(ci, key)]
            kind, top = bottleneck(d)
            row.update({k: d[k] for k in METRICS})
            row["flop_per_warp_inst"] = r["gflop"] * 1e9 / d["warp_inst"] if d["warp_inst"] else float("nan")
            row["top_stall"] = top
            row["top_stall_cycles"] = d["stalls"].get(top, float("nan"))
            row["bottleneck"] = kind
            for s in ("long_scoreboard", "short_scoreboard", "mio_throttle", "lg_throttle",
                      "barrier", "math_pipe_throttle", "wait", "not_selected", "dispatch_stall"):
                row["stall_" + s] = d["stalls"].get(s, 0.0)
        out_rows.append(row)

fields = list(out_rows[0].keys())
for r in out_rows:
    for k in r:
        if k not in fields:
            fields.append(k)
with open(os.path.join(RES, "metrics_per_config.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(out_rows)

# ---------------------------------------------------------------- summary
lines = [f"GPU: {GPU}", f"Configurations: {len(sweep)}", ""]
sp = [r["speedup_tc_vs_tiledMM"] for r in sweep]
spc = [r["speedup_cublas_tc_vs_fp32"] for r in sweep]
lines.append(f"Speed-up tiledTensorCoreMM vs tiledMM : geomean {geomean(sp):.2f}x, "
             f"min {min(sp):.2f}x, max {max(sp):.2f}x")
lines.append(f"Speed-up cuBLAS FP16-TC vs cuBLAS FP32 : geomean {geomean(spc):.2f}x, "
             f"min {min(spc):.2f}x, max {max(spc):.2f}x")
for g in ("square", "rect", "llm"):
    sel = [r for r in sweep if r["group"] == g]
    lines.append(f"  {g:7s}: TC kernel / tiledMM {geomean([r['speedup_tc_vs_tiledMM'] for r in sel]):6.2f}x"
                 f"   cuBLAS TC / FP32 {geomean([r['speedup_cublas_tc_vs_fp32'] for r in sel]):5.2f}x")
big = [r for r in sweep if r["gflop"] >= 10]
spx = [r["t_cublasSgemm_ms"] / r["t_tensorCore_ms"] for r in sweep]
lines.append(f"Speed-up tiledTensorCoreMM vs cuBLAS FP32 (best CUDA-core code): geomean {geomean(spx):.2f}x, "
             f"min {min(spx):.2f}x, max {max(spx):.2f}x")
lines.append(f"Configs >= 10 GFLOP ({len(big)}): TC kernel / tiledMM geomean "
             f"{geomean([r['speedup_tc_vs_tiledMM'] for r in big]):.2f}x")
lines.append(f"Best TFLOPS  tiledMM {max(r['tflops_tiledMM'] for r in sweep):.2f}, "
             f"TC kernel {max(r['tflops_tensorCore'] for r in sweep):.2f}, "
             f"cuBLAS FP32 {max(r['tflops_cublasSgemm'] for r in sweep):.2f}, "
             f"cuBLAS FP16-TC {max(r['tflops_cublasHgemm'] for r in sweep):.2f}")
lines.append(f"TC kernel as % of cuBLAS FP16-TC (geomean over configs >= 10 GFLOP): "
             f"{100 * geomean([r['t_cublasHgemm_ms'] / r['t_tensorCore_ms'] for r in big]):.1f}%")
lines.append(f"tiledMM as % of cuBLAS FP32 (geomean over configs >= 10 GFLOP): "
             f"{100 * geomean([r['t_cublasSgemm_ms'] / r['t_tiledMM_ms'] for r in big]):.1f}%")
lines.append(f"Max relative error of TC kernel vs FP32 tiledMM: {max(r['relerr_tensorCore'] for r in sweep):.1e}")

PEAK_FP32 = PEAK_TC = float("nan")
if HAVE_PROF:
    lines.append("")
    tc = [prof[(i, "tensorCore")] for i in range(len(sweep))]
    fp = [prof[(i, "tiledMM")] for i in range(len(sweep))]
    clk = max(d["sm_clock_hz"] for d in fp + tc)
    sms = tc[0]["num_sms"]
    PEAK_FP32 = sms * 128 * 2 * clk / 1e12
    est = [sweep[i]["gflop"] / tc[i]["duration_ms"] / (tc[i]["tensor_fp16_fp32_pct"] / 100)
           for i in range(len(sweep)) if tc[i]["tensor_fp16_fp32_pct"] > 1]
    PEAK_TC = sorted(est)[len(est) // 2] if est else float("nan")
    peak_src = "measured from the Tensor-Core ops counter"
    cc = (int(tc[0]["cc_major"]), int(tc[0]["cc_minor"])) if not math.isnan(tc[0]["cc_major"]) else None
    if math.isnan(PEAK_TC):
        for cc_, name_part, flop in TC_FLOP_PER_CLK_SM:
            if cc == cc_ and name_part in GPU:
                PEAK_TC = sms * flop * clk / 1e12
                peak_src = f"from the datasheet rate of {flop} FLOP/clock/SM"
                break
    lines.append(f"Compute capability {cc[0]}.{cc[1]}" if cc else "Compute capability unknown")
    lines.append(f"Profiler clock {clk / 1e9:.2f} GHz, {int(sms)} SMs -> FP32 peak {PEAK_FP32:.1f} TFLOPS, "
                 f"FP16->FP32 Tensor-Core peak ~{PEAK_TC:.1f} TFLOPS ({peak_src})")
    if cc and cc[0] == 10:
        lines.append("  Datacenter Blackwell: this peak is the tcgen05.mma rate. tiledTensorCoreMM uses WMMA "
                     "(mma.sync), so it cannot reach it; cuBLAS can.")
    # Use the profiled durations so throughput and peak are at the same (profiler) clock.
    best_fp = max(sweep[i]["gflop"] / fp[i]["duration_ms"] for i in range(len(sweep)))
    best_tc = max(sweep[i]["gflop"] / tc[i]["duration_ms"] for i in range(len(sweep)))
    lines.append(f"Best profiled throughput: tiledMM {best_fp:.1f} TFLOPS = {100 * best_fp / PEAK_FP32:.0f}% "
                 f"of FP32 peak, tiledTensorCoreMM {best_tc:.1f} TFLOPS = {100 * best_tc / PEAK_TC:.0f}% "
                 f"of Tensor-Core peak")
    for key, ds in (("tiledMM", fp), ("tensorCore", tc)):
        kinds = defaultdict(int)
        stalls = defaultdict(int)
        for i, d in enumerate(ds):
            k_, t_ = bottleneck(d)
            kinds[k_] += 1
            stalls[t_] += 1
        lines.append(f"{key:10s} bottleneck classes: " + ", ".join(f"{k}: {v}" for k, v in
                                                                 sorted(kinds.items(), key=lambda x: -x[1])))
        lines.append(f"{key:10s} top stall reasons : " + ", ".join(f"{k}: {v}" for k, v in
                                                                 sorted(stalls.items(), key=lambda x: -x[1])))
    sel = [i for i in range(len(sweep)) if sweep[i]["gflop"] >= 10]

    def avg(ds, k):
        return sum(ds[i][k] for i in sel) / len(sel)
    lines.append("")
    lines.append("Averages over configs >= 10 GFLOP:          tiledMM   tensorCore")
    for k in ("sol_sm_pct", "sol_mem_pct", "l1_pct", "l2_pct", "dram_pct", "pipe_lsu_pct",
              "pipe_fma_pct", "pipe_tensor_pct", "tensor_fp16_fp32_pct", "ipc", "occupancy_pct",
              "warp_latency", "l1_hit_pct", "l2_hit_pct", "regs_per_thread"):
        lines.append(f"  {k:28s} {avg(fp, k):12.2f} {avg(tc, k):12.2f}")
    r_inst = geomean([fp[i]["warp_inst"] / tc[i]["warp_inst"] for i in sel])
    r_l2 = geomean([fp[i]["l2_bytes"] / tc[i]["l2_bytes"] for i in sel])
    r_dram = geomean([(fp[i]["dram_bytes_rd"] + fp[i]["dram_bytes_wr"]) /
                      (tc[i]["dram_bytes_rd"] + tc[i]["dram_bytes_wr"]) for i in sel])
    fpi_fp = geomean([sweep[i]["gflop"] * 1e9 / fp[i]["warp_inst"] for i in sel])
    fpi_tc = geomean([sweep[i]["gflop"] * 1e9 / tc[i]["warp_inst"] for i in sel])
    lines.append(f"  warp instructions tiledMM / tensorCore : {r_inst:.1f}x")
    lines.append(f"  FLOP per warp instruction              : {fpi_fp:.1f} vs {fpi_tc:.1f}")
    lines.append(f"  L2 bytes tiledMM / tensorCore          : {r_l2:.1f}x")
    lines.append(f"  DRAM bytes tiledMM / tensorCore        : {r_dram:.1f}x")
    lines.append(f"  shared loads per FFMA (tiledMM)        : "
                 f"{geomean([fp[i]['shared_ld_inst'] * 32 / fp[i]['ffma_thread_inst'] for i in sel]):.2f}")

summary = "\n".join(lines)
open(os.path.join(RES, "summary.txt"), "w").write(summary + "\n")
print(summary)

# ----------------------------------------------------------------- figures
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(os.path.join(RES, name + ".png"), dpi=160)
    fig.savefig(os.path.join(RES, name + ".pdf"))
    plt.close(fig)


y = list(range(len(sweep)))[::-1]

# 1. speed-up per configuration
fig, ax = plt.subplots(figsize=(7.2, 7.4))
ax.barh(y, sp, height=0.62, color=ORANGE, label="tiledTensorCoreMM / tiledMM (this project)")
ax.scatter(spc, y, color=BLUE, s=22, zorder=3, label="cuBLAS FP16-TC / cuBLAS FP32 (library)")
for yy, v in zip(y, sp):
    ax.text(v + 0.3, yy, f"{v:.1f}x", va="center", fontsize=7, color=INK)
ax.set_yticks(y, labels, fontsize=7.5)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Speed-up from using Tensor Cores (x)")
ax.set_title(f"Tensor Core speed-up over CUDA-core FP32, 30 configurations\n{GPU}", fontsize=9)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, fontsize=7.5)
save(fig, "fig_speedup")

# 2. throughput vs problem size
fig, ax = plt.subplots(figsize=(6.4, 3.8))
g = [r["gflop"] for r in sweep]
for keyc, lab, c, mk in (("tflops_tiledMM", "tiledMM (FP32, CUDA cores)", BLUE, "o"),
                         ("tflops_cublasSgemm", "cuBLAS SGEMM (FP32, CUDA cores)", AQUA, "s"),
                         ("tflops_tensorCore", "tiledTensorCoreMM (FP16, Tensor Cores)", ORANGE, "o"),
                         ("tflops_cublasHgemm", "cuBLAS GemmEx (FP16, Tensor Cores)", MAGENTA, "s")):
    ax.scatter(g, [r[keyc] for r in sweep], s=18, color=c, marker=mk, label=lab, zorder=3)
if not math.isnan(PEAK_FP32):
    ax.axhline(PEAK_FP32, color=BLUE, lw=1, ls="--")
    ax.text(min(g), PEAK_FP32 * 1.06, f"FP32 peak {PEAK_FP32:.1f}", fontsize=7, color=INK2)
if not math.isnan(PEAK_TC):
    ax.axhline(PEAK_TC, color=ORANGE, lw=1, ls="--")
    ax.text(min(g), PEAK_TC * 1.06, f"Tensor-Core peak {PEAK_TC:.1f} (profiler clock)", fontsize=7, color=INK2)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Problem size (GFLOP per GEMM)")
ax.set_ylabel("TFLOPS")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.legend(fontsize=7, loc="upper left")
save(fig, "fig_tflops_vs_size")

if HAVE_PROF:
    fp = [prof[(i, "tiledMM")] for i in range(len(sweep))]
    tc = [prof[(i, "tensorCore")] for i in range(len(sweep))]

    # 3. bottleneck map: compute SOL vs memory SOL
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.scatter([d["sol_mem_pct"] for d in fp], [d["sol_sm_pct"] for d in fp], color=BLUE, s=24,
               label="tiledMM")
    ax.scatter([d["sol_mem_pct"] for d in tc], [d["sol_sm_pct"] for d in tc], color=ORANGE, s=24,
               label="tiledTensorCoreMM")
    ax.plot([0, 100], [0, 100], color=GRID, lw=1)
    ax.axvline(60, color=GRID, lw=1, ls=":")
    ax.axhline(60, color=GRID, lw=1, ls=":")
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Memory throughput (% of peak)")
    ax.set_ylabel("Compute (SM) throughput (% of peak)")
    ax.set_title("Speed-of-Light map, one point per configuration", fontsize=9)
    ax.legend(loc="lower left", fontsize=8)
    save(fig, "fig_sol_map")

    # 4. pipe utilisation per configuration
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 7.0), sharey=True)
    for ax, ds, title in ((axs[0], fp, "tiledMM (FP32)"), (axs[1], tc, "tiledTensorCoreMM (FP16 TC)")):
        h = 0.27
        ax.barh([v + h for v in y], [d["pipe_lsu_pct"] for d in ds], height=h, color=BLUE, label="LSU")
        ax.barh(y, [d["pipe_fma_pct"] for d in ds], height=h, color=AQUA, label="FMA")
        ax.barh([v - h for v in y], [d["tensor_fp16_fp32_pct"] for d in ds], height=h, color=ORANGE,
                label="Tensor (FP16->FP32 ops % of peak)")
        ax.set_xlim(0, 105)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("% of peak")
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(y, labels, fontsize=7)
    h_, l_ = axs[1].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=7.5)
    save(fig, "fig_pipes")

    # 5. warp stall breakdown per configuration
    names = [("long_scoreboard", "Long scoreboard (global mem.)", BLUE),
             ("mio_throttle", "MIO throttle (shared mem. queue)", AQUA),
             ("lg_throttle", "LG throttle", "#6250d6"),
             ("barrier", "Barrier", YELLOW),
             ("short_scoreboard", "Short scoreboard (smem result)", MAGENTA),
             ("math_pipe_throttle", "Math-pipe throttle (pipe busy)", ORANGE)]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 7.0), sharey=True)
    for ax, ds, title in ((axs[0], fp, "tiledMM (FP32)"), (axs[1], tc, "tiledTensorCoreMM (FP16 TC)")):
        left = [0.0] * len(ds)
        for key, lab, c in names:
            vals = [d["stalls"].get(key, 0.0) for d in ds]
            ax.barh(y, vals, left=left, height=0.62, color=c, label=lab, edgecolor="white", linewidth=0.5)
            left = [a + b for a, b in zip(left, vals)]
        other = [max(d["warp_latency"] - l, 0) for d, l in zip(ds, left)]
        ax.barh(y, other, left=left, height=0.62, color="#b9b8b2", label="Other", edgecolor="white",
                linewidth=0.5)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Warp cycles per issued instruction")
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(y, labels, fontsize=7)
    h_, l_ = axs[1].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, fontsize=7.5)
    save(fig, "fig_stalls")

    # 6. instruction and traffic reduction
    fig, ax = plt.subplots(figsize=(7.2, 7.0))
    h = 0.27
    ax.barh([v + h for v in y], [f["warp_inst"] / t["warp_inst"] for f, t in zip(fp, tc)], height=h,
            color=BLUE, label="warp instructions")
    ax.barh(y, [f["l2_bytes"] / t["l2_bytes"] for f, t in zip(fp, tc)], height=h, color=AQUA,
            label="L2 traffic (bytes)")
    ax.barh([v - h for v in y], [(f["dram_bytes_rd"] + f["dram_bytes_wr"]) /
                                 max(t["dram_bytes_rd"] + t["dram_bytes_wr"], 1) for f, t in zip(fp, tc)],
            height=h, color=YELLOW, label="DRAM traffic (bytes)")
    ax.set_xscale("log")
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("tiledMM / tiledTensorCoreMM  (how many times more, log scale)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, fontsize=7.5)
    save(fig, "fig_reduction")

print("figures written to", RES)
