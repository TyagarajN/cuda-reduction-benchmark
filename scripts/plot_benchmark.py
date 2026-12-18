import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(ROOT / "benchmarks/results.csv")

output = ROOT / "plots"
output.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "font.size": 12,
})

# Execution time

plt.figure()

plt.loglog(
    df["elements"],
    df["cpu_ms"],
    marker="o",
    linewidth=2,
    label="CPU"
)

plt.loglog(
    df["elements"],
    df["gpu_ms"],
    marker="s",
    linewidth=2,
    label="GPU"
)

plt.xlabel("Number of elements")
plt.ylabel("Execution time (ms)")
plt.title("CPU vs GPU Reduction — RTX 3060")
plt.grid(True, which="both", alpha=0.2)
plt.legend()
plt.tight_layout()

plt.savefig(
    output / "execution_time.png",
    bbox_inches="tight"
)

plt.close()

# Speedup

plt.figure()

plt.semilogx(
    df["elements"],
    df["speedup"],
    marker="o",
    linewidth=2
)

plt.axhline(
    y=1,
    linestyle="--",
    label="CPU/GPU crossover"
)

for x, y in zip(df["elements"], df["speedup"]):
    plt.annotate(
        f"{y:.2f}x",
        (x, y),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center"
    )

plt.xlabel("Number of elements")
plt.ylabel("GPU speedup (x)")
plt.title("GPU Speedup vs Input Size")
plt.grid(True, alpha=0.2)
plt.legend()
plt.tight_layout()

plt.savefig(
    output / "speedup.png",
    bbox_inches="tight"
)

plt.close()

# Effective memory bandwidth

plt.figure()

labels = ["1K", "10K", "100K", "1M", "10M"]

bars = plt.bar(
    labels,
    df["bandwidth_gbps"]
)

plt.bar_label(
    bars,
    fmt="%.2f",
    padding=4
)

plt.xlabel("Number of elements")
plt.ylabel("Effective bandwidth (GB/s)")
plt.title("CUDA Reduction — Effective Memory Bandwidth")
plt.ylim(0, 125)
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig(
    output / "bandwidth.png",
    bbox_inches="tight"
)

plt.close()

print("All benchmark plots generated successfully.")