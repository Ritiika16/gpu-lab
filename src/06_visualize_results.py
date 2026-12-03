
import csv
from pathlib import Path

import numpy as np

import matplotlib

# Non-interactive backend for saving images
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results"
CHARTS_DIR = PROJECT_ROOT / "docs" / "charts"

CHARTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CPU_COLOR = "#64748B"
GPU_COLOR = "#76B900"
ACCENT_COLOR = "#0D9488"
WARNING_COLOR = "#D97706"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "figure.dpi": 120,
    "savefig.dpi": 180
})


# ============================================================
# CSV LOADING
# ============================================================

def load_csv(filename):

    path = RESULTS_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing result file: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        records = list(
            csv.DictReader(file)
        )

    if not records:
        raise ValueError(
            f"Empty result file: {filename}"
        )

    return records


def format_count(value, position=None):

    if value >= 1_000_000:
        return f"{value / 1_000_000:g}M"

    if value >= 1_000:
        return f"{value / 1_000:g}K"

    return f"{value:g}"


# ============================================================
# SAVE CHART
# ============================================================

def save_chart(fig, filename):

    path = CHARTS_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    assert path.is_file()
    assert path.stat().st_size > 0

    print(f"Generated: {filename}")

    print(
        f"File Size: "
        f"{path.stat().st_size / 1024:.2f} KiB"
    )

    return path


# ============================================================
# CHART 1 - MINHASH SPEEDUP
# ============================================================

def plot_minhash_speedup():

    records = load_csv(
        "minhash_benchmark.csv"
    )

    records.sort(
        key=lambda row: int(row["shingle_count"])
    )

    shingles = [
        int(row["shingle_count"])
        for row in records
    ]

    speedups = [
        float(row["speedup"])
        for row in records
    ]

    fig, ax = plt.subplots(
        figsize=(10, 5.5)
    )

    ax.plot(
        shingles,
        speedups,
        marker="o",
        linewidth=2.8,
        color=GPU_COLOR,
        label="GPU speedup"
    )

    ax.axhline(
        1,
        color=CPU_COLOR,
        linestyle="--",
        label="CPU baseline (1x)"
    )

    ax.set_xscale("log")

    ax.set_xticks(shingles)

    ax.xaxis.set_major_formatter(
        FuncFormatter(format_count)
    )

    ax.set_title(
        "GPU MinHash Speedup Across Workload Sizes"
    )

    ax.set_xlabel("Number of Integer Shingles")
    ax.set_ylabel("Speedup (CPU Time / GPU Time)")

    ax.set_ylim(
        0,
        max(speedups) * 1.18
    )

    for x, y in zip(shingles, speedups):

        ax.annotate(
            f"{y:.2f}x",
            (x, y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=10
        )

    ax.legend()

    return save_chart(
        fig,
        "minhash_speedup.png"
    )


# ============================================================
# CHART 2 - CPU VS GPU MINHASH LATENCY
# ============================================================

def plot_minhash_latency():

    records = load_csv(
        "minhash_benchmark.csv"
    )

    records.sort(
        key=lambda row: int(row["shingle_count"])
    )

    labels = [
        format_count(
            int(row["shingle_count"])
        )
        for row in records
    ]

    cpu_times = [
        float(row["cpu_median_ms"])
        for row in records
    ]

    gpu_times = [
        float(row["gpu_median_ms"])
        for row in records
    ]

    positions = np.arange(len(records))

    width = 0.36

    fig, ax = plt.subplots(
        figsize=(10, 5.5)
    )

    ax.bar(
        positions - width / 2,
        cpu_times,
        width,
        label="CPU - NumPy",
        color=CPU_COLOR
    )

    ax.bar(
        positions + width / 2,
        gpu_times,
        width,
        label="GPU - CuPy",
        color=GPU_COLOR
    )

    ax.set_xticks(
        positions,
        labels
    )

    ax.set_yscale("log")

    ax.set_title(
        "CPU vs GPU MinHash Execution Latency"
    )

    ax.set_xlabel("Number of Integer Shingles")

    ax.set_ylabel(
        "Median Execution Time (ms, log scale)"
    )

    ax.legend()

    return save_chart(
        fig,
        "minhash_latency.png"
    )


# ============================================================
# CHART 3 - MINHASH MEMORY SCALABILITY
# ============================================================

def plot_minhash_memory():

    records = load_csv(
        "minhash_benchmark.csv"
    )

    records.sort(
        key=lambda row: int(row["shingle_count"])
    )

    shingles = [
        int(row["shingle_count"])
        for row in records
    ]

    pool_memory = [
        float(row["highest_pool_memory_mib"])
        for row in records
    ]

    full_matrix_memory = [
        (
            int(row["shingle_count"])
            * int(row["hash_functions"])
            * 8
        ) / (1024 ** 2)

        for row in records
    ]

    batch_matrix_memory = [
        (
            min(
                int(row["shingle_count"]),
                int(row["shingle_batch_size"])
            )
            * int(row["hash_functions"])
            * 8
        ) / (1024 ** 2)

        for row in records
    ]

    fig, ax = plt.subplots(
        figsize=(10, 5.5)
    )

    ax.plot(
        shingles,
        full_matrix_memory,
        marker="o",
        linestyle="--",
        color=CPU_COLOR,
        label="Theoretical full matrix"
    )

    ax.plot(
        shingles,
        batch_matrix_memory,
        marker="s",
        linewidth=2,
        color=ACCENT_COLOR,
        label="Theoretical batched matrix"
    )

    ax.plot(
        shingles,
        pool_memory,
        marker="o",
        linewidth=2.5,
        color=GPU_COLOR,
        label="Observed sampled CuPy pool"
    )

    ax.set_xscale("log")

    ax.set_xticks(shingles)

    ax.xaxis.set_major_formatter(
        FuncFormatter(format_count)
    )

    ax.set_title(
        "Memory Scalability of Batched MinHash"
    )

    ax.set_xlabel("Number of Integer Shingles")
    ax.set_ylabel("Memory (MiB)")

    ax.legend()

    return save_chart(
        fig,
        "minhash_memory_scalability.png"
    )


# ============================================================
# CHART 4 - BATCH SIZE OPTIMIZATION
# ============================================================

def plot_batch_optimization():

    records = load_csv(
        "batch_size_benchmark.csv"
    )

    records.sort(
        key=lambda row: int(row["batch_size"])
    )

    summary = {
        row["metric"]: row["value"]

        for row in load_csv(
            "batching_summary.csv"
        )
    }

    balanced_size = int(
        summary["recommended_balanced_batch_size"]
    )

    batch_sizes = [
        int(row["batch_size"])
        for row in records
    ]

    labels = [
        format_count(size)
        for size in batch_sizes
    ]

    latencies = [
        float(row["gpu_median_ms"])
        for row in records
    ]

    memory = [
        float(row["highest_pool_memory_mib"])
        for row in records
    ]

    colors = [
        GPU_COLOR
        if size == balanced_size
        else CPU_COLOR

        for size in batch_sizes
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    axes[0].bar(
        labels,
        latencies,
        color=colors
    )

    axes[0].set_title(
        "GPU Pipeline Latency"
    )

    axes[0].set_xlabel("Batch Size")
    axes[0].set_ylabel("Median Time (ms)")

    cpu_baseline = float(
        records[0]["cpu_median_ms"]
    )

    axes[0].axhline(
        cpu_baseline,
        linestyle="--",
        color=WARNING_COLOR,
        label="CPU baseline"
    )

    axes[0].legend()

    axes[1].bar(
        labels,
        memory,
        color=colors
    )

    axes[1].set_title(
        "Sampled CuPy Pool Allocation"
    )

    axes[1].set_xlabel("Batch Size")
    axes[1].set_ylabel("Memory (MiB)")

    fig.suptitle(
        "Batch Size Optimization - "
        f"Balanced Configuration: "
        f"{format_count(balanced_size)}",
        fontsize=14,
        fontweight="bold"
    )

    return save_chart(
        fig,
        "batch_size_optimization.png"
    )


# ============================================================
# CHART 5 - DOCUMENT SIMILARITY HEATMAP
# ============================================================

def plot_document_similarity():

    records = load_csv(
        "document_similarity.csv"
    )

    document_ids = sorted({
        row["document_a"]
        for row in records
    } | {
        row["document_b"]
        for row in records
    })

    index_map = {
        document_id: index

        for index, document_id
        in enumerate(document_ids)
    }

    size = len(document_ids)

    matrix = np.eye(
        size,
        dtype=np.float64
    )

    for row in records:

        i = index_map[
            row["document_a"]
        ]

        j = index_map[
            row["document_b"]
        ]

        similarity = float(
            row["gpu_minhash_similarity"]
        )

        matrix[i, j] = similarity
        matrix[j, i] = similarity

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    image = ax.imshow(
        matrix,
        cmap="YlGn",
        vmin=0,
        vmax=1
    )

    ax.set_xticks(
        range(size),
        document_ids,
        rotation=45,
        ha="right"
    )

    ax.set_yticks(
        range(size),
        document_ids
    )

    ax.grid(False)

    for i in range(size):

        for j in range(size):

            score = matrix[i, j]

            ax.text(
                j,
                i,
                f"{score:.2f}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if score >= 0.75
                    else "black"
                ),
                fontsize=10
            )

    ax.set_title(
        "MinHash Document Similarity Matrix"
    )

    colorbar = fig.colorbar(
        image,
        ax=ax
    )

    colorbar.set_label(
        "Estimated Jaccard Similarity"
    )

    return save_chart(
        fig,
        "document_similarity_heatmap.png"
    )


# ============================================================
# CHART 6 - GPU DATA TRANSFER OVERHEAD
# ============================================================

def plot_transfer_overhead():

    records = load_csv(
        "transfer_benchmark.csv"
    )

    records.sort(
        key=lambda row: int(row["dataset_size"])
    )

    labels = [
        format_count(
            int(row["dataset_size"])
        )
        for row in records
    ]

    cpu_times = [
        float(row["cpu_median_ms"])
        for row in records
    ]

    gpu_compute = [
        float(row["gpu_compute_ms"])
        for row in records
    ]

    gpu_end_to_end = [
        float(row["gpu_end_to_end_ms"])
        for row in records
    ]

    positions = np.arange(len(records))

    width = 0.25

    fig, ax = plt.subplots(
        figsize=(10, 5.5)
    )

    ax.bar(
        positions - width,
        cpu_times,
        width,
        label="CPU execution",
        color=CPU_COLOR
    )

    ax.bar(
        positions,
        gpu_compute,
        width,
        label="GPU computation only",
        color=GPU_COLOR
    )

    ax.bar(
        positions + width,
        gpu_end_to_end,
        width,
        label="GPU end-to-end",
        color=WARNING_COLOR
    )

    ax.set_xticks(
        positions,
        labels
    )

    ax.set_title(
        "Impact of Data Transfer on GPU Performance"
    )

    ax.set_xlabel("Dataset Size")
    ax.set_ylabel("Median Execution Time (ms)")

    ax.legend()

    return save_chart(
        fig,
        "gpu_transfer_overhead.png"
    )


# ============================================================
# MAIN VISUALIZATION PIPELINE
# ============================================================

def main():

    print("=" * 80)
    print("STEP 6.3 - PERFORMANCE VISUALIZATION")
    print("=" * 80)

    print(
        f"Matplotlib Version: "
        f"{matplotlib.__version__}"
    )

    print(f"Results Directory: {RESULTS_DIR}")
    print(f"Charts Directory: {CHARTS_DIR}")

    chart_functions = [
        plot_minhash_speedup,
        plot_minhash_latency,
        plot_minhash_memory,
        plot_batch_optimization,
        plot_document_similarity,
        plot_transfer_overhead
    ]

    generated_charts = []

    for index, chart_function in enumerate(
        chart_functions,
        start=1
    ):

        print("\n" + "-" * 70)

        print(
            f"CHART {index}/{len(chart_functions)}"
        )

        generated_charts.append(
            chart_function()
        )

    print("\nCHART VALIDATION")
    print("-" * 70)

    for path in generated_charts:

        assert path.is_file()
        assert path.stat().st_size > 0

        # Confirm image can be decoded
        image = plt.imread(path)

        assert image.ndim in (2, 3)
        assert image.size > 0

        print(f"{path.name}: PASSED")

    assert len(generated_charts) == 6

    total_bytes = sum(
        path.stat().st_size
        for path in generated_charts
    )

    print("\nVISUALIZATION SUMMARY")
    print("-" * 70)

    print(
        f"Generated Charts: "
        f"{len(generated_charts)}/6"
    )

    print(
        f"Total Chart Size: "
        f"{total_bytes / 1024:.2f} KiB"
    )

    print("Chart Readability Validation: PASSED")
    print("Image File Validation: PASSED")

    print("\n" + "=" * 80)
    print("STEP 6.3 - CHART GENERATION: PASSED")
    print("=" * 80)


if __name__ == "__main__":

    main()
