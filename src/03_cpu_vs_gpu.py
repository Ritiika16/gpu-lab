
import time
import statistics

import numpy as np
import cupy as cp


# ============================================================
# CONFIGURATION
# ============================================================

MIB = 1024 ** 2

MEMORY_LIMIT = 512 * MIB
WARMUP_RUNS = 3
BENCHMARK_RUNS = 10

memory_pool = cp.get_default_memory_pool()
memory_pool.set_limit(size=MEMORY_LIMIT)


# ============================================================
# CPU BENCHMARK UTILITY
# ============================================================

def benchmark_cpu(
    operation,
    warmup_runs=WARMUP_RUNS,
    repeats=BENCHMARK_RUNS
):
    if warmup_runs < 0 or repeats < 1:
        raise ValueError("Invalid benchmark configuration.")

    # Warm-up executions
    for _ in range(warmup_runs):
        operation()

    timings = []

    # Measured executions
    for _ in range(repeats):

        start = time.perf_counter()

        operation()

        end = time.perf_counter()

        elapsed_ms = (end - start) * 1000
        timings.append(elapsed_ms)

    return summarize_timings(timings)


# ============================================================
# GPU BENCHMARK UTILITY
# ============================================================

def benchmark_gpu(
    operation,
    warmup_runs=WARMUP_RUNS,
    repeats=BENCHMARK_RUNS
):
    if warmup_runs < 0 or repeats < 1:
        raise ValueError("Invalid benchmark configuration.")

    device = cp.cuda.Device(0)

    # Warm-up executions
    for _ in range(warmup_runs):

        operation()

        device.synchronize()

    timings = []

    # Measured executions
    for _ in range(repeats):

        # Ensure previous GPU work has finished
        device.synchronize()

        start = time.perf_counter()

        operation()

        # Wait for current GPU computation
        device.synchronize()

        end = time.perf_counter()

        elapsed_ms = (end - start) * 1000
        timings.append(elapsed_ms)

    return summarize_timings(timings)


# ============================================================
# STATISTICAL SUMMARY
# ============================================================

def summarize_timings(timings):

    return {
        "runs": len(timings),
        "min_ms": min(timings),
        "max_ms": max(timings),
        "mean_ms": statistics.mean(timings),
        "median_ms": statistics.median(timings),
        "std_ms": statistics.pstdev(timings)
    }


# ============================================================
# SPEEDUP CALCULATION
# ============================================================

def calculate_speedup(cpu_ms, gpu_ms):

    if gpu_ms <= 0:
        raise ValueError("GPU execution time must be positive.")

    return cpu_ms / gpu_ms


# ============================================================
# DISPLAY UTILITIES
# ============================================================

def print_benchmark(label, results):

    print(f"\n{label}")
    print("-" * 60)

    print(f"Runs        : {results['runs']}")
    print(f"Minimum     : {results['min_ms']:.6f} ms")
    print(f"Maximum     : {results['max_ms']:.6f} ms")
    print(f"Mean        : {results['mean_ms']:.6f} ms")
    print(f"Median      : {results['median_ms']:.6f} ms")
    print(f"Std Dev     : {results['std_ms']:.6f} ms")


# ============================================================
# INITIAL BENCHMARK TEST
# ============================================================

def main():

    print("=" * 60)
    print("STEP 3.1 - BENCHMARKING UTILITIES")
    print("=" * 60)

    print(f"Warm-up Runs : {WARMUP_RUNS}")
    print(f"Measured Runs: {BENCHMARK_RUNS}")
    print(f"Memory Limit : {MEMORY_LIMIT / MIB:.0f} MiB")

    # Small reproducible dataset
    cpu_a = np.arange(1000, dtype=np.float32)
    cpu_b = np.arange(1000, dtype=np.float32)

    gpu_a = None
    gpu_b = None

    try:

        gpu_a = cp.asarray(cpu_a)
        gpu_b = cp.asarray(cpu_b)

        # Validate correctness before benchmarking
        np.testing.assert_array_equal(
            cpu_a + cpu_b,
            cp.asnumpy(gpu_a + gpu_b)
        )

        print("\nCorrectness Validation: PASSED")

        # Benchmark identical operations
        cpu_stats = benchmark_cpu(
            lambda: cpu_a + cpu_b
        )

        gpu_stats = benchmark_gpu(
            lambda: gpu_a + gpu_b
        )

        print_benchmark("CPU BENCHMARK", cpu_stats)
        print_benchmark("GPU BENCHMARK", gpu_stats)

        speedup = calculate_speedup(
            cpu_stats["median_ms"],
            gpu_stats["median_ms"]
        )

        print("\nPERFORMANCE COMPARISON")
        print("-" * 60)

        print("Dataset Size: 1000 elements")
        print(f"GPU Speedup : {speedup:.6f}x")

        if speedup > 1:
            print("Result: GPU is faster")

        elif speedup < 1:
            print("Result: CPU is faster")
            print(f"CPU is {1 / speedup:.2f}x faster")

        else:
            print("Result: Equal performance")

    finally:

        gpu_a = None
        gpu_b = None

        memory_pool.free_all_blocks()

        print("\nMEMORY CLEANUP")
        print("-" * 60)
        print("Pool Used Bytes:", memory_pool.used_bytes())
        print("Pool Total Bytes:", memory_pool.total_bytes())

    print("\n" + "=" * 60)
    print("STEP 3.1: PASSED")
    print("=" * 60)


if __name__ == "__main__":

    try:
        main()

    except cp.cuda.memory.OutOfMemoryError as error:

        print("GPU OUT OF MEMORY:", error)
        raise


# ============================================================
# STEP 3.2 - ELEMENT-WISE WORKLOAD BENCHMARKING
# ============================================================

def benchmark_elementwise_operations():

    print("\n" + "=" * 60)
    print("STEP 3.2 - ELEMENT-WISE WORKLOAD BENCHMARKING")
    print("=" * 60)

    DATASET_SIZE = 100_000

    # Reproducible input data
    rng = np.random.default_rng(seed=42)

    cpu_a = rng.uniform(
        1, 100, DATASET_SIZE
    ).astype(np.float32)

    cpu_b = rng.uniform(
        1, 100, DATASET_SIZE
    ).astype(np.float32)

    gpu_a = None
    gpu_b = None
    gpu_operations = {}

    benchmark_results = []

    print(f"Dataset Size : {DATASET_SIZE:,}")
    print(f"Data Type    : {cpu_a.dtype}")
    print(f"Warm-up Runs : {WARMUP_RUNS}")
    print(f"Measured Runs: {BENCHMARK_RUNS}")

    print(
        f"Input Memory : "
        f"{(cpu_a.nbytes + cpu_b.nbytes) / MIB:.4f} MiB"
    )

    try:

        # Transfer inputs outside the timed section
        gpu_a = cp.asarray(cpu_a)
        gpu_b = cp.asarray(cpu_b)

        # CPU workloads
        cpu_operations = {
            "Addition":
                lambda: cpu_a + cpu_b,

            "Multiplication":
                lambda: cpu_a * cpu_b,

            "Square Root":
                lambda: np.sqrt(cpu_a),

            "Combined Arithmetic":
                lambda: (cpu_a + cpu_b) * (cpu_a - cpu_b),

            "Mathematical Transformation":
                lambda: (
                    np.sin(cpu_a)
                    + np.cos(cpu_b)
                    + np.sqrt(cpu_a)
                )
        }

        # Equivalent GPU workloads
        gpu_operations = {
            "Addition":
                lambda: gpu_a + gpu_b,

            "Multiplication":
                lambda: gpu_a * gpu_b,

            "Square Root":
                lambda: cp.sqrt(gpu_a),

            "Combined Arithmetic":
                lambda: (gpu_a + gpu_b) * (gpu_a - gpu_b),

            "Mathematical Transformation":
                lambda: (
                    cp.sin(gpu_a)
                    + cp.cos(gpu_b)
                    + cp.sqrt(gpu_a)
                )
        }

        # Benchmark each operation
        for operation_name in cpu_operations:

            print("\n" + "-" * 60)
            print(f"WORKLOAD: {operation_name}")
            print("-" * 60)

            cpu_operation = cpu_operations[operation_name]
            gpu_operation = gpu_operations[operation_name]

            # Correctness validation
            cpu_output = cpu_operation()
            gpu_output = cp.asnumpy(gpu_operation())

            np.testing.assert_allclose(
                cpu_output,
                gpu_output,
                rtol=1e-5,
                atol=1e-5
            )

            print("Correctness Validation: PASSED")

            # Benchmark CPU
            cpu_stats = benchmark_cpu(cpu_operation)

            # Benchmark GPU
            gpu_stats = benchmark_gpu(gpu_operation)

            cpu_median = cpu_stats["median_ms"]
            gpu_median = gpu_stats["median_ms"]

            speedup = calculate_speedup(
                cpu_median,
                gpu_median
            )

            winner = (
                "GPU" if speedup > 1
                else "CPU" if speedup < 1
                else "Equal"
            )

            print(f"CPU Median : {cpu_median:.6f} ms")
            print(f"GPU Median : {gpu_median:.6f} ms")
            print(f"GPU Speedup: {speedup:.6f}x")
            print(f"Winner     : {winner}")

            benchmark_results.append({
                "operation": operation_name,
                "dataset_size": DATASET_SIZE,
                "cpu_median_ms": cpu_median,
                "gpu_median_ms": gpu_median,
                "speedup": speedup,
                "winner": winner
            })

            print(
                f"Pool Used  : "
                f"{memory_pool.used_bytes() / MIB:.4f} MiB"
            )

            print(
                f"Pool Total : "
                f"{memory_pool.total_bytes() / MIB:.4f} MiB"
            )

            del cpu_output, gpu_output

        # Display benchmark summary
        print("\n" + "=" * 80)
        print("ELEMENT-WISE BENCHMARK SUMMARY")
        print("=" * 80)

        print(
            f"{'Operation':<30}"
            f"{'CPU (ms)':>12}"
            f"{'GPU (ms)':>12}"
            f"{'Speedup':>12}"
            f"{'Winner':>10}"
        )

        print("-" * 80)

        for result in benchmark_results:

            print(
                f"{result['operation']:<30}"
                f"{result['cpu_median_ms']:>12.6f}"
                f"{result['gpu_median_ms']:>12.6f}"
                f"{result['speedup']:>11.4f}x"
                f"{result['winner']:>10}"
            )

        # Count GPU wins
        gpu_wins = sum(
            result["winner"] == "GPU"
            for result in benchmark_results
        )

        cpu_wins = sum(
            result["winner"] == "CPU"
            for result in benchmark_results
        )

        print(f"\nGPU Wins: {gpu_wins}")
        print(f"CPU Wins: {cpu_wins}")

        best_workload = max(
            benchmark_results,
            key=lambda result: result["speedup"]
        )

        print(
            "Best Relative GPU Workload:",
            best_workload["operation"]
        )

    except cp.cuda.memory.OutOfMemoryError as error:

        print("\nGPU OUT OF MEMORY:", error)
        raise

    finally:

        # Release GPU array references
        gpu_operations.clear()
        gpu_a = None
        gpu_b = None

        cp.cuda.Device(0).synchronize()

        memory_pool.free_all_blocks()

        print("\nMEMORY CLEANUP")
        print("-" * 60)

        print("Pool Used Bytes:", memory_pool.used_bytes())
        print("Pool Total Bytes:", memory_pool.total_bytes())

        free_memory, total_memory = (
            cp.cuda.runtime.memGetInfo()
        )

        used_memory_mib = (
            total_memory - free_memory
        ) / MIB

        print(
            f"Total GPU Used Memory: "
            f"{used_memory_mib:.2f} MiB"
        )

        if used_memory_mib <= 1024:
            print("GPU Memory Safety Check: PASSED")
        else:
            print("WARNING: GPU memory exceeds project target.")

    print("\n" + "=" * 60)
    print("STEP 3.2: PASSED")
    print("=" * 60)

    return benchmark_results


if __name__ == "__main__":

    elementwise_results = benchmark_elementwise_operations()


# ============================================================
# STEP 3.3 - DATASET SIZE SCALABILITY BENCHMARK
# ============================================================

def benchmark_dataset_sizes():

    print("\n" + "=" * 80)
    print("STEP 3.3 - DATASET SIZE SCALABILITY BENCHMARK")
    print("=" * 80)

    DATASET_SIZES = [
        1_000,
        10_000,
        100_000,
        500_000,
        1_000_000,
        2_000_000,
        5_000_000
    ]

    GPU_MEMORY_TARGET_MIB = 1024

    rng = np.random.default_rng(seed=42)

    scalability_results = []

    device = cp.cuda.Device(0)

    for dataset_size in DATASET_SIZES:

        print("\n" + "-" * 80)
        print(f"DATASET SIZE: {dataset_size:,}")
        print("-" * 80)

        # Conservative working memory estimate:
        # Allow space for inputs, outputs and temporaries.
        estimated_memory = (
            dataset_size * 4 * 8
        )

        free_memory, total_memory = (
            cp.cuda.runtime.memGetInfo()
        )

        used_memory = total_memory - free_memory

        estimated_memory_mib = estimated_memory / MIB

        projected_memory_mib = (
            used_memory + estimated_memory
        ) / MIB

        print(
            f"Estimated Working Memory: "
            f"{estimated_memory_mib:.2f} MiB"
        )

        print(
            f"Projected Total GPU Memory: "
            f"{projected_memory_mib:.2f} MiB"
        )

        # Memory safety checks
        if (
            estimated_memory > free_memory
            or estimated_memory > MEMORY_LIMIT
            or projected_memory_mib > GPU_MEMORY_TARGET_MIB
        ):

            print("SKIPPED: GPU memory safety limit.")
            break

        gpu_a = None
        gpu_b = None
        gpu_operations = {}
        cpu_operations = {}
        gpu_operation = None
        cpu_operation = None

        try:

            # Create identical input data
            cpu_a = rng.uniform(
                1, 100, dataset_size
            ).astype(np.float32)

            cpu_b = rng.uniform(
                1, 100, dataset_size
            ).astype(np.float32)

            # Transfer outside timed section
            gpu_a = cp.asarray(cpu_a)
            gpu_b = cp.asarray(cpu_b)

            cpu_operations = {
                "Addition":
                    lambda: cpu_a + cpu_b,

                "Mathematical Transformation":
                    lambda: (
                        np.sin(cpu_a)
                        + np.cos(cpu_b)
                        + np.sqrt(cpu_a)
                    )
            }

            gpu_operations = {
                "Addition":
                    lambda: gpu_a + gpu_b,

                "Mathematical Transformation":
                    lambda: (
                        cp.sin(gpu_a)
                        + cp.cos(gpu_b)
                        + cp.sqrt(gpu_a)
                    )
            }

            for operation_name in cpu_operations:

                cpu_operation = cpu_operations[
                    operation_name
                ]

                gpu_operation = gpu_operations[
                    operation_name
                ]

                print(f"\nOperation: {operation_name}")

                # Correctness validation
                cpu_output = cpu_operation()

                gpu_output = cp.asnumpy(
                    gpu_operation()
                )

                np.testing.assert_allclose(
                    cpu_output,
                    gpu_output,
                    rtol=1e-5,
                    atol=1e-5
                )

                del cpu_output, gpu_output

                print("Correctness Validation: PASSED")

                # Execute benchmarks
                cpu_stats = benchmark_cpu(
                    cpu_operation
                )

                gpu_stats = benchmark_gpu(
                    gpu_operation
                )

                cpu_median = cpu_stats["median_ms"]
                gpu_median = gpu_stats["median_ms"]

                speedup = calculate_speedup(
                    cpu_median,
                    gpu_median
                )

                winner = (
                    "GPU" if speedup > 1
                    else "CPU" if speedup < 1
                    else "Equal"
                )

                device.synchronize()

                free_memory, total_memory = (
                    cp.cuda.runtime.memGetInfo()
                )

                used_memory_mib = (
                    total_memory - free_memory
                ) / MIB

                print(
                    f"CPU Median : {cpu_median:.6f} ms"
                )

                print(
                    f"GPU Median : {gpu_median:.6f} ms"
                )

                print(
                    f"GPU Speedup: {speedup:.4f}x"
                )

                print(f"Winner     : {winner}")

                print(
                    f"GPU Memory : {used_memory_mib:.2f} MiB"
                )

                scalability_results.append({
                    "operation": operation_name,
                    "dataset_size": dataset_size,
                    "cpu_median_ms": cpu_median,
                    "gpu_median_ms": gpu_median,
                    "speedup": speedup,
                    "winner": winner,
                    "gpu_memory_mib": used_memory_mib
                })

                if used_memory_mib > GPU_MEMORY_TARGET_MIB:

                    raise RuntimeError(
                        "GPU memory safety target exceeded."
                    )

        except cp.cuda.memory.OutOfMemoryError as error:

            print("\nGPU OUT OF MEMORY:", error)

            print(
                "Stopping scalability benchmark safely."
            )

            break

        finally:

            # Release GPU references
            gpu_operations.clear()
            cpu_operations.clear()

            gpu_operation = None
            cpu_operation = None

            gpu_a = None
            gpu_b = None

            device.synchronize()

            memory_pool.free_all_blocks()

            print(
                "\nPool After Cleanup:",
                memory_pool.total_bytes()
            )

    # ========================================================
    # SCALABILITY SUMMARY
    # ========================================================

    print("\n" + "=" * 100)
    print("DATASET SCALABILITY SUMMARY")
    print("=" * 100)

    print(
        f"{'Operation':<30}"
        f"{'Elements':>12}"
        f"{'CPU (ms)':>12}"
        f"{'GPU (ms)':>12}"
        f"{'Speedup':>12}"
        f"{'Winner':>10}"
    )

    print("-" * 100)

    for result in scalability_results:

        print(
            f"{result['operation']:<30}"
            f"{result['dataset_size']:>12,}"
            f"{result['cpu_median_ms']:>12.6f}"
            f"{result['gpu_median_ms']:>12.6f}"
            f"{result['speedup']:>11.4f}x"
            f"{result['winner']:>10}"
        )

    # ========================================================
    # PERFORMANCE CROSSOVER ANALYSIS
    # ========================================================

    print("\nPERFORMANCE CROSSOVER ANALYSIS")
    print("-" * 80)

    for operation_name in [
        "Addition",
        "Mathematical Transformation"
    ]:

        operation_results = [
            result
            for result in scalability_results
            if result["operation"] == operation_name
        ]

        gpu_wins = [
            result
            for result in operation_results
            if result["speedup"] > 1
        ]

        print(f"\nOperation: {operation_name}")

        if gpu_wins:

            first_gpu_win = min(
                gpu_wins,
                key=lambda result: result["dataset_size"]
            )

            print(
                "First Observed GPU Win:",
                f"{first_gpu_win['dataset_size']:,} elements"
            )

            print(
                "Speedup:",
                f"{first_gpu_win['speedup']:.4f}x"
            )

        else:

            print(
                "No GPU advantage observed "
                "within tested dataset sizes."
            )

        if operation_results:

            best_result = max(
                operation_results,
                key=lambda result: result["speedup"]
            )

            print(
                "Best GPU Speedup:",
                f"{best_result['speedup']:.4f}x"
            )

            print(
                "Best Dataset Size:",
                f"{best_result['dataset_size']:,}"
            )

    # Final memory validation
    print("\nFINAL MEMORY VALIDATION")
    print("-" * 80)

    print("Pool Used Bytes:", memory_pool.used_bytes())
    print("Pool Total Bytes:", memory_pool.total_bytes())

    assert memory_pool.used_bytes() == 0
    assert memory_pool.total_bytes() == 0

    free_memory, total_memory = (
        cp.cuda.runtime.memGetInfo()
    )

    print(
        f"Total GPU Used Memory: "
        f"{(total_memory - free_memory) / MIB:.2f} MiB"
    )

    expected_results = len(DATASET_SIZES) * 2

    print(
        f"Completed Benchmarks: "
        f"{len(scalability_results)}/{expected_results}"
    )

    print("\n" + "=" * 80)

    if len(scalability_results) == expected_results:
        print("STEP 3.3: PASSED")
    else:
        print("STEP 3.3: PARTIALLY COMPLETED")

    print("=" * 80)

    return scalability_results


if __name__ == "__main__":

    scalability_results = benchmark_dataset_sizes()


# ============================================================
# STEP 3.4 - CPU/GPU DATA TRANSFER OVERHEAD
# ============================================================

def benchmark_transfer_overhead():

    print("\n" + "=" * 80)
    print("STEP 3.4 - DATA TRANSFER OVERHEAD")
    print("=" * 80)

    DATASET_SIZES = [
        10_000,
        100_000,
        500_000,
        1_000_000
    ]

    rng = np.random.default_rng(seed=42)
    device = cp.cuda.Device(0)

    transfer_results = []

    def mathematical_transform(a, b, xp):

        return (
            xp.sin(a)
            + xp.cos(b)
            + xp.sqrt(a)
        )

    for dataset_size in DATASET_SIZES:

        print("\n" + "-" * 80)
        print(f"DATASET SIZE: {dataset_size:,}")
        print("-" * 80)

        # Conservative memory estimate
        estimated_memory = dataset_size * 4 * 12

        free_memory, total_memory = (
            cp.cuda.runtime.memGetInfo()
        )

        projected_memory = (
            total_memory
            - free_memory
            + estimated_memory
        )

        if (
            estimated_memory > free_memory
            or estimated_memory > MEMORY_LIMIT
            or projected_memory > 1024 * MIB
        ):
            print("SKIPPED: GPU memory safety limit.")
            break

        cpu_a = rng.uniform(
            1, 100, dataset_size
        ).astype(np.float32)

        cpu_b = rng.uniform(
            1, 100, dataset_size
        ).astype(np.float32)

        gpu_a = None
        gpu_b = None
        gpu_output = None

        try:

            gpu_a = cp.asarray(cpu_a)
            gpu_b = cp.asarray(cpu_b)

            print(
                f"Input Memory: "
                f"{(cpu_a.nbytes + cpu_b.nbytes) / MIB:.4f} MiB"
            )

            # ================================================
            # 1. CPU COMPUTATION
            # ================================================

            def cpu_compute():

                return mathematical_transform(
                    cpu_a,
                    cpu_b,
                    np
                )

            # ================================================
            # 2. GPU RESIDENT-DATA COMPUTATION
            # ================================================

            def gpu_compute():

                return mathematical_transform(
                    gpu_a,
                    gpu_b,
                    cp
                )

            # ================================================
            # 3. HOST-TO-DEVICE TRANSFER
            # ================================================

            def host_to_device():

                return (
                    cp.asarray(cpu_a),
                    cp.asarray(cpu_b)
                )

            # ================================================
            # 4. DEVICE-TO-HOST TRANSFER
            # ================================================

            gpu_output = gpu_compute()

            device.synchronize()

            def device_to_host():

                return cp.asnumpy(gpu_output)

            # ================================================
            # 5. COMPLETE GPU PIPELINE
            # ================================================

            def gpu_end_to_end():

                # CPU -> GPU
                input_a = cp.asarray(cpu_a)
                input_b = cp.asarray(cpu_b)

                # GPU computation
                output = mathematical_transform(
                    input_a,
                    input_b,
                    cp
                )

                # GPU -> CPU
                return cp.asnumpy(output)

            # ================================================
            # 6. CORRECTNESS VALIDATION
            # ================================================

            expected = cpu_compute()
            actual = gpu_end_to_end()

            np.testing.assert_allclose(
                expected,
                actual,
                rtol=1e-5,
                atol=1e-5
            )

            del expected, actual

            print("Correctness Validation: PASSED")

            # ================================================
            # 7. EXECUTE BENCHMARKS
            # ================================================

            cpu_stats = benchmark_cpu(
                cpu_compute
            )

            gpu_compute_stats = benchmark_gpu(
                gpu_compute
            )

            h2d_stats = benchmark_gpu(
                host_to_device
            )

            d2h_stats = benchmark_gpu(
                device_to_host
            )

            gpu_e2e_stats = benchmark_gpu(
                gpu_end_to_end
            )

            cpu_ms = cpu_stats["median_ms"]

            gpu_compute_ms = (
                gpu_compute_stats["median_ms"]
            )

            h2d_ms = h2d_stats["median_ms"]
            d2h_ms = d2h_stats["median_ms"]

            gpu_e2e_ms = (
                gpu_e2e_stats["median_ms"]
            )

            # ================================================
            # 8. PERFORMANCE METRICS
            # ================================================

            compute_speedup = calculate_speedup(
                cpu_ms,
                gpu_compute_ms
            )

            e2e_speedup = calculate_speedup(
                cpu_ms,
                gpu_e2e_ms
            )

            estimated_transfer_ms = h2d_ms + d2h_ms

            added_latency_ms = (
                gpu_e2e_ms - gpu_compute_ms
            )

            winner = (
                "GPU" if e2e_speedup > 1
                else "CPU" if e2e_speedup < 1
                else "Equal"
            )

            print("\nTIMING RESULTS")
            print("-" * 60)

            print(
                f"CPU Computation     : "
                f"{cpu_ms:.6f} ms"
            )

            print(
                f"GPU Computation     : "
                f"{gpu_compute_ms:.6f} ms"
            )

            print(
                f"Host-to-Device      : "
                f"{h2d_ms:.6f} ms"
            )

            print(
                f"Device-to-Host      : "
                f"{d2h_ms:.6f} ms"
            )

            print(
                f"GPU End-to-End      : "
                f"{gpu_e2e_ms:.6f} ms"
            )

            print(
                f"Estimated Transfers : "
                f"{estimated_transfer_ms:.6f} ms"
            )

            print(
                f"Added E2E Latency   : "
                f"{added_latency_ms:.6f} ms"
            )

            print("\nSPEEDUP ANALYSIS")
            print("-" * 60)

            print(
                f"Compute Speedup : "
                f"{compute_speedup:.4f}x"
            )

            print(
                f"End-to-End Speedup : "
                f"{e2e_speedup:.4f}x"
            )

            print(f"End-to-End Winner  : {winner}")

            device.synchronize()

            free_memory, total_memory = (
                cp.cuda.runtime.memGetInfo()
            )

            used_memory_mib = (
                total_memory - free_memory
            ) / MIB

            print(
                f"GPU Memory Used: "
                f"{used_memory_mib:.2f} MiB"
            )

            transfer_results.append({
                "operation": "Mathematical Transformation",
                "dataset_size": dataset_size,
                "cpu_median_ms": cpu_ms,
                "gpu_compute_ms": gpu_compute_ms,
                "host_to_device_ms": h2d_ms,
                "device_to_host_ms": d2h_ms,
                "gpu_end_to_end_ms": gpu_e2e_ms,
                "estimated_transfer_ms": estimated_transfer_ms,
                "added_latency_ms": added_latency_ms,
                "compute_speedup": compute_speedup,
                "end_to_end_speedup": e2e_speedup,
                "winner": winner,
                "gpu_memory_mib": used_memory_mib
            })

            if used_memory_mib > 1024:
                print("WARNING: Memory target exceeded.")
                break

        except cp.cuda.memory.OutOfMemoryError as error:

            print("\nGPU OUT OF MEMORY:", error)
            print("Stopping benchmark safely.")
            break

        finally:

            gpu_a = None
            gpu_b = None
            gpu_output = None

            device.synchronize()

            memory_pool.free_all_blocks()

            print(
                "Pool After Cleanup:",
                memory_pool.total_bytes()
            )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 100)
    print("DATA TRANSFER BENCHMARK SUMMARY")
    print("=" * 100)

    print(
        f"{'Elements':>12}"
        f"{'CPU (ms)':>12}"
        f"{'GPU Comp':>12}"
        f"{'H2D (ms)':>12}"
        f"{'D2H (ms)':>12}"
        f"{'GPU E2E':>12}"
        f"{'E2E Speedup':>14}"
        f"{'Winner':>10}"
    )

    print("-" * 100)

    for result in transfer_results:

        print(
            f"{result['dataset_size']:>12,}"
            f"{result['cpu_median_ms']:>12.6f}"
            f"{result['gpu_compute_ms']:>12.6f}"
            f"{result['host_to_device_ms']:>12.6f}"
            f"{result['device_to_host_ms']:>12.6f}"
            f"{result['gpu_end_to_end_ms']:>12.6f}"
            f"{result['end_to_end_speedup']:>13.4f}x"
            f"{result['winner']:>10}"
        )

    # ========================================================
    # BEST END-TO-END PERFORMANCE
    # ========================================================

    if transfer_results:

        best_result = max(
            transfer_results,
            key=lambda result: result["end_to_end_speedup"]
        )

        print("\nBEST END-TO-END PERFORMANCE")
        print("-" * 60)

        print(
            "Dataset Size:",
            f"{best_result['dataset_size']:,}"
        )

        print(
            "Compute Speedup:",
            f"{best_result['compute_speedup']:.4f}x"
        )

        print(
            "End-to-End Speedup:",
            f"{best_result['end_to_end_speedup']:.4f}x"
        )

        print("Winner:", best_result["winner"])

    # ========================================================
    # FINAL MEMORY VALIDATION
    # ========================================================

    print("\nFINAL MEMORY VALIDATION")
    print("-" * 60)

    print("Pool Used Bytes:", memory_pool.used_bytes())
    print("Pool Total Bytes:", memory_pool.total_bytes())

    assert memory_pool.used_bytes() == 0
    assert memory_pool.total_bytes() == 0

    free_memory, total_memory = (
        cp.cuda.runtime.memGetInfo()
    )

    print(
        f"Total GPU Used Memory: "
        f"{(total_memory - free_memory) / MIB:.2f} MiB"
    )

    print(
        f"Completed Benchmarks: "
        f"{len(transfer_results)}/{len(DATASET_SIZES)}"
    )

    print("\n" + "=" * 80)

    if len(transfer_results) == len(DATASET_SIZES):
        print("STEP 3.4: PASSED")
    else:
        print("STEP 3.4: PARTIALLY COMPLETED")

    print("=" * 80)

    return transfer_results


if __name__ == "__main__":

    transfer_results = benchmark_transfer_overhead()


# ============================================================
# STEP 3.5 - BENCHMARK EXPORT AND PERFORMANCE ANALYSIS
# ============================================================

import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CSV EXPORT UTILITY
# ============================================================

def export_benchmark_csv(filename, records):

    if not records:
        raise ValueError(
            f"No benchmark records available for {filename}"
        )

    output_path = RESULTS_DIR / filename

    fieldnames = list(records[0].keys())

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(records)

    print(f"Exported: {output_path}")
    print(f"Records : {len(records)}")

    return output_path


# ============================================================
# CSV VALIDATION UTILITY
# ============================================================

def validate_benchmark_csv(file_path, expected_rows):

    with file_path.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        records = list(csv.DictReader(file))

    actual_rows = len(records)

    if actual_rows != expected_rows:

        raise AssertionError(
            f"Expected {expected_rows} rows, "
            f"found {actual_rows} in {file_path.name}"
        )

    print(
        f"CSV Validation: PASSED "
        f"({file_path.name}, {actual_rows} rows)"
    )


# ============================================================
# BENCHMARK RESULT VALIDATION
# ============================================================

def validate_speedup_records(
    records,
    cpu_key,
    gpu_key,
    speedup_key
):

    for record in records:

        cpu_time = record[cpu_key]
        gpu_time = record[gpu_key]

        if not np.isfinite(cpu_time) or cpu_time <= 0:
            raise ValueError("Invalid CPU timing.")

        if not np.isfinite(gpu_time) or gpu_time <= 0:
            raise ValueError("Invalid GPU timing.")

        expected_speedup = cpu_time / gpu_time

        np.testing.assert_allclose(
            expected_speedup,
            record[speedup_key],
            rtol=1e-9,
            atol=1e-12
        )

    print(
        f"Speedup Validation: PASSED "
        f"({len(records)} records)"
    )


# ============================================================
# PERFORMANCE SUMMARY
# ============================================================

def build_benchmark_summary(
    elementwise_results,
    scalability_results,
    transfer_results
):

    if not all([
        elementwise_results,
        scalability_results,
        transfer_results
    ]):
        raise ValueError(
            "Benchmark results are incomplete."
        )

    best_elementwise = max(
        elementwise_results,
        key=lambda row: row["speedup"]
    )

    best_scalability = max(
        scalability_results,
        key=lambda row: row["speedup"]
    )

    best_end_to_end = max(
        transfer_results,
        key=lambda row: row["end_to_end_speedup"]
    )

    summary = []

    def add_metric(metric, value, unit, context):

        summary.append({
            "metric": metric,
            "value": value,
            "unit": unit,
            "context": context
        })

    # Environment information
    properties = cp.cuda.runtime.getDeviceProperties(0)

    add_metric(
        "gpu_name",
        properties["name"].decode("utf-8"),
        "text",
        "Hardware used for benchmarking"
    )

    add_metric(
        "compute_capability",
        cp.cuda.Device(0).compute_capability,
        "text",
        "GPU architecture capability"
    )

    add_metric(
        "cuda_runtime",
        cp.cuda.runtime.runtimeGetVersion(),
        "version_code",
        "CUDA runtime used by CuPy"
    )

    add_metric(
        "numpy_version",
        np.__version__,
        "version",
        "CPU numerical computing backend"
    )

    add_metric(
        "cupy_version",
        cp.__version__,
        "version",
        "GPU numerical computing backend"
    )

    add_metric(
        "warmup_runs",
        WARMUP_RUNS,
        "runs",
        "Excluded from measured timings"
    )

    add_metric(
        "measured_runs",
        BENCHMARK_RUNS,
        "runs",
        "Median used for speedup calculation"
    )

    # Best element-wise result
    add_metric(
        "best_elementwise_speedup",
        best_elementwise["speedup"],
        "x",
        best_elementwise["operation"]
    )

    # Best scalability result
    add_metric(
        "best_compute_speedup",
        best_scalability["speedup"],
        "x",
        best_scalability["operation"]
    )

    add_metric(
        "best_compute_dataset_size",
        best_scalability["dataset_size"],
        "elements",
        best_scalability["operation"]
    )

    # Best end-to-end result
    add_metric(
        "best_end_to_end_speedup",
        best_end_to_end["end_to_end_speedup"],
        "x",
        best_end_to_end["operation"]
    )

    add_metric(
        "best_end_to_end_dataset_size",
        best_end_to_end["dataset_size"],
        "elements",
        best_end_to_end["operation"]
    )

    cpu_ms = best_end_to_end["cpu_median_ms"]

    gpu_ms = best_end_to_end[
        "gpu_end_to_end_ms"
    ]

    latency_reduction = (
        (cpu_ms - gpu_ms) / cpu_ms
    ) * 100

    add_metric(
        "best_end_to_end_latency_reduction",
        latency_reduction,
        "percent",
        "Compared with CPU execution"
    )

    # Estimated transfer share
    transfer_share = (
        best_end_to_end["estimated_transfer_ms"]
        / gpu_ms
    ) * 100

    add_metric(
        "estimated_transfer_share",
        transfer_share,
        "percent",
        "Separate transfer medians divided by E2E median"
    )

    # Crossover analysis
    for operation_name in sorted({
        row["operation"]
        for row in scalability_results
    }):

        gpu_wins = [
            row
            for row in scalability_results
            if row["operation"] == operation_name
            and row["speedup"] > 1
        ]

        first_win = (
            min(
                row["dataset_size"]
                for row in gpu_wins
            )
            if gpu_wins else "Not observed"
        )

        add_metric(
            "first_observed_compute_gpu_win",
            first_win,
            "elements",
            operation_name
        )

    e2e_gpu_wins = [
        row
        for row in transfer_results
        if row["end_to_end_speedup"] > 1
    ]

    first_e2e_win = (
        min(
            row["dataset_size"]
            for row in e2e_gpu_wins
        )
        if e2e_gpu_wins else "Not observed"
    )

    add_metric(
        "first_observed_end_to_end_gpu_win",
        first_e2e_win,
        "elements",
        "Mathematical transformation"
    )

    # Memory statistics
    memory_records = (
        scalability_results + transfer_results
    )

    highest_observed_memory = max(
        row["gpu_memory_mib"]
        for row in memory_records
    )

    add_metric(
        "highest_observed_gpu_memory",
        highest_observed_memory,
        "MiB",
        "Highest sampled memory, not true peak"
    )

    add_metric(
        "memory_pool_limit",
        MEMORY_LIMIT / MIB,
        "MiB",
        "CuPy default memory pool limit"
    )

    add_metric(
        "total_benchmark_records",
        len(elementwise_results)
        + len(scalability_results)
        + len(transfer_results),
        "records",
        "Steps 3.2, 3.3 and 3.4"
    )

    return summary


# ============================================================
# FINAL BENCHMARK EXPORT
# ============================================================

def finalize_benchmark_results(
    elementwise_results,
    scalability_results,
    transfer_results
):

    print("\n" + "=" * 80)
    print("STEP 3.5 - BENCHMARK EXPORT AND ANALYSIS")
    print("=" * 80)

    # Validate calculations
    print("\nRESULT VALIDATION")
    print("-" * 60)

    validate_speedup_records(
        elementwise_results,
        "cpu_median_ms",
        "gpu_median_ms",
        "speedup"
    )

    validate_speedup_records(
        scalability_results,
        "cpu_median_ms",
        "gpu_median_ms",
        "speedup"
    )

    validate_speedup_records(
        transfer_results,
        "cpu_median_ms",
        "gpu_compute_ms",
        "compute_speedup"
    )

    validate_speedup_records(
        transfer_results,
        "cpu_median_ms",
        "gpu_end_to_end_ms",
        "end_to_end_speedup"
    )

    # Generate summary
    summary = build_benchmark_summary(
        elementwise_results,
        scalability_results,
        transfer_results
    )

    # Export all result datasets
    print("\nCSV EXPORT")
    print("-" * 60)

    exports = {
        "elementwise_benchmark.csv":
            elementwise_results,

        "scalability_benchmark.csv":
            scalability_results,

        "transfer_benchmark.csv":
            transfer_results,

        "benchmark_summary.csv":
            summary
    }

    for filename, records in exports.items():

        file_path = export_benchmark_csv(
            filename,
            records
        )

        validate_benchmark_csv(
            file_path,
            len(records)
        )

    # Display consolidated findings
    print("\n" + "=" * 80)
    print("FINAL PERFORMANCE SUMMARY")
    print("=" * 80)

    for record in summary:

        value = record["value"]

        if isinstance(value, float):
            value = f"{value:.4f}"

        print(
            f"{record['metric']:<42}"
            f"{str(value):>14} "
            f"{record['unit']}"
        )

        print(f"  Context: {record['context']}")

    # Verify expected benchmark counts
    print("\nBENCHMARK COVERAGE")
    print("-" * 60)

    print(
        "Element-wise Benchmarks:",
        f"{len(elementwise_results)}/5"
    )

    print(
        "Scalability Benchmarks:",
        f"{len(scalability_results)}/14"
    )

    print(
        "Transfer Benchmarks:",
        f"{len(transfer_results)}/4"
    )

    total_records = (
        len(elementwise_results)
        + len(scalability_results)
        + len(transfer_results)
    )

    print(f"Total Benchmarks: {total_records}/23")

    assert len(elementwise_results) == 5
    assert len(scalability_results) == 14
    assert len(transfer_results) == 4

    # Final GPU cleanup
    cp.cuda.Device(0).synchronize()

    memory_pool.free_all_blocks()

    print("\nFINAL MEMORY VALIDATION")
    print("-" * 60)

    print(
        "Pool Used Bytes:",
        memory_pool.used_bytes()
    )

    print(
        "Pool Total Bytes:",
        memory_pool.total_bytes()
    )

    assert memory_pool.used_bytes() == 0
    assert memory_pool.total_bytes() == 0

    free_memory, total_memory = (
        cp.cuda.runtime.memGetInfo()
    )

    used_memory_mib = (
        total_memory - free_memory
    ) / MIB

    print(
        f"Total GPU Used Memory: "
        f"{used_memory_mib:.2f} MiB"
    )

    print("\n" + "=" * 80)
    print("STEP 3.5: PASSED")
    print("STEP 3 - CPU VS GPU BENCHMARKING: COMPLETED")
    print("=" * 80)


if __name__ == "__main__":

    finalize_benchmark_results(
        elementwise_results,
        scalability_results,
        transfer_results
    )
