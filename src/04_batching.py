
import numpy as np
import cupy as cp


# ============================================================
# CONFIGURATION
# ============================================================

MIB = 1024 ** 2

MEMORY_POOL_LIMIT = 512 * MIB
GPU_MEMORY_TARGET = 1024 * MIB
SAFETY_RESERVE = 64 * MIB

memory_pool = cp.get_default_memory_pool()
memory_pool.set_limit(size=MEMORY_POOL_LIMIT)


# ============================================================
# GPU MEMORY SNAPSHOT
# ============================================================

def get_memory_snapshot():

    free_bytes, total_bytes = (
        cp.cuda.runtime.memGetInfo()
    )

    pool_used = memory_pool.used_bytes()
    pool_total = memory_pool.total_bytes()

    return {
        "total_bytes": total_bytes,
        "free_bytes": free_bytes,
        "used_bytes": total_bytes - free_bytes,
        "pool_used_bytes": pool_used,
        "pool_total_bytes": pool_total,
        "pool_cached_bytes": pool_total - pool_used,
        "pool_limit_bytes": memory_pool.get_limit()
    }


# ============================================================
# MEMORY DISPLAY
# ============================================================

def print_memory_snapshot(label):

    snapshot = get_memory_snapshot()

    print(f"\n{label}")
    print("-" * 60)

    print(
        f"Total GPU Memory : "
        f"{snapshot['total_bytes'] / MIB:.2f} MiB"
    )

    print(
        f"Used GPU Memory  : "
        f"{snapshot['used_bytes'] / MIB:.2f} MiB"
    )

    print(
        f"Free GPU Memory  : "
        f"{snapshot['free_bytes'] / MIB:.2f} MiB"
    )

    print(
        f"Pool Active      : "
        f"{snapshot['pool_used_bytes'] / MIB:.4f} MiB"
    )

    print(
        f"Pool Cached      : "
        f"{snapshot['pool_cached_bytes'] / MIB:.4f} MiB"
    )

    print(
        f"Pool Total       : "
        f"{snapshot['pool_total_bytes'] / MIB:.4f} MiB"
    )

    print(
        f"Pool Limit       : "
        f"{snapshot['pool_limit_bytes'] / MIB:.2f} MiB"
    )

    utilization = (
        snapshot["used_bytes"]
        / snapshot["total_bytes"]
    ) * 100

    print(f"GPU Utilization (Memory): {utilization:.2f}%")

    return snapshot


# ============================================================
# WORKLOAD MEMORY ESTIMATION
# ============================================================

def estimate_working_memory(
    num_elements,
    dtype=np.float32,
    arrays_required=8
):

    if num_elements <= 0:
        raise ValueError(
            "Number of elements must be positive."
        )

    if arrays_required <= 0:
        raise ValueError(
            "Number of arrays must be positive."
        )

    bytes_per_element = np.dtype(dtype).itemsize

    return (
        num_elements
        * bytes_per_element
        * arrays_required
    )


# ============================================================
# AVAILABLE WORKING MEMORY
# ============================================================

def get_safe_memory_budget():

    snapshot = get_memory_snapshot()

    # Remaining physical GPU memory
    physical_budget = max(
        0,
        snapshot["free_bytes"] - SAFETY_RESERVE
    )

    # Remaining memory pool capacity
    pool_budget = max(
        0,
        snapshot["pool_limit_bytes"]
        - snapshot["pool_total_bytes"]
    )

    # Remaining capacity within project target
    target_budget = max(
        0,
        GPU_MEMORY_TARGET
        - snapshot["used_bytes"]
        - SAFETY_RESERVE
    )

    # Use the most restrictive limit
    safe_budget = min(
        physical_budget,
        pool_budget,
        target_budget
    )

    return {
        "physical_budget": physical_budget,
        "pool_budget": pool_budget,
        "target_budget": target_budget,
        "safe_budget": safe_budget
    }


# ============================================================
# SAFE ALLOCATION CHECK
# ============================================================

def can_allocate_safely(required_bytes):

    if required_bytes < 0:
        raise ValueError(
            "Required memory cannot be negative."
        )

    budget = get_safe_memory_budget()

    return required_bytes <= budget["safe_budget"]


# ============================================================
# MAXIMUM ESTIMATED BATCH SIZE
# ============================================================

def estimate_max_batch_size(
    dtype=np.float32,
    arrays_required=8
):

    if arrays_required <= 0:
        raise ValueError(
            "Number of arrays must be positive."
        )

    budget = get_safe_memory_budget()

    bytes_per_record = (
        np.dtype(dtype).itemsize
        * arrays_required
    )

    return (
        budget["safe_budget"]
        // bytes_per_record
    )


# ============================================================
# VALIDATION
# ============================================================

def main():

    print("=" * 70)
    print("STEP 4.1 - GPU MEMORY MONITORING UTILITIES")
    print("=" * 70)

    print(
        f"GPU Memory Target : "
        f"{GPU_MEMORY_TARGET / MIB:.0f} MiB"
    )

    print(
        f"Memory Pool Limit : "
        f"{MEMORY_POOL_LIMIT / MIB:.0f} MiB"
    )

    print(
        f"Safety Reserve    : "
        f"{SAFETY_RESERVE / MIB:.0f} MiB"
    )

    device = cp.cuda.Device(0)
    device.synchronize()

    print_memory_snapshot(
        "INITIAL GPU MEMORY"
    )

    # ========================================================
    # TEST 1 - AVAILABLE MEMORY BUDGET
    # ========================================================

    budget = get_safe_memory_budget()

    print("\nSAFE MEMORY BUDGET")
    print("-" * 60)

    for name, value in budget.items():

        print(
            f"{name:<22}: "
            f"{value / MIB:.2f} MiB"
        )

    assert budget["safe_budget"] >= 0

    print("Budget Validation: PASSED")

    # ========================================================
    # TEST 2 - WORKLOAD ESTIMATION
    # ========================================================

    print("\nWORKLOAD MEMORY ESTIMATION")
    print("-" * 60)

    test_sizes = [
        10_000,
        100_000,
        1_000_000,
        5_000_000,
        10_000_000,
        50_000_000
    ]

    for size in test_sizes:

        required_memory = estimate_working_memory(
            size,
            dtype=np.float32,
            arrays_required=8
        )

        safe = can_allocate_safely(
            required_memory
        )

        status = (
            "WITHIN ESTIMATE"
            if safe
            else "EXCEEDS BUDGET"
        )

        print(
            f"{size:>12,} elements | "
            f"{required_memory / MIB:>10.2f} MiB | "
            f"{status}"
        )

    # ========================================================
    # TEST 3 - ALLOCATION GUARD
    # ========================================================

    small_request = estimate_working_memory(
        100_000
    )

    oversized_request = 2 * 1024 * MIB

    assert can_allocate_safely(
        small_request
    ), "Insufficient safe budget for small test."

    assert not can_allocate_safely(
        oversized_request
    )

    print("\nAllocation Guard Validation: PASSED")

    # ========================================================
    # TEST 4 - MAXIMUM ESTIMATED BATCH SIZE
    # ========================================================

    max_batch_size = estimate_max_batch_size(
        dtype=np.float32,
        arrays_required=8
    )

    print("\nBATCH SIZE ESTIMATION")
    print("-" * 60)

    print(
        f"Estimated Maximum Batch Size: "
        f"{max_batch_size:,} elements"
    )

    # Apply additional conservative cap
    recommended_batch_size = min(
        max_batch_size,
        1_000_000
    )

    print(
        f"Initial Recommended Batch Size: "
        f"{recommended_batch_size:,} elements"
    )

    # ========================================================
    # TEST 5 - SMALL REAL GPU ALLOCATION
    # ========================================================

    gpu_array = None

    try:

        print("\nSMALL GPU ALLOCATION TEST")
        print("-" * 60)

        gpu_array = cp.ones(
            100_000,
            dtype=cp.float32
        )

        device.synchronize()

        print(
            f"Array Elements: {gpu_array.size:,}"
        )

        print(
            f"Array Logical Memory: "
            f"{gpu_array.nbytes / MIB:.4f} MiB"
        )

        print_memory_snapshot(
            "MEMORY AFTER ALLOCATION"
        )

        print("Allocation Test: PASSED")

    except cp.cuda.memory.OutOfMemoryError as error:

        print("\nGPU OUT OF MEMORY:", error)
        raise

    finally:

        gpu_array = None

        device.synchronize()
        memory_pool.free_all_blocks()

    final_snapshot = print_memory_snapshot(
        "MEMORY AFTER CLEANUP"
    )

    assert final_snapshot["pool_used_bytes"] == 0
    assert final_snapshot["pool_total_bytes"] == 0

    assert (
        final_snapshot["used_bytes"]
        <= GPU_MEMORY_TARGET
    ), "GPU memory target exceeded."

    print("\nMemory Cleanup Validation: PASSED")
    print("GPU Memory Safety Check: PASSED")

    print("\n" + "=" * 70)
    print("STEP 4.1: PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()

# ============================================================
# STEP 4.2 - MEMORY-EFFICIENT GPU BATCH PROCESSING
# ============================================================

import time
import math


# ============================================================
# SHARED TRANSFORMATION LOGIC
# ============================================================

def transform_data(a, b, xp):

    return (
        xp.sin(a)
        + xp.cos(b)
        + xp.sqrt(a)
    )


# ============================================================
# PROCESS A SINGLE GPU BATCH
# ============================================================

def process_gpu_batch(cpu_a_batch, cpu_b_batch):

    if cpu_a_batch.shape != cpu_b_batch.shape:
        raise ValueError("Input batch shapes must match.")

    required_memory = estimate_working_memory(
        len(cpu_a_batch),
        dtype=np.float32,
        arrays_required=8
    )

    if not can_allocate_safely(required_memory):
        raise MemoryError(
            "Batch exceeds estimated safe GPU memory budget."
        )

    gpu_a = None
    gpu_b = None
    gpu_output = None

    device = cp.cuda.Device(0)

    try:

        # CPU -> GPU
        gpu_a = cp.asarray(cpu_a_batch)
        gpu_b = cp.asarray(cpu_b_batch)

        # GPU computation
        gpu_output = transform_data(
            gpu_a,
            gpu_b,
            cp
        )

        device.synchronize()

        # GPU -> CPU
        cpu_output = cp.asnumpy(gpu_output)

        # Capture memory before releasing arrays
        snapshot = get_memory_snapshot()

        return cpu_output, snapshot

    finally:

        # Release GPU references
        gpu_a = None
        gpu_b = None
        gpu_output = None

        device.synchronize()

        # Release unused cached allocations
        memory_pool.free_all_blocks()


# ============================================================
# BATCH PROCESSING PIPELINE
# ============================================================

def process_in_batches(cpu_a, cpu_b, batch_size):

    if cpu_a.ndim != 1 or cpu_b.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if cpu_a.shape != cpu_b.shape:
        raise ValueError("Input arrays must have equal shapes.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if cpu_a.size == 0:
        raise ValueError("Input dataset cannot be empty.")

    if cpu_a.dtype != np.float32 or cpu_b.dtype != np.float32:
        raise ValueError("Inputs must use float32.")

    total_elements = cpu_a.size

    total_batches = math.ceil(
        total_elements / batch_size
    )

    # Allocate final result on CPU, not GPU
    output = np.empty(
        total_elements,
        dtype=np.float32
    )

    batch_records = []

    print("\nBATCH PROCESSING")
    print("-" * 80)

    print(f"Total Elements : {total_elements:,}")
    print(f"Batch Size     : {batch_size:,}")
    print(f"Total Batches  : {total_batches}")

    pipeline_start = time.perf_counter()

    for batch_number, start_index in enumerate(
        range(0, total_elements, batch_size),
        start=1
    ):

        end_index = min(
            start_index + batch_size,
            total_elements
        )

        current_size = end_index - start_index

        # Slice the CPU input arrays
        cpu_a_batch = cpu_a[start_index:end_index]
        cpu_b_batch = cpu_b[start_index:end_index]

        start_time = time.perf_counter()

        # Process only the current batch on GPU
        batch_output, snapshot = process_gpu_batch(
            cpu_a_batch,
            cpu_b_batch
        )

        # Write result into its original position
        output[start_index:end_index] = batch_output

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        used_memory_mib = (
            snapshot["used_bytes"] / MIB
        )

        pool_memory_mib = (
            snapshot["pool_total_bytes"] / MIB
        )

        batch_records.append({
            "batch_number": batch_number,
            "start_index": start_index,
            "end_index": end_index,
            "elements": current_size,
            "elapsed_ms": elapsed_ms,
            "gpu_memory_mib": used_memory_mib,
            "pool_memory_mib": pool_memory_mib
        })

        print(
            f"Batch {batch_number:>2}/{total_batches} | "
            f"Elements: {current_size:>10,} | "
            f"Time: {elapsed_ms:>10.4f} ms | "
            f"VRAM: {used_memory_mib:>8.2f} MiB"
        )

        del batch_output

        if snapshot["used_bytes"] > GPU_MEMORY_TARGET:

            raise MemoryError(
                "GPU memory safety target exceeded."
            )

    pipeline_elapsed_ms = (
        time.perf_counter() - pipeline_start
    ) * 1000

    return output, batch_records, pipeline_elapsed_ms


# ============================================================
# PIPELINE VALIDATION
# ============================================================

def run_batch_processing_test():

    print("\n" + "=" * 80)
    print("STEP 4.2 - MEMORY-EFFICIENT BATCH PROCESSING")
    print("=" * 80)

    TOTAL_ELEMENTS = 10_000_000
    REQUESTED_BATCH_SIZE = 1_000_000

    rng = np.random.default_rng(seed=42)

    # Generate float32 data directly on CPU
    cpu_a = rng.random(
        TOTAL_ELEMENTS,
        dtype=np.float32
    )

    cpu_b = rng.random(
        TOTAL_ELEMENTS,
        dtype=np.float32
    )

    cpu_a *= np.float32(99)
    cpu_a += np.float32(1)

    cpu_b *= np.float32(99)
    cpu_b += np.float32(1)

    # Warm up GPU kernels using a tiny input
    warmup_output, _ = process_gpu_batch(
        cpu_a[:1000],
        cpu_b[:1000]
    )

    del warmup_output

    print("GPU Warm-up: COMPLETED")

    max_safe_batch_size = estimate_max_batch_size(
        dtype=np.float32,
        arrays_required=8
    )

    batch_size = min(
        REQUESTED_BATCH_SIZE,
        max_safe_batch_size
    )

    if batch_size <= 0:
        raise MemoryError("No safe GPU batch size available.")

    print("\nPIPELINE CONFIGURATION")
    print("-" * 60)

    print(f"Dataset Size : {TOTAL_ELEMENTS:,}")
    print(f"Batch Size   : {batch_size:,}")

    print(
        f"Input RAM    : "
        f"{(cpu_a.nbytes + cpu_b.nbytes) / MIB:.2f} MiB"
    )

    print(
        f"Estimated GPU Working Memory per Batch: "
        f"{estimate_working_memory(batch_size) / MIB:.2f} MiB"
    )

    # ========================================================
    # CPU REFERENCE EXECUTION
    # ========================================================

    cpu_start = time.perf_counter()

    cpu_result = transform_data(
        cpu_a,
        cpu_b,
        np
    )

    cpu_elapsed_ms = (
        time.perf_counter() - cpu_start
    ) * 1000

    print(
        f"\nCPU Reference Time: "
        f"{cpu_elapsed_ms:.4f} ms"
    )

    # ========================================================
    # GPU BATCH EXECUTION
    # ========================================================

    try:

        gpu_result, batch_records, gpu_elapsed_ms = (
            process_in_batches(
                cpu_a,
                cpu_b,
                batch_size
            )
        )

    except cp.cuda.memory.OutOfMemoryError as error:

        print("\nGPU OUT OF MEMORY:", error)
        print("Batch pipeline stopped safely.")

        raise

    # ========================================================
    # CORRECTNESS VALIDATION
    # ========================================================

    print("\nCORRECTNESS VALIDATION")
    print("-" * 60)

    assert cpu_result.shape == gpu_result.shape

    np.testing.assert_allclose(
        cpu_result,
        gpu_result,
        rtol=1e-5,
        atol=1e-5
    )

    processed_elements = sum(
        record["elements"]
        for record in batch_records
    )

    assert processed_elements == TOTAL_ELEMENTS

    expected_batches = math.ceil(
        TOTAL_ELEMENTS / batch_size
    )

    assert len(batch_records) == expected_batches

    print("Output Shape Validation: PASSED")
    print("CPU/GPU Result Validation: PASSED")
    print("Record Count Validation: PASSED")
    print("Batch Count Validation: PASSED")

    # ========================================================
    # PIPELINE PERFORMANCE SUMMARY
    # ========================================================

    speedup = cpu_elapsed_ms / gpu_elapsed_ms

    highest_sampled_memory = max(
        record["gpu_memory_mib"]
        for record in batch_records
    )

    highest_pool_memory = max(
        record["pool_memory_mib"]
        for record in batch_records
    )

    throughput = (
        TOTAL_ELEMENTS
        / (gpu_elapsed_ms / 1000)
    )

    print("\nPIPELINE PERFORMANCE SUMMARY")
    print("-" * 70)

    print(f"Total Elements       : {TOTAL_ELEMENTS:,}")
    print(f"Processed Elements   : {processed_elements:,}")
    print(f"Completed Batches    : {len(batch_records)}")
    print(f"CPU Execution Time   : {cpu_elapsed_ms:.4f} ms")
    print(f"GPU Pipeline Time    : {gpu_elapsed_ms:.4f} ms")
    print(f"GPU Pipeline Speedup : {speedup:.4f}x")
    print(f"GPU Throughput       : {throughput:,.0f} elements/sec")

    print(
        f"Highest Sampled VRAM : "
        f"{highest_sampled_memory:.2f} MiB"
    )

    print(
        f"Highest Pool Memory  : "
        f"{highest_pool_memory:.2f} MiB"
    )

    if speedup > 1:
        print("Performance Winner: GPU")
    elif speedup < 1:
        print("Performance Winner: CPU")
    else:
        print("Performance Winner: Equal")

    # ========================================================
    # FINAL MEMORY VALIDATION
    # ========================================================

    del gpu_result
    del cpu_result
    del cpu_a
    del cpu_b

    memory_pool.free_all_blocks()

    final_snapshot = print_memory_snapshot(
        "FINAL MEMORY VALIDATION"
    )

    assert final_snapshot["pool_used_bytes"] == 0
    assert final_snapshot["pool_total_bytes"] == 0

    assert (
        highest_sampled_memory
        <= GPU_MEMORY_TARGET / MIB
    )

    assert (
        final_snapshot["used_bytes"]
        <= GPU_MEMORY_TARGET
    )

    print("\nMemory Cleanup Validation: PASSED")
    print("GPU Memory Safety Check: PASSED")

    print("\n" + "=" * 80)
    print("STEP 4.2: PASSED")
    print("=" * 80)

    return batch_records


if __name__ == "__main__":

    batch_processing_results = run_batch_processing_test()


# ============================================================
# STEP 4.3 - ADAPTIVE BATCH SIZING AND OOM RECOVERY
# ============================================================

class SimulatedOutOfMemoryError(MemoryError):
    """Controlled exception for testing recovery."""
    pass


# ============================================================
# ADAPTIVE BATCH PROCESSING
# ============================================================

def process_adaptive_batches(
    cpu_a,
    cpu_b,
    initial_batch_size=1_000_000,
    min_batch_size=10_000,
    max_retries=8,
    simulated_limit=None
):

    if cpu_a.shape != cpu_b.shape:
        raise ValueError("Input shapes must match.")

    if cpu_a.ndim != 1 or cpu_b.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if cpu_a.dtype != np.float32 or cpu_b.dtype != np.float32:
        raise ValueError("Inputs must use float32.")

    if cpu_a.size == 0:
        raise ValueError("Dataset cannot be empty.")

    if min_batch_size <= 0:
        raise ValueError("Minimum batch size must be positive.")

    if initial_batch_size < min_batch_size:
        raise ValueError("Invalid initial batch size.")

    if max_retries < 0:
        raise ValueError("Maximum retries cannot be negative.")

    if simulated_limit is not None and simulated_limit <= 0:
        raise ValueError("Invalid simulated limit.")

    total_elements = cpu_a.size

    output = np.empty(
        total_elements,
        dtype=np.float32
    )

    current_batch_size = initial_batch_size
    offset = 0
    batch_number = 0
    total_retries = 0

    batch_records = []
    recovery_records = []

    pipeline_start = time.perf_counter()

    while offset < total_elements:

        retries = 0

        while True:

            remaining = total_elements - offset

            actual_batch_size = min(
                current_batch_size,
                remaining
            )

            end_index = offset + actual_batch_size

            required_memory = estimate_working_memory(
                actual_batch_size
            )

            batch_start = time.perf_counter()

            failure_reason = None

            try:

                # Reject unsafe estimated allocations
                if not can_allocate_safely(required_memory):
                    raise MemoryError(
                        "Estimated GPU budget exceeded."
                    )

                # Controlled OOM simulation
                if (
                    simulated_limit is not None
                    and actual_batch_size > simulated_limit
                ):

                    raise SimulatedOutOfMemoryError(
                        "Simulated allocation failure."
                    )

                # Execute current GPU batch
                batch_output, snapshot = process_gpu_batch(
                    cpu_a[offset:end_index],
                    cpu_b[offset:end_index]
                )

            except (
                cp.cuda.memory.OutOfMemoryError,
                MemoryError
            ) as error:

                failure_reason = str(error)

            # Handle recovery outside the exception block
            if failure_reason is not None:

                memory_pool.free_all_blocks()

                retries += 1
                total_retries += 1

                if (
                    actual_batch_size <= min_batch_size
                    or retries > max_retries
                ):

                    raise MemoryError(
                        "Cannot recover within retry limits: "
                        + failure_reason
                    )

                new_batch_size = max(
                    min_batch_size,
                    actual_batch_size // 2
                )

                recovery_records.append({
                    "offset": offset,
                    "previous_batch_size": actual_batch_size,
                    "new_batch_size": new_batch_size,
                    "retry_number": retries,
                    "reason": failure_reason
                })

                print(
                    f"RECOVERY | Offset: {offset:,} | "
                    f"Batch: {actual_batch_size:,} "
                    f"-> {new_batch_size:,}"
                )

                print(f"Reason: {failure_reason}")

                current_batch_size = new_batch_size

                # Retry without advancing offset
                continue

            # Validate memory before committing output
            if snapshot["used_bytes"] > GPU_MEMORY_TARGET:

                raise MemoryError(
                    "GPU memory safety target exceeded."
                )

            # Commit successful output
            output[offset:end_index] = batch_output

            elapsed_ms = (
                time.perf_counter() - batch_start
            ) * 1000

            batch_number += 1

            batch_records.append({
                "batch_number": batch_number,
                "start_index": offset,
                "end_index": end_index,
                "elements": actual_batch_size,
                "retries": retries,
                "elapsed_ms": elapsed_ms,
                "gpu_memory_mib":
                    snapshot["used_bytes"] / MIB,
                "pool_memory_mib":
                    snapshot["pool_total_bytes"] / MIB
            })

            print(
                f"SUCCESS | Batch {batch_number:>2} | "
                f"Elements: {actual_batch_size:>10,} | "
                f"Offset: {offset:>10,} | "
                f"Retries: {retries} | "
                f"VRAM: {snapshot['used_bytes'] / MIB:.2f} MiB"
            )

            # Advance only after successful computation
            offset = end_index

            del batch_output

            break

    elapsed_ms = (
        time.perf_counter() - pipeline_start
    ) * 1000

    return {
        "output": output,
        "batch_records": batch_records,
        "recovery_records": recovery_records,
        "total_retries": total_retries,
        "final_batch_size": current_batch_size,
        "elapsed_ms": elapsed_ms
    }


# ============================================================
# BATCH CONTINUITY VALIDATION
# ============================================================

def validate_batch_continuity(records, total_elements):

    expected_offset = 0

    for record in records:

        assert record["start_index"] == expected_offset, \
            "Missing or overlapping batch detected."

        assert (
            record["end_index"] - record["start_index"]
            == record["elements"]
        ), "Invalid batch boundaries."

        assert record["elements"] > 0

        expected_offset = record["end_index"]

    assert expected_offset == total_elements, \
        "Dataset was not completely processed."

    print("Batch Continuity Validation: PASSED")


# ============================================================
# ADAPTIVE PROCESSING VALIDATION
# ============================================================

def run_adaptive_batch_test():

    print("\n" + "=" * 80)
    print("STEP 4.3 - ADAPTIVE BATCH SIZING AND OOM RECOVERY")
    print("=" * 80)

    TOTAL_ELEMENTS = 2_000_000
    INITIAL_BATCH_SIZE = 1_000_000
    SIMULATED_LIMIT = 250_000

    rng = np.random.default_rng(seed=42)

    cpu_a = rng.random(
        TOTAL_ELEMENTS,
        dtype=np.float32
    ) * np.float32(99) + np.float32(1)

    cpu_b = rng.random(
        TOTAL_ELEMENTS,
        dtype=np.float32
    ) * np.float32(99) + np.float32(1)

    cpu_reference = transform_data(
        cpu_a,
        cpu_b,
        np
    )

    # ========================================================
    # TEST 1 - NORMAL EXECUTION
    # ========================================================

    print("\nTEST 1 - NORMAL EXECUTION")
    print("-" * 70)

    normal_result = process_adaptive_batches(
        cpu_a,
        cpu_b,
        initial_batch_size=INITIAL_BATCH_SIZE
    )

    np.testing.assert_allclose(
        cpu_reference,
        normal_result["output"],
        rtol=1e-5,
        atol=1e-5
    )

    validate_batch_continuity(
        normal_result["batch_records"],
        TOTAL_ELEMENTS
    )

    assert normal_result["total_retries"] == 0

    print("Normal Execution Validation: PASSED")

    # ========================================================
    # TEST 2 - SIMULATED OOM RECOVERY
    # ========================================================

    print("\nTEST 2 - SIMULATED OOM RECOVERY")
    print("-" * 70)

    print(f"Initial Batch Size: {INITIAL_BATCH_SIZE:,}")
    print(f"Simulated Limit: {SIMULATED_LIMIT:,}")

    recovery_result = process_adaptive_batches(
        cpu_a,
        cpu_b,
        initial_batch_size=INITIAL_BATCH_SIZE,
        simulated_limit=SIMULATED_LIMIT
    )

    # ========================================================
    # TEST 3 - RESULT CORRECTNESS
    # ========================================================

    print("\nTEST 3 - RECOVERY CORRECTNESS")
    print("-" * 70)

    np.testing.assert_allclose(
        cpu_reference,
        recovery_result["output"],
        rtol=1e-5,
        atol=1e-5
    )

    np.testing.assert_allclose(
        normal_result["output"],
        recovery_result["output"],
        rtol=1e-5,
        atol=1e-5
    )

    validate_batch_continuity(
        recovery_result["batch_records"],
        TOTAL_ELEMENTS
    )

    assert recovery_result["total_retries"] == 2

    assert (
        recovery_result["final_batch_size"]
        == SIMULATED_LIMIT
    )

    assert sum(
        record["elements"]
        for record in recovery_result["batch_records"]
    ) == TOTAL_ELEMENTS

    print("CPU/GPU Correctness: PASSED")
    print("Normal/Recovered Output Comparison: PASSED")
    print("Retry Count Validation: PASSED")
    print("Adaptive Batch Size Validation: PASSED")
    print("Processed Element Count Validation: PASSED")

    # ========================================================
    # TEST 4 - UNRECOVERABLE FAILURE
    # ========================================================

    print("\nTEST 4 - RETRY TERMINATION")
    print("-" * 70)

    try:

        process_adaptive_batches(
            cpu_a[:100_000],
            cpu_b[:100_000],
            initial_batch_size=100_000,
            min_batch_size=10_000,
            simulated_limit=1_000
        )

    except MemoryError as error:

        print("Expected controlled failure:", error)
        print("Retry Termination Validation: PASSED")

    else:

        raise AssertionError(
            "Expected unrecoverable memory failure."
        )

    # ========================================================
    # RECOVERY SUMMARY
    # ========================================================

    print("\nRECOVERY SUMMARY")
    print("-" * 70)

    print(
        f"Normal Batches       : "
        f"{len(normal_result['batch_records'])}"
    )

    print(
        f"Recovered Batches    : "
        f"{len(recovery_result['batch_records'])}"
    )

    print(
        f"Total Retries        : "
        f"{recovery_result['total_retries']}"
    )

    print(
        f"Initial Batch Size   : "
        f"{INITIAL_BATCH_SIZE:,}"
    )

    print(
        f"Final Batch Size     : "
        f"{recovery_result['final_batch_size']:,}"
    )

    print(
        f"Processed Elements   : "
        f"{TOTAL_ELEMENTS:,}"
    )

    print(
        f"Normal Pipeline Time : "
        f"{normal_result['elapsed_ms']:.4f} ms"
    )

    print(
        f"Recovery Pipeline Time: "
        f"{recovery_result['elapsed_ms']:.4f} ms"
    )

    recovery_records = recovery_result["recovery_records"]

    adaptive_batch_records = recovery_result["batch_records"]

    # Release full CPU outputs
    del normal_result
    del recovery_result
    del cpu_reference
    del cpu_a
    del cpu_b

    # ========================================================
    # FINAL MEMORY VALIDATION
    # ========================================================

    cp.cuda.Device(0).synchronize()

    memory_pool.free_all_blocks()

    snapshot = print_memory_snapshot(
        "FINAL MEMORY VALIDATION"
    )

    assert snapshot["pool_used_bytes"] == 0
    assert snapshot["pool_total_bytes"] == 0

    assert snapshot["used_bytes"] <= GPU_MEMORY_TARGET

    print("\nMemory Cleanup Validation: PASSED")
    print("GPU Memory Safety Check: PASSED")

    print("\n" + "=" * 80)
    print("STEP 4.3: PASSED")
    print("=" * 80)

    return {
        "recovery_records": recovery_records,
        "batch_records": adaptive_batch_records
    }


if __name__ == "__main__":

    adaptive_results = run_adaptive_batch_test()


# ============================================================
# STEP 4.4 - BATCH SIZE PERFORMANCE BENCHMARKING
# ============================================================

import statistics


# ============================================================
# QUIET BATCH PROCESSING FOR BENCHMARKS
# ============================================================

def process_batches_for_benchmark(
    cpu_a,
    cpu_b,
    batch_size
):

    if cpu_a.shape != cpu_b.shape:
        raise ValueError("Input shapes must match.")

    if cpu_a.ndim != 1 or cpu_b.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if cpu_a.dtype != np.float32 or cpu_b.dtype != np.float32:
        raise ValueError("Inputs must use float32.")

    if cpu_a.size == 0:
        raise ValueError("Dataset cannot be empty.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    total_elements = cpu_a.size

    highest_gpu_memory = 0
    highest_pool_memory = 0

    processed_elements = 0
    completed_batches = 0

    device = cp.cuda.Device(0)

    device.synchronize()

    start_time = time.perf_counter()

    # Allocate output on CPU
    output = np.empty(
        total_elements,
        dtype=np.float32
    )

    for start_index in range(
        0,
        total_elements,
        batch_size
    ):

        end_index = min(
            start_index + batch_size,
            total_elements
        )

        batch_output, snapshot = process_gpu_batch(
            cpu_a[start_index:end_index],
            cpu_b[start_index:end_index]
        )

        # Validate sampled GPU memory
        if snapshot["used_bytes"] > GPU_MEMORY_TARGET:

            raise MemoryError(
                "GPU memory safety target exceeded."
            )

        # Commit batch results
        output[start_index:end_index] = batch_output

        processed_elements += (
            end_index - start_index
        )

        completed_batches += 1

        highest_gpu_memory = max(
            highest_gpu_memory,
            snapshot["used_bytes"]
        )

        highest_pool_memory = max(
            highest_pool_memory,
            snapshot["pool_total_bytes"]
        )

        del batch_output

    device.synchronize()

    elapsed_ms = (
        time.perf_counter() - start_time
    ) * 1000

    assert processed_elements == total_elements

    assert completed_batches == math.ceil(
        total_elements / batch_size
    )

    return {
        "output": output,
        "elapsed_ms": elapsed_ms,
        "processed_elements": processed_elements,
        "completed_batches": completed_batches,
        "highest_gpu_memory_mib":
            highest_gpu_memory / MIB,
        "highest_pool_memory_mib":
            highest_pool_memory / MIB
    }


# ============================================================
# CPU REFERENCE BENCHMARK
# ============================================================

def benchmark_cpu_reference(
    cpu_a,
    cpu_b,
    warmup_runs=1,
    repeats=3
):

    for _ in range(warmup_runs):

        warmup_output = transform_data(
            cpu_a,
            cpu_b,
            np
        )

        del warmup_output

    timings = []
    reference = None

    for _ in range(repeats):

        reference = None

        start_time = time.perf_counter()

        reference = transform_data(
            cpu_a,
            cpu_b,
            np
        )

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        timings.append(elapsed_ms)

    return reference, {
        "median_ms": statistics.median(timings),
        "mean_ms": statistics.mean(timings),
        "min_ms": min(timings),
        "max_ms": max(timings),
        "std_ms": statistics.pstdev(timings)
    }


# ============================================================
# SINGLE BATCH SIZE BENCHMARK
# ============================================================

def benchmark_single_batch_size(
    cpu_a,
    cpu_b,
    cpu_reference,
    cpu_median_ms,
    batch_size,
    warmup_runs=1,
    repeats=3
):

    # Warm up complete pipeline
    for _ in range(warmup_runs):

        warmup_result = process_batches_for_benchmark(
            cpu_a,
            cpu_b,
            batch_size
        )

        np.testing.assert_allclose(
            cpu_reference,
            warmup_result["output"],
            rtol=1e-5,
            atol=1e-5
        )

        del warmup_result

    timings = []
    gpu_memory_samples = []
    pool_memory_samples = []

    for run_number in range(1, repeats + 1):

        result = process_batches_for_benchmark(
            cpu_a,
            cpu_b,
            batch_size
        )

        # Validation happens outside timed interval
        np.testing.assert_allclose(
            cpu_reference,
            result["output"],
            rtol=1e-5,
            atol=1e-5
        )

        timings.append(
            result["elapsed_ms"]
        )

        gpu_memory_samples.append(
            result["highest_gpu_memory_mib"]
        )

        pool_memory_samples.append(
            result["highest_pool_memory_mib"]
        )

        completed_batches = result["completed_batches"]

        print(
            f"Run {run_number}/{repeats} | "
            f"Time: {result['elapsed_ms']:.4f} ms | "
            f"VRAM: "
            f"{result['highest_gpu_memory_mib']:.2f} MiB"
        )

        del result

        assert memory_pool.used_bytes() == 0
        assert memory_pool.total_bytes() == 0

    median_ms = statistics.median(timings)

    speedup = cpu_median_ms / median_ms

    throughput = (
        cpu_a.size / (median_ms / 1000)
    )

    return {
        "dataset_size": cpu_a.size,
        "batch_size": batch_size,
        "completed_batches": completed_batches,
        "warmup_runs": warmup_runs,
        "measured_runs": repeats,
        "cpu_median_ms": cpu_median_ms,
        "gpu_median_ms": median_ms,
        "gpu_mean_ms": statistics.mean(timings),
        "gpu_min_ms": min(timings),
        "gpu_max_ms": max(timings),
        "gpu_std_ms": statistics.pstdev(timings),
        "speedup": speedup,
        "throughput_elements_sec": throughput,
        "highest_gpu_memory_mib":
            max(gpu_memory_samples),
        "highest_pool_memory_mib":
            max(pool_memory_samples),
        "winner": (
            "GPU" if speedup > 1
            else "CPU" if speedup < 1
            else "Equal"
        ),
        "validation": "PASSED"
    }


# ============================================================
# BATCH SIZE BENCHMARK EXPERIMENT
# ============================================================

def run_batch_size_benchmark():

    print("\n" + "=" * 90)
    print("STEP 4.4 - BATCH SIZE PERFORMANCE BENCHMARK")
    print("=" * 90)

    TOTAL_ELEMENTS = 5_000_000

    BATCH_SIZES = [
        50_000,
        100_000,
        250_000,
        500_000,
        1_000_000,
        2_000_000
    ]

    WARMUP_RUNS = 1
    MEASURED_RUNS = 3

    rng = np.random.default_rng(seed=42)

    cpu_a = rng.random(
        TOTAL_ELEMENTS,
        dtype=np.float32
    ) * np.float32(99) + np.float32(1)

    cpu_b = rng.random(
        TOTAL_ELEMENTS,
        dtype=np.float32
    ) * np.float32(99) + np.float32(1)

    print(f"Total Elements: {TOTAL_ELEMENTS:,}")
    print(f"Warm-up Runs  : {WARMUP_RUNS}")
    print(f"Measured Runs : {MEASURED_RUNS}")

    # ========================================================
    # CPU BASELINE
    # ========================================================

    cpu_reference, cpu_stats = benchmark_cpu_reference(
        cpu_a,
        cpu_b,
        warmup_runs=WARMUP_RUNS,
        repeats=MEASURED_RUNS
    )

    cpu_median_ms = cpu_stats["median_ms"]

    print("\nCPU REFERENCE BENCHMARK")
    print("-" * 70)

    print(f"Median: {cpu_median_ms:.4f} ms")
    print(f"Mean  : {cpu_stats['mean_ms']:.4f} ms")
    print(f"Std   : {cpu_stats['std_ms']:.4f} ms")

    results = []

    # ========================================================
    # BENCHMARK EVERY BATCH SIZE
    # ========================================================

    for batch_size in BATCH_SIZES:

        print("\n" + "-" * 80)
        print(f"BATCH SIZE: {batch_size:,}")
        print("-" * 80)

        required_memory = estimate_working_memory(
            batch_size
        )

        if not can_allocate_safely(required_memory):

            print("SKIPPED: Insufficient safe memory budget.")
            continue

        print(
            f"Estimated Working Memory: "
            f"{required_memory / MIB:.2f} MiB"
        )

        try:

            record = benchmark_single_batch_size(
                cpu_a,
                cpu_b,
                cpu_reference,
                cpu_median_ms,
                batch_size,
                warmup_runs=WARMUP_RUNS,
                repeats=MEASURED_RUNS
            )

            results.append(record)

            print(
                f"Median Pipeline Time: "
                f"{record['gpu_median_ms']:.4f} ms"
            )

            print(
                f"GPU Speedup: "
                f"{record['speedup']:.4f}x"
            )

            print(
                f"Throughput: "
                f"{record['throughput_elements_sec']:,.0f} "
                f"elements/sec"
            )

            print(f"Winner: {record['winner']}")
            print("Correctness Validation: PASSED")

        except cp.cuda.memory.OutOfMemoryError as error:

            print("GPU OUT OF MEMORY:", error)
            print("Stopping larger batch experiments safely.")

            break

        finally:

            cp.cuda.Device(0).synchronize()

            memory_pool.free_all_blocks()

    if not results:
        raise RuntimeError(
            "No batch size benchmarks completed."
        )

    # ========================================================
    # BENCHMARK SUMMARY
    # ========================================================

    print("\n" + "=" * 110)
    print("BATCH SIZE BENCHMARK SUMMARY")
    print("=" * 110)

    print(
        f"{'Batch Size':>12}"
        f"{'Batches':>10}"
        f"{'GPU (ms)':>14}"
        f"{'Speedup':>12}"
        f"{'Million/sec':>15}"
        f"{'VRAM MiB':>12}"
        f"{'Pool MiB':>12}"
        f"{'Winner':>10}"
    )

    print("-" * 110)

    for record in results:

        print(
            f"{record['batch_size']:>12,}"
            f"{record['completed_batches']:>10}"
            f"{record['gpu_median_ms']:>14.4f}"
            f"{record['speedup']:>11.4f}x"
            f"{record['throughput_elements_sec'] / 1_000_000:>15.2f}"
            f"{record['highest_gpu_memory_mib']:>12.2f}"
            f"{record['highest_pool_memory_mib']:>12.2f}"
            f"{record['winner']:>10}"
        )

    # ========================================================
    # SELECT BEST OBSERVED CONFIGURATIONS
    # ========================================================

    fastest = min(
        results,
        key=lambda row: row["gpu_median_ms"]
    )

    lowest_memory = min(
        results,
        key=lambda row: row["highest_pool_memory_mib"]
    )

    # Select lowest-memory configuration whose latency
    # is within 10% of the fastest observed configuration.
    latency_threshold = (
        fastest["gpu_median_ms"] * 1.10
    )

    near_fastest = [
        record
        for record in results
        if record["gpu_median_ms"] <= latency_threshold
    ]

    balanced = min(
        near_fastest,
        key=lambda row: (
            row["highest_pool_memory_mib"],
            row["gpu_median_ms"]
        )
    )

    print("\nOPTIMAL BATCH SIZE ANALYSIS")
    print("-" * 70)

    print(
        f"Fastest Batch Size: "
        f"{fastest['batch_size']:,}"
    )

    print(
        f"Fastest Median Time: "
        f"{fastest['gpu_median_ms']:.4f} ms"
    )

    print(
        f"Best GPU Speedup: "
        f"{fastest['speedup']:.4f}x"
    )

    print(
        f"Lowest Memory Batch Size: "
        f"{lowest_memory['batch_size']:,}"
    )

    print(
        f"Lowest Sampled Pool Memory: "
        f"{lowest_memory['highest_pool_memory_mib']:.2f} MiB"
    )

    print(
        f"Recommended Balanced Batch Size: "
        f"{balanced['batch_size']:,}"
    )

    print(
        f"Balanced Median Time: "
        f"{balanced['gpu_median_ms']:.4f} ms"
    )

    print(
        f"Balanced Pool Memory: "
        f"{balanced['highest_pool_memory_mib']:.2f} MiB"
    )

    print(
        "Selection Rule: Lowest sampled pool memory "
        "within 10% of fastest latency."
    )

    # ========================================================
    # FINAL VALIDATION
    # ========================================================

    del cpu_reference
    del cpu_a
    del cpu_b

    cp.cuda.Device(0).synchronize()

    memory_pool.free_all_blocks()

    snapshot = print_memory_snapshot(
        "FINAL MEMORY VALIDATION"
    )

    assert snapshot["pool_used_bytes"] == 0
    assert snapshot["pool_total_bytes"] == 0

    assert snapshot["used_bytes"] <= GPU_MEMORY_TARGET

    print("\nMemory Cleanup Validation: PASSED")
    print("GPU Memory Safety Check: PASSED")

    print(
        f"Completed Configurations: "
        f"{len(results)}/{len(BATCH_SIZES)}"
    )

    print("\n" + "=" * 90)

    if len(results) == len(BATCH_SIZES):
        print("STEP 4.4: PASSED")
    else:
        print("STEP 4.4: PARTIALLY COMPLETED")

    print("=" * 90)

    return {
        "benchmark_records": results,
        "fastest": fastest,
        "lowest_memory": lowest_memory,
        "balanced": balanced,
        "cpu_stats": cpu_stats
    }


if __name__ == "__main__":

    batch_size_results = run_batch_size_benchmark()


# ============================================================
# STEP 4.5 - BATCH PROCESSING VALIDATION AND CSV EXPORT
# ============================================================

import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CSV EXPORT AND VALIDATION
# ============================================================

def export_batch_csv(filename, records):

    if not records:
        raise ValueError(
            f"No records available for {filename}"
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

    # Read exported file back
    with output_path.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        exported_records = list(reader)

        assert reader.fieldnames == fieldnames

    assert len(exported_records) == len(records)

    # Validate exported field values
    for original, exported in zip(
        records,
        exported_records
    ):

        for field in fieldnames:

            assert (
                str(original[field])
                == exported[field]
            ), f"CSV mismatch: {field}"

    print(f"Exported: {output_path}")
    print(f"Records : {len(records)}")
    print("CSV Validation: PASSED")

    return output_path


# ============================================================
# VALIDATE FIXED BATCH PROCESSING
# ============================================================

def validate_fixed_batch_records(records):

    assert len(records) == 10

    total_elements = sum(
        row["elements"]
        for row in records
    )

    assert total_elements == 10_000_000

    validate_batch_continuity(
        records,
        total_elements
    )

    for index, record in enumerate(
        records,
        start=1
    ):

        assert record["batch_number"] == index

        assert record["elements"] > 0
        assert record["elapsed_ms"] > 0

        assert (
            record["gpu_memory_mib"]
            <= GPU_MEMORY_TARGET / MIB
        )

        assert (
            record["pool_memory_mib"]
            <= MEMORY_POOL_LIMIT / MIB
        )

    print("Fixed Batch Records: PASSED")

    return total_elements


# ============================================================
# VALIDATE ADAPTIVE PROCESSING
# ============================================================

def validate_adaptive_records(adaptive_results):

    batch_records = adaptive_results[
        "batch_records"
    ]

    recovery_records = adaptive_results[
        "recovery_records"
    ]

    assert len(batch_records) == 8
    assert len(recovery_records) == 2

    total_elements = sum(
        row["elements"]
        for row in batch_records
    )

    assert total_elements == 2_000_000

    validate_batch_continuity(
        batch_records,
        total_elements
    )

    total_retries = sum(
        row["retries"]
        for row in batch_records
    )

    assert total_retries == len(recovery_records)

    assert total_retries == 2

    # Verify every recovery reduces batch size
    for record in recovery_records:

        assert (
            record["new_batch_size"]
            < record["previous_batch_size"]
        )

        assert record["offset"] == 0

        assert "Simulated" in record["reason"]

    # Verify recovery chain
    for previous, current in zip(
        recovery_records,
        recovery_records[1:]
    ):

        assert (
            previous["new_batch_size"]
            == current["previous_batch_size"]
        )

    final_batch_size = recovery_records[-1][
        "new_batch_size"
    ]

    assert final_batch_size == 250_000

    for record in batch_records:

        assert record["elapsed_ms"] > 0

        assert record["elements"] <= final_batch_size

        assert (
            record["gpu_memory_mib"]
            <= GPU_MEMORY_TARGET / MIB
        )

        assert (
            record["pool_memory_mib"]
            <= MEMORY_POOL_LIMIT / MIB
        )

    print("Adaptive Batch Records: PASSED")
    print("Recovery Chain Validation: PASSED")
    print("Retry Reconciliation: PASSED")

    return total_elements


# ============================================================
# VALIDATE BATCH SIZE BENCHMARKS
# ============================================================

def validate_batch_benchmark_records(results):

    records = results["benchmark_records"]

    assert len(records) == 6

    expected_batch_sizes = {
        50_000,
        100_000,
        250_000,
        500_000,
        1_000_000,
        2_000_000
    }

    observed_batch_sizes = {
        row["batch_size"]
        for row in records
    }

    assert (
        expected_batch_sizes
        == observed_batch_sizes
    )

    for record in records:

        assert record["dataset_size"] == 5_000_000

        assert record["validation"] == "PASSED"

        assert record["cpu_median_ms"] > 0
        assert record["gpu_median_ms"] > 0

        # Validate expected batch count
        expected_batches = math.ceil(
            record["dataset_size"]
            / record["batch_size"]
        )

        assert (
            record["completed_batches"]
            == expected_batches
        )

        # Recalculate speedup
        expected_speedup = (
            record["cpu_median_ms"]
            / record["gpu_median_ms"]
        )

        np.testing.assert_allclose(
            expected_speedup,
            record["speedup"],
            rtol=1e-9,
            atol=1e-12
        )

        # Recalculate throughput
        expected_throughput = (
            record["dataset_size"]
            / (record["gpu_median_ms"] / 1000)
        )

        np.testing.assert_allclose(
            expected_throughput,
            record["throughput_elements_sec"],
            rtol=1e-9,
            atol=1e-12
        )

        assert (
            record["highest_gpu_memory_mib"]
            <= GPU_MEMORY_TARGET / MIB
        )

        assert (
            record["highest_pool_memory_mib"]
            <= MEMORY_POOL_LIMIT / MIB
        )

        # Validate performance winner
        expected_winner = (
            "GPU" if expected_speedup > 1
            else "CPU" if expected_speedup < 1
            else "Equal"
        )

        assert record["winner"] == expected_winner

    # Independently validate selected configurations
    fastest = min(
        records,
        key=lambda row: row["gpu_median_ms"]
    )

    lowest_memory = min(
        records,
        key=lambda row: row["highest_pool_memory_mib"]
    )

    near_fastest = [
        row for row in records
        if row["gpu_median_ms"]
        <= fastest["gpu_median_ms"] * 1.10
    ]

    balanced = min(
        near_fastest,
        key=lambda row: (
            row["highest_pool_memory_mib"],
            row["gpu_median_ms"]
        )
    )

    assert fastest == results["fastest"]
    assert lowest_memory == results["lowest_memory"]
    assert balanced == results["balanced"]

    print("Benchmark Coverage: PASSED")
    print("Speedup Reconciliation: PASSED")
    print("Throughput Reconciliation: PASSED")
    print("Memory Budget Validation: PASSED")
    print("Batch Selection Validation: PASSED")


# ============================================================
# BUILD CONSOLIDATED BATCHING SUMMARY
# ============================================================

def build_batching_summary(
    batch_processing_results,
    adaptive_results,
    batch_size_results
):

    summary = []

    def add_metric(metric, value, unit, context):

        summary.append({
            "metric": metric,
            "value": value,
            "unit": unit,
            "context": context
        })

    fixed_records = batch_processing_results

    adaptive_records = adaptive_results[
        "batch_records"
    ]

    recovery_records = adaptive_results[
        "recovery_records"
    ]

    benchmark_records = batch_size_results[
        "benchmark_records"
    ]

    fastest = batch_size_results["fastest"]
    balanced = batch_size_results["balanced"]
    lowest_memory = batch_size_results["lowest_memory"]

    # Hardware information
    properties = cp.cuda.runtime.getDeviceProperties(0)

    add_metric(
        "gpu_name",
        properties["name"].decode("utf-8"),
        "text",
        "GPU hardware"
    )

    add_metric(
        "gpu_memory_target",
        GPU_MEMORY_TARGET / MIB,
        "MiB",
        "Application-level memory target"
    )

    add_metric(
        "memory_pool_limit",
        MEMORY_POOL_LIMIT / MIB,
        "MiB",
        "CuPy memory pool limit"
    )

    add_metric(
        "safety_reserve",
        SAFETY_RESERVE / MIB,
        "MiB",
        "Conservative allocation reserve"
    )

    # Fixed batch processing
    fixed_elements = sum(
        row["elements"]
        for row in fixed_records
    )

    add_metric(
        "fixed_processed_elements",
        fixed_elements,
        "elements",
        "Fixed batch processing"
    )

    add_metric(
        "fixed_completed_batches",
        len(fixed_records),
        "batches",
        "Fixed batch processing"
    )

    add_metric(
        "fixed_highest_sampled_vram",
        max(
            row["gpu_memory_mib"]
            for row in fixed_records
        ),
        "MiB",
        "Highest sampled VRAM, not true peak"
    )

    add_metric(
        "fixed_highest_sampled_pool",
        max(
            row["pool_memory_mib"]
            for row in fixed_records
        ),
        "MiB",
        "Highest sampled CuPy pool memory"
    )

    # Adaptive batch processing
    add_metric(
        "adaptive_processed_elements",
        sum(
            row["elements"]
            for row in adaptive_records
        ),
        "elements",
        "Simulated OOM recovery"
    )

    add_metric(
        "adaptive_completed_batches",
        len(adaptive_records),
        "batches",
        "Recovered execution"
    )

    add_metric(
        "simulated_recovery_events",
        len(recovery_records),
        "events",
        "Controlled fault injection"
    )

    initial_size = recovery_records[0][
        "previous_batch_size"
    ]

    final_size = recovery_records[-1][
        "new_batch_size"
    ]

    add_metric(
        "initial_adaptive_batch_size",
        initial_size,
        "elements",
        "Before simulated allocation failure"
    )

    add_metric(
        "final_adaptive_batch_size",
        final_size,
        "elements",
        "After successful recovery"
    )

    reduction_percent = (
        (initial_size - final_size)
        / initial_size
    ) * 100

    add_metric(
        "adaptive_batch_size_reduction",
        reduction_percent,
        "percent",
        "Controlled recovery experiment"
    )

    # Batch size performance
    add_metric(
        "benchmark_configurations",
        len(benchmark_records),
        "configurations",
        "Repeated batch size experiments"
    )

    add_metric(
        "fastest_batch_size",
        fastest["batch_size"],
        "elements",
        "Fastest observed configuration"
    )

    add_metric(
        "fastest_median_latency",
        fastest["gpu_median_ms"],
        "ms",
        "Median GPU pipeline execution"
    )

    add_metric(
        "best_batch_speedup",
        fastest["speedup"],
        "x",
        "Relative to CPU baseline"
    )

    add_metric(
        "best_batch_throughput",
        fastest["throughput_elements_sec"],
        "elements/sec",
        "Fastest observed configuration"
    )

    add_metric(
        "recommended_balanced_batch_size",
        balanced["batch_size"],
        "elements",
        "Lowest pool memory within 10% of fastest"
    )

    add_metric(
        "balanced_pool_memory",
        balanced["highest_pool_memory_mib"],
        "MiB",
        "Recommended balanced configuration"
    )

    add_metric(
        "lowest_memory_batch_size",
        lowest_memory["batch_size"],
        "elements",
        "Minimum sampled pool usage"
    )

    add_metric(
        "lowest_sampled_pool_memory",
        lowest_memory["highest_pool_memory_mib"],
        "MiB",
        "Lowest memory configuration"
    )

    # First observed batch GPU advantage
    gpu_wins = [
        row for row in benchmark_records
        if row["speedup"] > 1
    ]

    first_gpu_win = (
        min(
            row["batch_size"]
            for row in gpu_wins
        )
        if gpu_wins
        else "Not observed"
    )

    add_metric(
        "first_observed_batch_gpu_win",
        first_gpu_win,
        "elements",
        "Tested batch sizes only"
    )

    # Overall highest sampled VRAM
    highest_sampled_vram = max(
        max(
            row["gpu_memory_mib"]
            for row in fixed_records
        ),
        max(
            row["gpu_memory_mib"]
            for row in adaptive_records
        ),
        max(
            row["highest_gpu_memory_mib"]
            for row in benchmark_records
        )
    )

    add_metric(
        "highest_sampled_vram",
        highest_sampled_vram,
        "MiB",
        "Across exported Step 4 experiments"
    )

    add_metric(
        "memory_safety_validation",
        "PASSED",
        "status",
        "All exported samples within project limits"
    )

    add_metric(
        "recovery_validation",
        "PASSED",
        "status",
        "Simulated failures, not physical GPU exhaustion"
    )

    return summary


# ============================================================
# FINAL STEP 4 VALIDATION AND EXPORT
# ============================================================

def finalize_batching_results(
    batch_processing_results,
    adaptive_results,
    batch_size_results
):

    print("\n" + "=" * 90)
    print("STEP 4.5 - BATCH VALIDATION AND CSV EXPORT")
    print("=" * 90)

    # Validate all experiment records
    print("\nRECORD VALIDATION")
    print("-" * 70)

    fixed_elements = validate_fixed_batch_records(
        batch_processing_results
    )

    adaptive_elements = validate_adaptive_records(
        adaptive_results
    )

    validate_batch_benchmark_records(
        batch_size_results
    )

    summary = build_batching_summary(
        batch_processing_results,
        adaptive_results,
        batch_size_results
    )

    # Export result files
    print("\nCSV EXPORT")
    print("-" * 70)

    exports = {
        "batch_processing.csv":
            batch_processing_results,

        "adaptive_batch_processing.csv":
            adaptive_results["batch_records"],

        "oom_recovery.csv":
            adaptive_results["recovery_records"],

        "batch_size_benchmark.csv":
            batch_size_results["benchmark_records"],

        "batching_summary.csv":
            summary
    }

    for filename, records in exports.items():

        export_batch_csv(
            filename,
            records
        )

        print()

    # Display consolidated summary
    print("\n" + "=" * 90)
    print("FINAL BATCHING SUMMARY")
    print("=" * 90)

    for record in summary:

        value = record["value"]

        if isinstance(value, float):
            value = f"{value:.4f}"

        print(
            f"{record['metric']:<42}"
            f"{str(value):>18} "
            f"{record['unit']}"
        )

    # Coverage validation
    print("\nEXPERIMENT COVERAGE")
    print("-" * 70)

    print(
        f"Fixed Batch Records: "
        f"{len(batch_processing_results)}/10"
    )

    print(
        f"Adaptive Batch Records: "
        f"{len(adaptive_results['batch_records'])}/8"
    )

    print(
        f"Recovery Events: "
        f"{len(adaptive_results['recovery_records'])}/2"
    )

    print(
        f"Benchmark Configurations: "
        f"{len(batch_size_results['benchmark_records'])}/6"
    )

    print(f"Fixed Processed Elements: {fixed_elements:,}")
    print(f"Adaptive Processed Elements: {adaptive_elements:,}")

    print(f"Result Files Exported: {len(exports)}/5")

    # Final GPU cleanup
    cp.cuda.Device(0).synchronize()

    memory_pool.free_all_blocks()

    snapshot = print_memory_snapshot(
        "FINAL GPU MEMORY VALIDATION"
    )

    assert snapshot["pool_used_bytes"] == 0
    assert snapshot["pool_total_bytes"] == 0

    assert snapshot["used_bytes"] <= GPU_MEMORY_TARGET

    print("\nMemory Cleanup Validation: PASSED")
    print("GPU Memory Safety Check: PASSED")

    print("\n" + "=" * 90)
    print("STEP 4.5: PASSED")
    print("STEP 4 - BATCH PROCESSING: COMPLETED")
    print("=" * 90)


if __name__ == "__main__":

    finalize_batching_results(
        batch_processing_results,
        adaptive_results,
        batch_size_results
    )
