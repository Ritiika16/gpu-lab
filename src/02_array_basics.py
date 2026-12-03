
import numpy as np
import cupy as cp

MIB = 1024 ** 2

# Set conservative GPU memory pool limit
memory_pool = cp.get_default_memory_pool()
memory_pool.set_limit(size=512 * MIB)

print("=" * 60)
print("STEP 2.1 - ARRAY CREATION AND DATA TRANSFER")
print("=" * 60)

# 1. Create array on CPU
cpu_array = np.array(
    [10, 20, 30, 40, 50],
    dtype=np.int32
)

print("\nCPU ARRAY")
print("-" * 60)
print("Array:", cpu_array)
print("Type:", type(cpu_array))
print("Shape:", cpu_array.shape)
print("Data type:", cpu_array.dtype)
print("Size:", cpu_array.nbytes, "bytes")

# 2. Transfer CPU array to GPU
gpu_array = cp.asarray(cpu_array)

print("\nGPU ARRAY")
print("-" * 60)
print("Array:", gpu_array)
print("Type:", type(gpu_array))
print("Shape:", gpu_array.shape)
print("Data type:", gpu_array.dtype)
print("Size:", gpu_array.nbytes, "bytes")
print("GPU Device:", gpu_array.device)

# 3. Create an array directly on GPU
gpu_direct = cp.arange(1, 6, dtype=cp.int32)

print("\nDIRECT GPU ARRAY")
print("-" * 60)
print("Array:", gpu_direct)
print("Type:", type(gpu_direct))

# 4. Transfer GPU array back to CPU
returned_array = cp.asnumpy(gpu_array)

print("\nGPU TO CPU TRANSFER")
print("-" * 60)
print("Returned Array:", returned_array)
print("Type:", type(returned_array))

# 5. Validate correctness
np.testing.assert_array_equal(
    cpu_array,
    returned_array
)

print("\nTransfer Validation: PASSED")

# 6. Monitor memory pool
print("\nMEMORY MONITORING")
print("-" * 60)
print("Pool Used Bytes:", memory_pool.used_bytes())
print("Pool Total Bytes:", memory_pool.total_bytes())

# 7. Release GPU memory
del gpu_array, gpu_direct
memory_pool.free_all_blocks()

print("Pool After Cleanup:", memory_pool.total_bytes())

print("\n" + "=" * 60)
print("STEP 2.1: PASSED")
print("=" * 60)



# ============================================================
# STEP 2.2 - ELEMENT-WISE ARITHMETIC OPERATIONS
# ============================================================

print("\n" + "=" * 60)
print("STEP 2.2 - ELEMENT-WISE ARITHMETIC OPERATIONS")
print("=" * 60)

# Create CPU arrays
cpu_a = np.array([10, 20, 30, 40, 50], dtype=np.float32)
cpu_b = np.array([2, 4, 6, 8, 10], dtype=np.float32)

# Transfer arrays to GPU
gpu_a = cp.asarray(cpu_a)
gpu_b = cp.asarray(cpu_b)

print("\nINPUT ARRAYS")
print("-" * 60)
print("Array A:", cpu_a)
print("Array B:", cpu_b)

# CPU operations
cpu_results = {
    "Addition": cpu_a + cpu_b,
    "Subtraction": cpu_a - cpu_b,
    "Multiplication": cpu_a * cpu_b,
    "Division": cpu_a / cpu_b,
    "Square": np.square(cpu_a),
    "Square Root": np.sqrt(cpu_a)
}

# GPU operations
gpu_results = {
    "Addition": gpu_a + gpu_b,
    "Subtraction": gpu_a - gpu_b,
    "Multiplication": gpu_a * gpu_b,
    "Division": gpu_a / gpu_b,
    "Square": cp.square(gpu_a),
    "Square Root": cp.sqrt(gpu_a)
}

# Wait for GPU operations to complete
cp.cuda.Device(0).synchronize()

# Validate CPU and GPU results
print("\nCPU VS GPU RESULTS")
print("-" * 60)

for operation in cpu_results:

    cpu_result = cpu_results[operation]
    gpu_result_cpu = cp.asnumpy(gpu_results[operation])

    np.testing.assert_allclose(
        cpu_result,
        gpu_result_cpu,
        rtol=1e-6,
        atol=1e-6
    )

    print(f"\nOperation: {operation}")
    print("CPU Result:", cpu_result)
    print("GPU Result:", gpu_result_cpu)
    print("Validation: PASSED")

# Memory monitoring
print("\nMEMORY MONITORING")
print("-" * 60)

print("Pool Used Bytes:", memory_pool.used_bytes())
print("Pool Total Bytes:", memory_pool.total_bytes())

# Release GPU arrays
del gpu_a, gpu_b, gpu_results

memory_pool.free_all_blocks()

print("Pool After Cleanup:", memory_pool.total_bytes())

print("\n" + "=" * 60)
print("STEP 2.2: PASSED")
print("=" * 60)


# ============================================================
# STEP 2.3 - AGGREGATION, FILTERING AND INDEXING
# ============================================================

print("\n" + "=" * 60)
print("STEP 2.3 - AGGREGATION, FILTERING AND INDEXING")
print("=" * 60)

# Sample transaction amounts
cpu_data = np.array(
    [120, 450, 80, 700, 250, 900, 50, 300, 600, 150],
    dtype=np.float32
)

# Transfer data to GPU
gpu_data = cp.asarray(cpu_data)

print("\nINPUT DATA")
print("-" * 60)
print("Transaction Amounts:", cpu_data)

# ============================================================
# 1. AGGREGATION
# ============================================================

cpu_aggregations = {
    "Sum": np.sum(cpu_data),
    "Mean": np.mean(cpu_data),
    "Minimum": np.min(cpu_data),
    "Maximum": np.max(cpu_data),
    "Standard Deviation": np.std(cpu_data),
    "Count": cpu_data.size
}

gpu_aggregations = {
    "Sum": cp.sum(gpu_data),
    "Mean": cp.mean(gpu_data),
    "Minimum": cp.min(gpu_data),
    "Maximum": cp.max(gpu_data),
    "Standard Deviation": cp.std(gpu_data),
    "Count": gpu_data.size
}

cp.cuda.Device(0).synchronize()

print("\nAGGREGATION RESULTS")
print("-" * 60)

for operation in cpu_aggregations:

    cpu_value = cpu_aggregations[operation]

    gpu_value = gpu_aggregations[operation].item() \
        if operation != "Count" \
        else gpu_aggregations[operation]

    np.testing.assert_allclose(
        cpu_value,
        gpu_value,
        rtol=1e-6,
        atol=1e-6
    )

    print(f"\nOperation: {operation}")
    print(f"CPU Result: {cpu_value:.4f}")
    print(f"GPU Result: {gpu_value:.4f}")
    print("Validation: PASSED")

# ============================================================
# 2. BOOLEAN FILTERING
# ============================================================

cpu_filtered = cpu_data[cpu_data > 300]
gpu_filtered = gpu_data[gpu_data > 300]

gpu_filtered_cpu = cp.asnumpy(gpu_filtered)

np.testing.assert_array_equal(
    cpu_filtered,
    gpu_filtered_cpu
)

print("\nBOOLEAN FILTERING")
print("-" * 60)
print("Condition: Transaction Amount > 300")
print("CPU Result:", cpu_filtered)
print("GPU Result:", gpu_filtered_cpu)
print("Validation: PASSED")

# ============================================================
# 3. CONDITIONAL TRANSFORMATION
# ============================================================

# 1 = High-value transaction
# 0 = Normal transaction

cpu_flags = np.where(cpu_data >= 500, 1, 0)
gpu_flags = cp.where(gpu_data >= 500, 1, 0)

gpu_flags_cpu = cp.asnumpy(gpu_flags)

np.testing.assert_array_equal(
    cpu_flags,
    gpu_flags_cpu
)

print("\nCONDITIONAL TRANSFORMATION")
print("-" * 60)
print("Condition: Amount >= 500")
print("CPU Flags:", cpu_flags)
print("GPU Flags:", gpu_flags_cpu)
print("Validation: PASSED")

# ============================================================
# 4. INDEXING AND SLICING
# ============================================================

cpu_slice = cpu_data[2:7]
gpu_slice = gpu_data[2:7]

np.testing.assert_array_equal(
    cpu_slice,
    cp.asnumpy(gpu_slice)
)

print("\nARRAY SLICING")
print("-" * 60)
print("CPU Result:", cpu_slice)
print("GPU Result:", cp.asnumpy(gpu_slice))
print("Validation: PASSED")

# ============================================================
# 5. SORTING
# ============================================================

cpu_sorted = np.sort(cpu_data)
gpu_sorted = cp.sort(gpu_data)

np.testing.assert_array_equal(
    cpu_sorted,
    cp.asnumpy(gpu_sorted)
)

print("\nSORTING")
print("-" * 60)
print("CPU Result:", cpu_sorted)
print("GPU Result:", cp.asnumpy(gpu_sorted))
print("Validation: PASSED")

# ============================================================
# 6. MEMORY MONITORING AND CLEANUP
# ============================================================

cp.cuda.Device(0).synchronize()

print("\nMEMORY MONITORING")
print("-" * 60)
print("Pool Used Bytes:", memory_pool.used_bytes())
print("Pool Total Bytes:", memory_pool.total_bytes())

del gpu_data
del gpu_aggregations
del gpu_filtered
del gpu_flags
del gpu_slice
del gpu_sorted

memory_pool.free_all_blocks()

print("Pool After Cleanup:", memory_pool.total_bytes())

print("\n" + "=" * 60)
print("STEP 2.3: PASSED")
print("=" * 60)


# ============================================================
# STEP 2.4 - MATRIX OPERATIONS AND BROADCASTING
# ============================================================

print("\n" + "=" * 60)
print("STEP 2.4 - MATRIX OPERATIONS AND BROADCASTING")
print("=" * 60)

# Create CPU matrices
cpu_matrix_a = np.array(
    [
        [1, 2, 3],
        [4, 5, 6]
    ],
    dtype=np.float32
)

cpu_matrix_b = np.array(
    [
        [7, 8],
        [9, 10],
        [11, 12]
    ],
    dtype=np.float32
)

# Transfer matrices to GPU
gpu_matrix_a = cp.asarray(cpu_matrix_a)
gpu_matrix_b = cp.asarray(cpu_matrix_b)

print("\nINPUT MATRICES")
print("-" * 60)
print("Matrix A:\n", cpu_matrix_a)
print("Matrix A Shape:", cpu_matrix_a.shape)

print("\nMatrix B:\n", cpu_matrix_b)
print("Matrix B Shape:", cpu_matrix_b.shape)

# ============================================================
# 1. MATRIX MULTIPLICATION
# ============================================================

cpu_matmul = np.matmul(cpu_matrix_a, cpu_matrix_b)
gpu_matmul = cp.matmul(gpu_matrix_a, gpu_matrix_b)

cp.cuda.Device(0).synchronize()

np.testing.assert_allclose(
    cpu_matmul,
    cp.asnumpy(gpu_matmul),
    rtol=1e-6,
    atol=1e-6
)

print("\nMATRIX MULTIPLICATION")
print("-" * 60)
print("CPU Result:\n", cpu_matmul)
print("GPU Result:\n", cp.asnumpy(gpu_matmul))
print("Output Shape:", gpu_matmul.shape)
print("Validation: PASSED")

# ============================================================
# 2. MATRIX TRANSPOSE
# ============================================================

cpu_transpose = cpu_matrix_a.T
gpu_transpose = gpu_matrix_a.T

np.testing.assert_array_equal(
    cpu_transpose,
    cp.asnumpy(gpu_transpose)
)

print("\nMATRIX TRANSPOSE")
print("-" * 60)
print("CPU Result:\n", cpu_transpose)
print("GPU Result:\n", cp.asnumpy(gpu_transpose))
print("Output Shape:", gpu_transpose.shape)
print("Validation: PASSED")

# ============================================================
# 3. BROADCASTING
# ============================================================

cpu_vector = np.array(
    [10, 20, 30],
    dtype=np.float32
)

gpu_vector = cp.asarray(cpu_vector)

cpu_broadcast = cpu_matrix_a + cpu_vector
gpu_broadcast = gpu_matrix_a + gpu_vector

np.testing.assert_array_equal(
    cpu_broadcast,
    cp.asnumpy(gpu_broadcast)
)

print("\nBROADCASTING")
print("-" * 60)
print("Original Matrix:\n", cpu_matrix_a)
print("Vector:", cpu_vector)
print("CPU Result:\n", cpu_broadcast)
print("GPU Result:\n", cp.asnumpy(gpu_broadcast))
print("Validation: PASSED")

# ============================================================
# 4. AXIS-BASED AGGREGATION
# ============================================================

cpu_column_sum = np.sum(cpu_matrix_a, axis=0)
gpu_column_sum = cp.sum(gpu_matrix_a, axis=0)

cpu_row_sum = np.sum(cpu_matrix_a, axis=1)
gpu_row_sum = cp.sum(gpu_matrix_a, axis=1)

np.testing.assert_allclose(
    cpu_column_sum,
    cp.asnumpy(gpu_column_sum)
)

np.testing.assert_allclose(
    cpu_row_sum,
    cp.asnumpy(gpu_row_sum)
)

print("\nAXIS-BASED AGGREGATION")
print("-" * 60)

print("Column Sum (axis=0)")
print("CPU:", cpu_column_sum)
print("GPU:", cp.asnumpy(gpu_column_sum))

print("\nRow Sum (axis=1)")
print("CPU:", cpu_row_sum)
print("GPU:", cp.asnumpy(gpu_row_sum))

print("Validation: PASSED")

# ============================================================
# 5. RESHAPING
# ============================================================

cpu_reshaped = cpu_matrix_a.reshape(3, 2)
gpu_reshaped = gpu_matrix_a.reshape(3, 2)

np.testing.assert_array_equal(
    cpu_reshaped,
    cp.asnumpy(gpu_reshaped)
)

print("\nMATRIX RESHAPING")
print("-" * 60)
print("Original Shape:", cpu_matrix_a.shape)
print("New Shape:", gpu_reshaped.shape)
print("CPU Result:\n", cpu_reshaped)
print("GPU Result:\n", cp.asnumpy(gpu_reshaped))
print("Validation: PASSED")

# ============================================================
# 6. MEMORY MONITORING AND CLEANUP
# ============================================================

cp.cuda.Device(0).synchronize()

print("\nMEMORY MONITORING")
print("-" * 60)

print("Pool Used Bytes:", memory_pool.used_bytes())
print("Pool Total Bytes:", memory_pool.total_bytes())

del gpu_matrix_a
del gpu_matrix_b
del gpu_matmul
del gpu_transpose
del gpu_vector
del gpu_broadcast
del gpu_column_sum
del gpu_row_sum
del gpu_reshaped

memory_pool.free_all_blocks()

print("Pool After Cleanup:", memory_pool.total_bytes())

free_memory, total_memory = cp.cuda.runtime.memGetInfo()

print(
    f"Total GPU Used Memory: "
    f"{(total_memory - free_memory) / MIB:.2f} MiB"
)

print("\n" + "=" * 60)
print("STEP 2.4: PASSED")
print("=" * 60)


# ============================================================
# STEP 2.5 - FINAL VALIDATION AND MEMORY CLEANUP
# ============================================================

import csv
from pathlib import Path

print("\n" + "=" * 60)
print("STEP 2.5 - TRANSACTION TRANSFORMATION PIPELINE")
print("=" * 60)

TAX_RATE = np.float32(0.18)
HIGH_VALUE_THRESHOLD = 500

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Sample transaction data
cpu_amounts = np.array(
    [100, 250, 500, 750, 1000],
    dtype=np.float32
)

print("\nINPUT TRANSACTIONS")
print("-" * 60)
print("Amounts:", cpu_amounts)


def transform_transactions(amounts, xp):
    """
    Execute the same transformation using
    either NumPy or CuPy.
    """

    tax = amounts * TAX_RATE
    final_amounts = amounts + tax

    high_value_flags = xp.where(
        final_amounts >= HIGH_VALUE_THRESHOLD,
        1,
        0
    )

    return {
        "tax": tax,
        "final_amounts": final_amounts,
        "high_value_flags": high_value_flags,
        "total_revenue": xp.sum(amounts),
        "total_tax": xp.sum(tax),
        "total_final_amount": xp.sum(final_amounts),
        "average_final_amount": xp.mean(final_amounts),
        "high_value_count": xp.sum(high_value_flags)
    }


# CPU transformation
cpu_pipeline_results = transform_transactions(
    cpu_amounts,
    np
)

gpu_amounts = None
gpu_pipeline_results = {}

try:

    # Transfer data to GPU
    gpu_amounts = cp.asarray(cpu_amounts)

    # GPU transformation
    gpu_pipeline_results = transform_transactions(
        gpu_amounts,
        cp
    )

    cp.cuda.Device(0).synchronize()

    # Validate every result
    print("\nCPU VS GPU PIPELINE VALIDATION")
    print("-" * 60)

    validated_results = {}

    for metric, cpu_value in cpu_pipeline_results.items():

        gpu_value = cp.asnumpy(
            gpu_pipeline_results[metric]
        )

        if metric in (
            "high_value_flags",
            "high_value_count"
        ):
            np.testing.assert_array_equal(
                cpu_value,
                gpu_value
            )
        else:
            np.testing.assert_allclose(
                cpu_value,
                gpu_value,
                rtol=1e-6,
                atol=1e-6
            )

        validated_results[metric] = gpu_value

        print(f"\nMetric: {metric}")
        print("CPU:", cpu_value)
        print("GPU:", gpu_value)
        print("Validation: PASSED")

    # Save validated results
    output_file = RESULTS_DIR / "array_validation.csv"

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "metric",
            "cpu_result",
            "gpu_result",
            "validation"
        ])

        for metric, cpu_value in cpu_pipeline_results.items():

            writer.writerow([
                metric,
                np.asarray(cpu_value).tolist(),
                validated_results[metric].tolist(),
                "PASSED"
            ])

    print("\nRESULT EXPORT")
    print("-" * 60)
    print("Results saved to:", output_file)

    print("\nMEMORY BEFORE CLEANUP")
    print("-" * 60)
    print("Pool Used Bytes:", memory_pool.used_bytes())
    print("Pool Total Bytes:", memory_pool.total_bytes())

except cp.cuda.memory.OutOfMemoryError as error:

    print("\nGPU OUT OF MEMORY")
    print(error)
    raise

finally:

    # Release references to GPU arrays
    gpu_pipeline_results.clear()
    gpu_amounts = None

    # Release unused memory blocks
    memory_pool.free_all_blocks()

    print("\nMEMORY AFTER CLEANUP")
    print("-" * 60)
    print("Pool Used Bytes:", memory_pool.used_bytes())
    print("Pool Total Bytes:", memory_pool.total_bytes())


# Validate memory cleanup
assert memory_pool.used_bytes() == 0, \
    "Active GPU pool allocations remain."

assert memory_pool.total_bytes() == 0, \
    "Cached GPU pool allocations remain."

free_memory, total_memory = cp.cuda.runtime.memGetInfo()

used_memory_mib = (total_memory - free_memory) / MIB

print(f"Total GPU Used Memory: {used_memory_mib:.2f} MiB")

if used_memory_mib > 1024:
    print("WARNING: GPU memory exceeds project target.")
else:
    print("GPU Memory Safety Check: PASSED")

print("\n" + "=" * 60)
print("STEP 2.5: PASSED")
print("STEP 2 - GPU ARRAY PROGRAMMING: COMPLETED")
print("=" * 60)
