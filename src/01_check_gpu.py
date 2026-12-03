
import sys
import platform
import numpy as np
import cupy as cp


MIB = 1024 ** 2
MEMORY_LIMIT = 512 * MIB


def format_cuda_version(version):
    major = version // 1000
    minor = (version % 1000) // 10
    return f"{major}.{minor}"


def print_gpu_memory(label):
    free_memory, total_memory = cp.cuda.runtime.memGetInfo()

    print(f"\n{label}")
    print("-" * 60)
    print(f"Total VRAM : {total_memory / MIB:.2f} MiB")
    print(f"Used VRAM  : {(total_memory - free_memory) / MIB:.2f} MiB")
    print(f"Free VRAM  : {free_memory / MIB:.2f} MiB")


def main():
    print("=" * 60)
    print("GPU LAB - ENVIRONMENT VALIDATION")
    print("=" * 60)

    print(f"Operating System : {platform.system()}")
    print(f"Python Version   : {platform.python_version()}")
    print(f"NumPy Version    : {np.__version__}")
    print(f"CuPy Version     : {cp.__version__}")

    # Detect GPU
    gpu_count = cp.cuda.runtime.getDeviceCount()

    print(f"GPU Count        : {gpu_count}")

    if gpu_count == 0:
        raise RuntimeError("No CUDA-compatible GPU detected.")

    device = cp.cuda.Device(0)
    device.use()

    properties = cp.cuda.runtime.getDeviceProperties(0)

    gpu_name = properties["name"].decode("utf-8")

    driver_version = cp.cuda.runtime.driverGetVersion()
    runtime_version = cp.cuda.runtime.runtimeGetVersion()

    print("\nGPU INFORMATION")
    print("-" * 60)

    print(f"GPU Name           : {gpu_name}")
    print(f"Compute Capability : {device.compute_capability}")
    print(f"CUDA Driver API    : {format_cuda_version(driver_version)}")
    print(f"CUDA Runtime       : {format_cuda_version(runtime_version)}")

    if runtime_version // 1000 != 12:
        raise RuntimeError("This project requires CUDA 12.x.")

    # Configure memory safety
    memory_pool = cp.get_default_memory_pool()
    memory_pool.set_limit(size=MEMORY_LIMIT)

    print(f"Memory Pool Limit  : {MEMORY_LIMIT / MIB:.0f} MiB")

    print_gpu_memory("GPU MEMORY BEFORE COMPUTATION")

    try:
        print("\nGPU COMPUTATION TEST")
        print("-" * 60)

        # Create data on CPU
        cpu_array = np.array(
            [1, 2, 3, 4, 5],
            dtype=np.int32
        )

        # Transfer data to GPU
        gpu_array = cp.asarray(cpu_array)

        # Execute computation on GPU
        gpu_result = gpu_array * 2

        # Wait for GPU computation to finish
        device.synchronize()

        # Transfer result back to CPU
        result = cp.asnumpy(gpu_result)

        # Calculate expected CPU result
        expected = cpu_array * 2

        print(f"Input Array      : {cpu_array}")
        print(f"GPU Result       : {result}")
        print(f"CPU Result       : {expected}")

        # Validate correctness
        np.testing.assert_array_equal(result, expected)

        print("Correctness Test : PASSED")

        print(
            f"CuPy Pool Used   : "
            f"{memory_pool.used_bytes() / MIB:.6f} MiB"
        )

        print_gpu_memory("GPU MEMORY AFTER COMPUTATION")

        # Remove GPU arrays
        del gpu_array, gpu_result

    finally:
        # Release unused cached GPU memory
        memory_pool.free_all_blocks()

    print_gpu_memory("GPU MEMORY AFTER CLEANUP")

    print("\n" + "=" * 60)
    print("GPU ENVIRONMENT VALIDATION: PASSED")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()

    except cp.cuda.memory.OutOfMemoryError as error:
        print(f"\nGPU OUT OF MEMORY: {error}")
        cp.get_default_memory_pool().free_all_blocks()
        sys.exit(1)
