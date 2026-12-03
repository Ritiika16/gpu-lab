# GPU Lab — GPU-Accelerated Data Processing & Near-Duplicate Detection

A hands-on GPU computing and AI data engineering project implementing CUDA-accelerated numerical processing, memory-efficient batching, adaptive resource management, and MinHash-based near-duplicate document detection using Python, NumPy, and CuPy.

The project demonstrates how GPU acceleration can be applied to data engineering workloads on consumer-grade hardware with limited VRAM.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![CUDA](https://img.shields.io/badge/CUDA-12.9-76B900)
![CuPy](https://img.shields.io/badge/CuPy-14.2.0-green)
![NumPy](https://img.shields.io/badge/NumPy-2.5.5-blue)
![Platform](https://img.shields.io/badge/Platform-Windows%2011-blue)
![Status](https://img.shields.io/badge/Implementation-Completed-success)

## Project Highlights

| Metric | Observed Result |
|---|---:|
| Maximum numerical computation speedup | 18.19× |
| Maximum numerical end-to-end speedup | 2.26× |
| Maximum MinHash speedup | 14.91× |
| Fixed batch processing workload | 10 million elements |
| Adaptive recovery workload | 2 million elements |
| Maximum repeated batch throughput | 100.15 million elements/sec |
| Largest MinHash workload | 32 million hash evaluations |
| MinHash throughput | 495.29 million hash evaluations/sec |
| Theoretical hash matrix memory reduction | 98.36% |
| CPU/GPU MinHash signature equality | 100% |
| Verified duplicate candidate pairs | 7/7 |
| Highest sampled VRAM across major experiments | 510.71 MiB |
| Validated CSV reports | 19 |

All performance measurements were obtained on an NVIDIA GeForce MX250 with 2 GB VRAM.

## Project Objectives

- Understand GPU architecture and CUDA-based numerical computing.
- Implement equivalent CPU and GPU numerical workloads.
- Measure computation speedup and host-device transfer overhead.
- Design memory-bounded GPU processing pipelines.
- Implement adaptive batch sizing and controlled out-of-memory recovery.
- Implement MinHash signature generation from scratch.
- Identify and verify near-duplicate documents.
- Validate numerical correctness and export reproducible experimental results.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12.10 | Core programming language |
| NumPy 2.5.5 | CPU numerical processing |
| CuPy 14.2.0 | GPU numerical processing |
| CUDA 12.9 | GPU computation runtime |
| BLAKE2b | Deterministic shingle hashing |
| MinHash | Approximate Jaccard similarity estimation |
| JSONL | Document storage |
| NPZ | Numerical signature storage |
| CSV | Benchmark and validation reports |
| Git and GitHub | Version control and project delivery |

## System Architecture

```mermaid
flowchart TD
    A[Raw Input Data] --> B[CPU Preprocessing]
    B --> C[Numerical Representation]
    C --> D[CPU Reference Processing]
    C --> E[GPU Memory Safety Check]
    E --> F[Memory-Bounded Batches]
    F --> G[CUDA Computation with CuPy]
    G --> H[GPU Results]
    G -->|Recoverable memory failure| I[Reduce Batch Size]
    I --> E
    D --> J[Correctness Validation]
    H --> J
    J --> K[Performance Analysis]
    K --> L[CSV Reports]
```

## Project Structure

```text
gpu-lab/
├── data/
│   ├── sample_documents.jsonl
│   ├── preprocessed_documents.jsonl
│   ├── hash_coefficients.npz
│   ├── cpu_minhash_signatures.npz
│   └── gpu_minhash_signatures.npz
│
├── results/
│   ├── array_validation.csv
│   ├── elementwise_benchmark.csv
│   ├── scalability_benchmark.csv
│   ├── transfer_benchmark.csv
│   ├── benchmark_summary.csv
│   ├── batch_processing.csv
│   ├── adaptive_batch_processing.csv
│   ├── oom_recovery.csv
│   ├── batch_size_benchmark.csv
│   ├── batching_summary.csv
│   ├── minhash_preprocessing.csv
│   ├── minhash_cpu_signatures.csv
│   ├── minhash_gpu_signatures.csv
│   ├── minhash_similarity_validation.csv
│   ├── minhash_benchmark.csv
│   ├── document_similarity.csv
│   ├── duplicate_candidates.csv
│   ├── minhash_detection_metrics.csv
│   └── minhash_summary.csv
│
├── src/
│   ├── 01_check_gpu.py
│   ├── 02_array_basics.py
│   ├── 03_cpu_vs_gpu.py
│   ├── 04_batching.py
│   └── 05_minhash.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Implementation Modules

### Module 1 — GPU Environment Validation

Source: `src/01_check_gpu.py`

- Detect NVIDIA GPU and compute capability.
- Validate CUDA runtime and driver compatibility.
- Monitor available and allocated GPU memory.
- Execute and validate a basic CUDA computation.
- Verify GPU memory cleanup.

### Module 2 — GPU Array Programming

Source: `src/02_array_basics.py`

- CPU-to-GPU and GPU-to-CPU transfers.
- Vectorized element-wise operations.
- Filtering, sorting, aggregation, and conditional transformations.
- Matrix multiplication and broadcasting.
- Equivalent CPU/GPU transaction transformations.
- Numerical correctness validation.

### Module 3 — CPU vs GPU Benchmarking

Source: `src/03_cpu_vs_gpu.py`

Implemented reusable benchmarking utilities using warm-up executions, repeated measurements, CUDA synchronization, median latency, standard deviation, and speedup calculations.

The benchmark covers element-wise operations, workload scalability, host-to-device transfers, device-to-host transfers, and end-to-end execution.

| Performance Metric | Result |
|---|---:|
| Total benchmark configurations | 23 |
| Maximum element-wise speedup | 3.72× |
| Maximum computation speedup | 18.19× |
| Maximum end-to-end speedup | 2.26× |
| Best end-to-end latency reduction | 55.74% |

The experiments demonstrate that GPU acceleration is workload-dependent. Small workloads may perform better on the CPU because GPU kernel launches and data transfers introduce additional overhead.

Detailed results: [Benchmark Summary](results/benchmark_summary.csv)

### Module 4 — Memory-Efficient Batch Processing

Source: `src/04_batching.py`

Designed a memory-aware GPU processing pipeline with:

- Dynamic GPU memory monitoring.
- Working memory estimation.
- Pre-allocation safety checks.
- Fixed and adaptive batch processing.
- Controlled out-of-memory fault injection.
- Batch size reduction and retry mechanisms.
- Batch continuity and numerical correctness validation.
- Performance and memory optimization.

#### Memory Configuration

| Parameter | Value |
|---|---:|
| Physical GPU memory | Approximately 2 GB |
| CuPy memory pool limit | 512 MiB |
| Application-level GPU memory target | 1024 MiB |
| Safety reserve | 64 MiB |

#### Fixed Batch Processing

Processed 10 million numerical elements in ten batches of one million elements each.

| Metric | Result |
|---|---:|
| CPU execution time | 154.60 ms |
| GPU pipeline time | 125.62 ms |
| Single-run pipeline speedup | 1.23× |
| Highest sampled GPU pool memory | 19.07 MiB |
| Highest sampled VRAM | 430.71 MiB |

#### Adaptive Batch Recovery

Simulated memory allocation failures to verify that the pipeline can reduce batch sizes and retry unprocessed data without introducing missing or duplicated elements.

```text
Initial batch: 1,000,000 elements
       |
Simulated allocation failure
       |
Reduced batch: 500,000 elements
       |
Simulated allocation failure
       |
Reduced batch: 250,000 elements
       |
Successful processing
```

- Processed 2 million elements after simulated failures.
- Successfully recovered after two retries.
- Reduced batch size by 75%.
- Validated batch continuity and CPU/GPU result equality.
- Validated controlled termination when recovery was impossible.

#### Batch Size Optimization

Repeated benchmark experiments over five million elements:

| Batch Size | GPU Median (ms) | Speedup | Sampled Pool (MiB) |
|---:|---:|---:|---:|
| 50,000 | 125.93 | 0.46× | 0.95 |
| 100,000 | 69.84 | 0.82× | 1.91 |
| 250,000 | 58.65 | 0.98× | 4.77 |
| 500,000 | 52.57 | 1.09× | 9.54 |
| 1,000,000 | 49.93 | 1.15× | 19.07 |
| 2,000,000 | 51.92 | 1.11× | 38.15 |

The balanced configuration of 500,000 elements reduced sampled pool memory by approximately 50% compared with the fastest configuration, while increasing median latency by only 5.30%.

Detailed results: [Batching Summary](results/batching_summary.csv)

### Module 5 — GPU-Accelerated MinHash and AI Data Curation

Source: `src/05_minhash.py`

Implemented CPU and GPU MinHash algorithms from scratch to estimate document similarity using deterministic numerical signatures.

#### Data Curation Pipeline

```mermaid
flowchart TD
    A[Raw Text Documents] --> B[Text Normalization]
    B --> C[Tokenization]
    C --> D[Word Shingling]
    D --> E[BLAKE2b Integer Hashing]
    E --> F{Valid Shingle Set?}
    F -->|No| G[Exclude Empty Document]
    F -->|Yes| H[Shared Hash Coefficients]
    H --> I[CPU MinHash - NumPy]
    H --> J[GPU MinHash - CuPy]
    J --> K[Batched Hash Computation]
    K --> L[Minimum Reduction]
    I --> M[Exact Signature Validation]
    L --> M
    M --> N[Pairwise Similarity Estimation]
    N --> O[Duplicate Candidate Detection]
    O --> P[Exact Jaccard Verification]
    P --> Q[Detection Metrics and Reports]
```

#### MinHash Configuration

| Parameter | Value |
|---|---:|
| Hash functions | 128 |
| Random seed | 42 |
| Word shingle size | 2 |
| Prime modulus | 4,294,967,291 |
| Integer data type | uint64 |
| Shingles per batch | 4096 |
| Similarity threshold | 0.50 |

The hash function is defined as:

$$h_i(x) = (a_i x + b_i) \bmod p$$

Each signature position stores the minimum hash value across the document's shingles.

$$S_i(D) = \min_{x \in D} h_i(x)$$

The proportion of matching signature positions approximates Jaccard similarity.

#### MinHash Performance Benchmark

Two warm-up runs and five measured repetitions were used for each configuration.

| Integer Shingles | Hash Evaluations | CPU Median (ms) | GPU Median (ms) | Speedup |
|---:|---:|---:|---:|---:|
| 100 | 12,800 | 0.5725 | 3.0302 | 0.19× |
| 1,000 | 128,000 | 2.8465 | 2.6217 | 1.09× |
| 5,000 | 640,000 | 16.7706 | 4.1002 | 4.09× |
| 20,000 | 2,560,000 | 72.9865 | 9.6017 | 7.60× |
| 50,000 | 6,400,000 | 169.2101 | 17.5919 | 9.62× |
| 100,000 | 12,800,000 | 316.0441 | 29.4106 | 10.75× |
| 250,000 | 32,000,000 | 963.1514 | 64.6091 | 14.91× |

For the largest numerical workload:

- Achieved 14.91× GPU acceleration relative to the implemented NumPy baseline.
- Reduced median execution latency by approximately 93.29%.
- Evaluated approximately 495.29 million hash functions per second, counting each hash application to an integer shingle.
- Maintained exact CPU/GPU signature equality.

GPU timings include numerical data transfers, computation, monitoring, signature retrieval, and cleanup. Text preprocessing is excluded.

#### Memory Optimization

| Metric | Result |
|---|---:|
| Theoretical full hash matrix | 244.14 MiB |
| Batched hash matrix | 4.00 MiB |
| Theoretical matrix allocation reduction | 98.36% |
| Highest sampled CuPy pool allocation | 8.03 MiB |
| Highest sampled MinHash VRAM | 420.71 MiB |

Batched minimum reduction allows partial signatures to be merged without allocating the complete hash matrix.

#### Near-Duplicate Detection

The evaluation dataset contains eight synthetic documents, including seven valid documents and one excluded empty document.

| Metric | Result |
|---|---:|
| Valid document signatures | 7 |
| Matching CPU/GPU signature values | 896/896 |
| CPU/GPU numerical equality | 100% |
| Unique document pairs | 21 |
| Identical shingle pairs | 3 |
| Near-duplicate pairs | 4 |
| Verified candidate pairs | 7 |
| True positives | 7 |
| True negatives | 14 |
| False positives | 0 |
| False negatives | 0 |
| Precision | 100% |
| Recall | 100% |
| Accuracy | 100% |
| F1 score | 1.00 |
| Mean absolute similarity error | 0.008763 |
| Maximum absolute similarity error | 0.092882 |

Detection quality metrics apply only to the synthetic dataset at the selected similarity threshold.

Detailed results:

- [MinHash Benchmark](results/minhash_benchmark.csv)
- [Document Similarity](results/document_similarity.csv)
- [Duplicate Candidates](results/duplicate_candidates.csv)
- [Detection Metrics](results/minhash_detection_metrics.csv)
- [MinHash Summary](results/minhash_summary.csv)

## Hardware and Environment

The project was developed and evaluated using:

| Component | Configuration |
|---|---|
| Operating system | Windows 11 |
| GPU | NVIDIA GeForce MX250 |
| GPU architecture | Pascal |
| Compute capability | 6.1 |
| GPU memory | 2 GB |
| NVIDIA driver | 582.78 |
| CUDA runtime | 12.9 |
| Python | 3.12.10 |

The NVIDIA driver reports CUDA 13.0 compatibility, while the installed CuPy environment uses the CUDA 12.9 runtime. A separate CUDA 13 toolkit is not required.

## Installation

### Prerequisites

- Windows 11 or a compatible operating system.
- Python 3.12.
- An NVIDIA CUDA-capable GPU supported by the selected CuPy/CUDA distribution.
- Compatible NVIDIA graphics driver.
- Git.

### Clone the Repository

```powershell
git clone https://github.com/Ritiika16/gpu-lab.git
cd gpu-lab
```

### Create and Activate a Virtual Environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Validate Installation

```powershell
python -m pip check
nvidia-smi
python src/01_check_gpu.py
```

A CUDA path warning may appear when using pip-installed CUDA components. In the tested environment, the warning was non-blocking and all GPU computations completed successfully.

## Running the Project

Execute the modules sequentially:

```powershell
python src/01_check_gpu.py
python src/02_array_basics.py
python src/03_cpu_vs_gpu.py
python src/04_batching.py
python src/05_minhash.py
```

The scripts generate datasets, numerical signatures, benchmark reports, and validation summaries automatically.

The first execution of a new GPU operation may incur CUDA kernel compilation overhead.

Rerunning benchmark scripts overwrites their corresponding result files with newly measured values.

## Validation Strategy

The project incorporates assertion-based validation throughout its implementation:

- CPU/GPU floating-point correctness.
- Exact integer signature equality.
- Independent scalar MinHash reference.
- Integer overflow boundary checks.
- Deterministic hash coefficient generation.
- Shingle order and repetition invariance.
- Batch continuity and record reconciliation.
- Simulated allocation failure recovery.
- Retry termination.
- Speedup and throughput reconciliation.
- CSV, JSONL, and NPZ export validation.
- GPU memory cleanup verification.

## Key Engineering Findings

1. GPU acceleration is not universally faster than CPU execution.
2. Host-device data transfers can significantly reduce end-to-end speedup.
3. Batch sizing involves a trade-off between throughput and memory consumption.
4. Adaptive batch reduction can provide controlled recovery from resource constraints.
5. Batched minimum reduction bounds MinHash working memory as shingle counts increase.
6. GPU acceleration can preserve exact numerical correctness when integer arithmetic and hash coefficients remain consistent.
7. Approximate similarity scores require appropriate thresholds and exact verification.

## Limitations

- This is a learning-scale implementation evaluated on a consumer-grade GPU.
- Performance measurements are hardware-, workload-, and implementation-dependent.
- GPU memory measurements are sampled observations rather than continuously measured peak allocations.
- The CuPy memory pool limit does not cap all CUDA or system GPU allocations.
- Adaptive recovery was validated through controlled fault injection rather than deliberate physical GPU exhaustion.
- Complete numerical inputs and outputs reside in system RAM; disk-based out-of-core processing is not implemented.
- Text normalization, tokenization, and initial shingle hashing execute on the CPU.
- The MinHash implementation uses a practical affine hash family rather than a perfectly min-wise independent permutation family.
- Hash collisions and approximate similarity errors are possible.
- Near-duplicate detection metrics are based on a small synthetic dataset.
- Pairwise document comparison has quadratic complexity.
- Locality-Sensitive Hashing and distributed candidate indexing are not implemented.
- Duplicate candidates are detected and verified, not automatically deleted.

## Future Enhancements

- Locality-Sensitive Hashing for scalable candidate generation.
- GPU kernel fusion and custom CUDA kernels.
- Asynchronous host-device transfers.
- CUDA stream-based execution.
- Disk-based out-of-core processing.
- Automated testing and CI/CD.
- Larger real-world document dataset evaluation.
- Multi-GPU and distributed processing.

## Conclusion

GPU Lab demonstrates the application of GPU computing to numerical data processing and AI data curation through reproducible experiments, resource-aware processing, deterministic MinHash signatures, and validated near-duplicate detection.

The project emphasizes computational correctness, performance measurement, memory efficiency, and fault-tolerant engineering rather than acceleration alone.



## Performance Visualizations

The following charts are generated automatically from the
validated CSV benchmark reports using Matplotlib.

### MinHash GPU Speedup

![MinHash Speedup](docs/charts/minhash_speedup.png)

### CPU vs GPU MinHash Latency

![MinHash Latency](docs/charts/minhash_latency.png)

### Memory Scalability

![MinHash Memory Scalability](docs/charts/minhash_memory_scalability.png)

### Batch Size Optimization

![Batch Size Optimization](docs/charts/batch_size_optimization.png)

### Document Similarity Heatmap

![Document Similarity](docs/charts/document_similarity_heatmap.png)

### Host-Device Transfer Overhead

![GPU Transfer Overhead](docs/charts/gpu_transfer_overhead.png)

### Regenerate Visualizations

Run the following command after generating the benchmark reports:

```powershell
python src/06_visualize_results.py
```

All visualizations are derived from experimental CSV results.
Performance values may vary between benchmark executions.
