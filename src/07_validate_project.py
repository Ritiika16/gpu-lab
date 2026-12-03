
import csv
import json
import ast
from pathlib import Path

import numpy as np
import matplotlib.image as mpimg


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
CHARTS_DIR = PROJECT_ROOT / "docs" / "charts"

PASSED = 0
FAILED = 0


# ============================================================
# VALIDATION UTILITIES
# ============================================================

def check(condition, description):

    global PASSED, FAILED

    if condition:

        PASSED += 1

        print(f"[PASS] {description}")

    else:

        FAILED += 1

        print(f"[FAIL] {description}")


def load_csv(filename):

    with (RESULTS_DIR / filename).open(
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def load_jsonl(filename):

    with (DATA_DIR / filename).open(
        "r",
        encoding="utf-8"
    ) as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


# ============================================================
# PROJECT STRUCTURE VALIDATION
# ============================================================

def validate_project_structure():

    print("\nPROJECT STRUCTURE")
    print("-" * 75)

    required_files = [
        "README.md",
        ".gitignore",
        "requirements.txt",
        "src/01_check_gpu.py",
        "src/02_array_basics.py",
        "src/03_cpu_vs_gpu.py",
        "src/04_batching.py",
        "src/05_minhash.py",
        "src/06_visualize_results.py",
        "src/07_validate_project.py",
        "data/sample_documents.jsonl",
        "data/preprocessed_documents.jsonl",
        "data/hash_coefficients.npz",
        "data/cpu_minhash_signatures.npz",
        "data/gpu_minhash_signatures.npz"
    ]

    for filename in required_files:

        path = PROJECT_ROOT / filename

        check(
            path.is_file()
            and path.stat().st_size > 0,
            filename
        )


# ============================================================
# PYTHON SOURCE VALIDATION
# ============================================================

def validate_python_sources():

    print("\nPYTHON SOURCE VALIDATION")
    print("-" * 75)

    source_files = sorted(
        SRC_DIR.glob("*.py")
    )

    check(
        len(source_files) == 7,
        "Seven Python source files available"
    )

    for path in source_files:

        try:

            ast.parse(
                path.read_text(encoding="utf-8-sig")
            )

            check(
                True,
                f"{path.name} syntax"
            )

        except SyntaxError as error:

            check(
                False,
                f"{path.name}: {error}"
            )


# ============================================================
# CSV REPORT VALIDATION
# ============================================================

def validate_csv_reports():

    print("\nCSV REPORT VALIDATION")
    print("-" * 75)

    expected_reports = {
        "array_validation.csv",
        "elementwise_benchmark.csv",
        "scalability_benchmark.csv",
        "transfer_benchmark.csv",
        "benchmark_summary.csv",
        "batch_processing.csv",
        "adaptive_batch_processing.csv",
        "oom_recovery.csv",
        "batch_size_benchmark.csv",
        "batching_summary.csv",
        "minhash_preprocessing.csv",
        "minhash_cpu_signatures.csv",
        "minhash_gpu_signatures.csv",
        "minhash_similarity_validation.csv",
        "minhash_benchmark.csv",
        "document_similarity.csv",
        "duplicate_candidates.csv",
        "minhash_detection_metrics.csv",
        "minhash_summary.csv"
    }

    observed_reports = {
        path.name
        for path in RESULTS_DIR.glob("*.csv")
    }

    check(
        observed_reports == expected_reports,
        "All 19 expected CSV reports available"
    )

    for filename in sorted(expected_reports):

        records = load_csv(filename)

        check(
            len(records) > 0,
            f"{filename}: {len(records)} records"
        )

    expected_counts = {
        "elementwise_benchmark.csv": 5,
        "scalability_benchmark.csv": 14,
        "transfer_benchmark.csv": 4,
        "batch_processing.csv": 10,
        "adaptive_batch_processing.csv": 8,
        "oom_recovery.csv": 2,
        "batch_size_benchmark.csv": 6,
        "minhash_preprocessing.csv": 8,
        "minhash_cpu_signatures.csv": 7,
        "minhash_gpu_signatures.csv": 7,
        "minhash_similarity_validation.csv": 5,
        "minhash_benchmark.csv": 7,
        "document_similarity.csv": 21,
        "duplicate_candidates.csv": 7,
        "minhash_detection_metrics.csv": 16,
        "minhash_summary.csv": 46
    }

    for filename, expected_count in expected_counts.items():

        actual_count = len(
            load_csv(filename)
        )

        check(
            actual_count == expected_count,
            f"{filename}: row count "
            f"{actual_count}/{expected_count}"
        )


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_datasets():

    print("\nDATASET VALIDATION")
    print("-" * 75)

    raw_documents = load_jsonl(
        "sample_documents.jsonl"
    )

    processed_documents = load_jsonl(
        "preprocessed_documents.jsonl"
    )

    check(
        len(raw_documents) == 8,
        "Eight raw documents"
    )

    check(
        len(processed_documents) == 8,
        "Eight preprocessed documents"
    )

    valid = [
        row for row in processed_documents
        if row["status"] == "VALID"
    ]

    rejected = [
        row for row in processed_documents
        if row["status"] != "VALID"
    ]

    check(
        len(valid) == 7,
        "Seven valid documents"
    )

    check(
        len(rejected) == 1,
        "One excluded document"
    )

    check(
        sum(
            len(row["integer_shingles"])
            for row in processed_documents
        ) == 50,
        "50 integer shingles"
    )

    raw_ids = {
        row["document_id"]
        for row in raw_documents
    }

    processed_ids = {
        row["document_id"]
        for row in processed_documents
    }

    check(
        raw_ids == processed_ids,
        "Document ID reconciliation"
    )

    return {
        row["document_id"]
        for row in valid
    }


# ============================================================
# SIGNATURE VALIDATION
# ============================================================

def validate_minhash_signatures(valid_ids):

    print("\nMINHASH SIGNATURE VALIDATION")
    print("-" * 75)

    with np.load(
        DATA_DIR / "hash_coefficients.npz",
        allow_pickle=False
    ) as coefficients:

        check(
            coefficients["a"].shape == (128,),
            "128 hash coefficients A"
        )

        check(
            coefficients["b"].shape == (128,),
            "128 hash coefficients B"
        )

        prime = int(
            coefficients["prime"].item()
        )

        check(
            prime == 4_294_967_291,
            "Shared prime modulus"
        )

        check(
            int(coefficients["seed"].item()) == 42,
            "Deterministic random seed"
        )

    matching = 0
    total = 0

    with np.load(
        DATA_DIR / "cpu_minhash_signatures.npz",
        allow_pickle=False
    ) as cpu:

        with np.load(
            DATA_DIR / "gpu_minhash_signatures.npz",
            allow_pickle=False
        ) as gpu:

            check(
                set(cpu.files) == valid_ids,
                "CPU signature document coverage"
            )

            check(
                set(gpu.files) == valid_ids,
                "GPU signature document coverage"
            )

            for document_id in sorted(valid_ids):

                cpu_signature = cpu[document_id]
                gpu_signature = gpu[document_id]

                check(
                    cpu_signature.shape == (128,)
                    and gpu_signature.shape == (128,),
                    f"{document_id}: signature shape"
                )

                check(
                    cpu_signature.dtype == np.uint64
                    and gpu_signature.dtype == np.uint64,
                    f"{document_id}: integer dtype"
                )

                check(
                    np.array_equal(
                        cpu_signature,
                        gpu_signature
                    ),
                    f"{document_id}: exact CPU/GPU equality"
                )

                matching += int(
                    np.count_nonzero(
                        cpu_signature == gpu_signature
                    )
                )

                total += cpu_signature.size

    check(
        total == 896,
        "896 total signature values"
    )

    check(
        matching == total == 896,
        "896/896 CPU/GPU signature values match"
    )


# ============================================================
# PERFORMANCE RECONCILIATION
# ============================================================

def validate_performance():

    print("\nPERFORMANCE RECONCILIATION")
    print("-" * 75)

    benchmark = load_csv(
        "minhash_benchmark.csv"
    )

    expected_sizes = {
        100,
        1_000,
        5_000,
        20_000,
        50_000,
        100_000,
        250_000
    }

    check(
        {
            int(row["shingle_count"])
            for row in benchmark
        } == expected_sizes,
        "All seven MinHash workload configurations"
    )

    for row in benchmark:

        shingles = int(
            row["shingle_count"]
        )

        hashes = int(
            row["hash_functions"]
        )

        cpu_ms = float(
            row["cpu_median_ms"]
        )

        gpu_ms = float(
            row["gpu_median_ms"]
        )

        speedup = float(
            row["speedup"]
        )

        check(
            np.isclose(
                cpu_ms / gpu_ms,
                speedup
            ),
            f"{shingles:,} shingles: speedup reconciliation"
        )

        check(
            int(row["hash_computations"])
            == shingles * hashes,
            f"{shingles:,} shingles: computation count"
        )

        check(
            np.isclose(
                shingles * hashes / (gpu_ms / 1000),
                float(row["gpu_hashes_per_second"])
            ),
            f"{shingles:,} shingles: throughput reconciliation"
        )

        check(
            float(row["highest_gpu_memory_mib"])
            <= 1024,
            f"{shingles:,} shingles: sampled VRAM target"
        )

        check(
            float(row["highest_pool_memory_mib"])
            <= 512,
            f"{shingles:,} shingles: pool allocation limit"
        )

    best = max(
        benchmark,
        key=lambda row: float(row["speedup"])
    )

    print(
        "\nBest Recorded MinHash Speedup:",
        f"{float(best['speedup']):.4f}x"
    )

    print(
        "Best Workload:",
        best["shingle_count"],
        "shingles"
    )


# ============================================================
# DETECTION VALIDATION
# ============================================================

def validate_detection():

    print("\nDETECTION VALIDATION")
    print("-" * 75)

    pairs = load_csv(
        "document_similarity.csv"
    )

    candidates = load_csv(
        "duplicate_candidates.csv"
    )

    unique_pairs = {
        tuple(sorted([
            row["document_a"],
            row["document_b"]
        ]))
        for row in pairs
    }

    check(
        len(pairs) == len(unique_pairs) == 21,
        "21 unique document pairs"
    )

    check(
        len(candidates) == 7,
        "Seven detected candidate pairs"
    )

    check(
        all(
            float(row["exact_jaccard"]) >= 0.50
            for row in candidates
        ),
        "All candidate pairs verified"
    )

    check(
        all(
            float(row["cpu_minhash_similarity"])
            == float(row["gpu_minhash_similarity"])
            for row in pairs
        ),
        "CPU/GPU similarity equality across all pairs"
    )

    tp = tn = fp = fn = 0

    for row in pairs:

        threshold = float(row["threshold"])

        actual = (
            float(row["exact_jaccard"])
            >= threshold
        )

        predicted = (
            float(row["gpu_minhash_similarity"])
            >= threshold
        )

        if actual and predicted:
            tp += 1

        elif not actual and not predicted:
            tn += 1

        elif not actual and predicted:
            fp += 1

        else:
            fn += 1

    check(
        (tp, tn, fp, fn) == (7, 14, 0, 0),
        "Confusion matrix reconciliation"
    )

    print(
        f"TP: {tp} | TN: {tn} | "
        f"FP: {fp} | FN: {fn}"
    )


# ============================================================
# CHART AND README VALIDATION
# ============================================================

def validate_documentation():

    print("\nDOCUMENTATION AND CHART VALIDATION")
    print("-" * 75)

    chart_files = [
        "minhash_speedup.png",
        "minhash_latency.png",
        "minhash_memory_scalability.png",
        "batch_size_optimization.png",
        "document_similarity_heatmap.png",
        "gpu_transfer_overhead.png"
    ]

    readme = (
        PROJECT_ROOT / "README.md"
    ).read_text(encoding="utf-8-sig")

    for filename in chart_files:

        path = CHARTS_DIR / filename

        check(
            path.is_file()
            and path.stat().st_size > 0,
            f"{filename}: file exists"
        )

        if path.is_file():

            image = mpimg.imread(path)

            check(
                image.size > 0
                and image.ndim in (2, 3),
                f"{filename}: readable image"
            )

        check(
            f"docs/charts/{filename}" in readme,
            f"{filename}: referenced in README"
        )

    check(
        len(list(CHARTS_DIR.glob("*.png"))) == 6,
        "Six performance visualization files"
    )

    requirements = (
        PROJECT_ROOT / "requirements.txt"
    ).read_text(encoding="utf-8-sig")

    check(
        "numpy==2.5.5" in requirements,
        "NumPy version pinned"
    )

    check(
        "cupy-cuda12x[ctk]==14.2.0"
        in requirements,
        "CuPy version pinned"
    )

    check(
        "matplotlib==" in requirements,
        "Matplotlib version pinned"
    )

    gitignore = (
        PROJECT_ROOT / ".gitignore"
    ).read_text(encoding="utf-8-sig")

    check(
        ".venv/" in gitignore.splitlines(),
        "Virtual environment exclusion configured"
    )

    check(
        "__pycache__/" in gitignore.splitlines(),
        "Python cache exclusion configured"
    )


# ============================================================
# MAIN RELEASE VALIDATION
# ============================================================

def main():

    print("=" * 85)
    print("GPU LAB - FINAL PROJECT VALIDATION")
    print("=" * 85)

    validate_project_structure()

    validate_python_sources()

    validate_csv_reports()

    valid_ids = validate_datasets()

    validate_minhash_signatures(
        valid_ids
    )

    validate_performance()

    validate_detection()

    validate_documentation()

    print("\n" + "=" * 85)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 85)

    print("Total Checks:", PASSED + FAILED)
    print("Passed Checks:", PASSED)
    print("Failed Checks:", FAILED)

    if FAILED:

        print("STEP 6.4: FAILED")

        raise SystemExit(1)

    print("STEP 6.4: PASSED")
    print("PROJECT ARTIFACT VALIDATION: PASSED")
    print("READY FOR GITHUB DELIVERY")

    print("=" * 85)


if __name__ == "__main__":

    main()
