
import re
import hashlib
import json
from pathlib import Path

import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SHINGLE_SIZE = 2

# Prime modulus used for later MinHash operations
PRIME = 4_294_967_291


# ============================================================
# SAMPLE DOCUMENT DATASET
# ============================================================

DOCUMENTS = [
    {
        "document_id": "DOC001",
        "text": (
            "Data engineering builds reliable "
            "and scalable data pipelines."
        )
    },
    {
        "document_id": "DOC002",
        "text": (
            "Data engineering builds reliable "
            "and scalable data pipelines."
        )
    },
    {
        "document_id": "DOC003",
        "text": (
            "Data engineering builds efficient "
            "and scalable data pipelines."
        )
    },
    {
        "document_id": "DOC004",
        "text": (
            "The solar system contains planets "
            "and other celestial objects."
        )
    },
    {
        "document_id": "DOC005",
        "text": (
            "DATA ENGINEERING BUILDS RELIABLE "
            "AND SCALABLE DATA PIPELINES!"
        )
    },
    {
        "document_id": "DOC006",
        "text": (
            "Apache Spark processes large datasets "
            "using distributed computing."
        )
    },
    {
        "document_id": "DOC007",
        "text": (
            "Apache Spark processes massive datasets "
            "using distributed computing."
        )
    },
    {
        "document_id": "DOC008",
        "text": ""
    }
]


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    if not isinstance(text, str):
        raise TypeError("Document text must be a string.")

    # Unicode-aware case normalization
    text = text.casefold()

    # Replace punctuation with spaces
    text = re.sub(r"[^\w\s]", " ", text)

    # Normalize repeated whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize_text(text):

    normalized_text = normalize_text(text)

    if not normalized_text:
        return []

    return normalized_text.split()


# ============================================================
# WORD SHINGLING
# ============================================================

def generate_shingles(tokens, shingle_size=SHINGLE_SIZE):

    if shingle_size <= 0:
        raise ValueError("Shingle size must be positive.")

    if len(tokens) < shingle_size:
        return set()

    shingles = {
        " ".join(tokens[index:index + shingle_size])

        for index in range(
            len(tokens) - shingle_size + 1
        )
    }

    return shingles


# ============================================================
# DETERMINISTIC INTEGER HASHING
# ============================================================

def hash_shingle(shingle):

    if not isinstance(shingle, str):
        raise TypeError("Shingle must be a string.")

    # Generate stable 64-bit digest
    digest = hashlib.blake2b(
        shingle.encode("utf-8"),
        digest_size=8
    ).digest()

    integer_hash = int.from_bytes(
        digest,
        byteorder="little",
        signed=False
    )

    # Restrict values to the MinHash modulus range
    return integer_hash % PRIME


# ============================================================
# CONVERT SHINGLES TO INTEGER ARRAY
# ============================================================

def encode_shingles(shingles):

    hashed_values = {
        hash_shingle(shingle)
        for shingle in shingles
    }

    return np.array(
        sorted(hashed_values),
        dtype=np.uint64
    )


# ============================================================
# DOCUMENT PREPROCESSING PIPELINE
# ============================================================

def preprocess_document(document):

    document_id = document["document_id"]
    raw_text = document["text"]

    normalized = normalize_text(raw_text)

    tokens = tokenize_text(raw_text)

    shingles = generate_shingles(
        tokens,
        SHINGLE_SIZE
    )

    integer_shingles = encode_shingles(
        shingles
    )

    status = (
        "VALID"
        if integer_shingles.size > 0
        else "EMPTY_OR_TOO_SHORT"
    )

    return {
        "document_id": document_id,
        "raw_text": raw_text,
        "normalized_text": normalized,
        "tokens": tokens,
        "shingles": sorted(shingles),
        "integer_shingles": integer_shingles,
        "token_count": len(tokens),
        "shingle_count": len(shingles),
        "hashed_shingle_count": integer_shingles.size,
        "status": status
    }


# ============================================================
# JACCARD SIMILARITY - EXACT CPU REFERENCE
# ============================================================

def jaccard_similarity(set_a, set_b):

    set_a = set(set_a)
    set_b = set(set_b)

    union = set_a | set_b

    # Empty documents are excluded from similarity analysis
    if not union:
        raise ValueError(
            "Similarity is undefined for two empty sets."
        )

    intersection = set_a & set_b

    return len(intersection) / len(union)


# ============================================================
# SAVE PREPROCESSED DATASET
# ============================================================

def save_preprocessed_documents(records):

    output_path = DATA_DIR / "preprocessed_documents.jsonl"

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            serializable_record = dict(record)

            serializable_record["integer_shingles"] = (
                record["integer_shingles"].tolist()
            )

            file.write(
                json.dumps(
                    serializable_record,
                    ensure_ascii=False
                ) + "\n"
            )

    print(f"Preprocessed dataset saved: {output_path}")

    return output_path


# ============================================================
# VALIDATION
# ============================================================

def run_preprocessing_test():

    print("=" * 80)
    print("STEP 5.1 - DOCUMENT PREPROCESSING AND SHINGLING")
    print("=" * 80)

    print(f"Shingle Size : {SHINGLE_SIZE}")
    print(f"Prime Modulus: {PRIME:,}")
    print("Hash Algorithm: BLAKE2b (64-bit digest)")
    print("Integer Data Type: uint64")

    # Save original sample dataset
    raw_path = DATA_DIR / "sample_documents.jsonl"

    with raw_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for document in DOCUMENTS:

            file.write(
                json.dumps(document) + "\n"
            )

    print(f"\nRaw Dataset: {raw_path}")

    records = []

    # ========================================================
    # PREPROCESS EACH DOCUMENT
    # ========================================================

    for document in DOCUMENTS:

        record = preprocess_document(document)

        records.append(record)

        print("\n" + "-" * 70)
        print("DOCUMENT:", record["document_id"])
        print("-" * 70)

        print("Original Text:", record["raw_text"])

        print(
            "Normalized:",
            record["normalized_text"]
        )

        print("Tokens:", record["tokens"])

        print("Shingles:", record["shingles"])

        print(
            "Integer Shingles:",
            record["integer_shingles"]
        )

        print("Token Count:", record["token_count"])

        print("Shingle Count:", record["shingle_count"])

        print(
            "Hashed Shingle Count:",
            record["hashed_shingle_count"]
        )

        print("Status:", record["status"])

    document_map = {
        record["document_id"]: record
        for record in records
    }

    # ========================================================
    # VALIDATION 1 - DETERMINISTIC HASHING
    # ========================================================

    print("\nVALIDATION TESTS")
    print("-" * 70)

    first_hash = hash_shingle("data engineering")
    second_hash = hash_shingle("data engineering")

    assert first_hash == second_hash

    for record in records:

        hashes = record["integer_shingles"]

        assert hashes.dtype == np.uint64

        assert np.all(hashes < PRIME)

        assert len(hashes) == len(np.unique(hashes))

    print("Deterministic Hash Validation: PASSED")
    print("Integer Range Validation: PASSED")
    print("Unique Hash Validation: PASSED")

    # ========================================================
    # VALIDATION 2 - EXACT DUPLICATES
    # ========================================================

    np.testing.assert_array_equal(
        document_map["DOC001"]["integer_shingles"],
        document_map["DOC002"]["integer_shingles"]
    )

    print("Exact Duplicate Validation: PASSED")

    # ========================================================
    # VALIDATION 3 - NORMALIZATION
    # ========================================================

    np.testing.assert_array_equal(
        document_map["DOC001"]["integer_shingles"],
        document_map["DOC005"]["integer_shingles"]
    )

    print("Text Normalization Validation: PASSED")

    # ========================================================
    # VALIDATION 4 - EMPTY DOCUMENT
    # ========================================================

    assert (
        document_map["DOC008"]["status"]
        == "EMPTY_OR_TOO_SHORT"
    )

    assert (
        document_map["DOC008"]["integer_shingles"].size
        == 0
    )

    print("Empty Document Validation: PASSED")

    # ========================================================
    # VALIDATION 5 - EXACT JACCARD SIMILARITY
    # ========================================================

    print("\nEXACT JACCARD SIMILARITY")
    print("-" * 70)

    document_pairs = [
        ("DOC001", "DOC002"),
        ("DOC001", "DOC003"),
        ("DOC001", "DOC004"),
        ("DOC001", "DOC005"),
        ("DOC006", "DOC007")
    ]

    similarity_records = []

    for first_id, second_id in document_pairs:

        first_shingles = document_map[first_id]["shingles"]
        second_shingles = document_map[second_id]["shingles"]

        score = jaccard_similarity(
            first_shingles,
            second_shingles
        )

        similarity_records.append({
            "document_a": first_id,
            "document_b": second_id,
            "jaccard_similarity": score
        })

        print(
            f"{first_id} vs {second_id}: "
            f"{score:.6f} ({score * 100:.2f}%)"
        )

    scores = {
        (row["document_a"], row["document_b"]):
            row["jaccard_similarity"]

        for row in similarity_records
    }

    assert scores[("DOC001", "DOC002")] == 1.0
    assert scores[("DOC001", "DOC005")] == 1.0

    assert 0 < scores[("DOC001", "DOC003")] < 1

    assert scores[("DOC001", "DOC004")] == 0

    assert 0 < scores[("DOC006", "DOC007")] < 1

    print("Jaccard Similarity Validation: PASSED")

    # ========================================================
    # SAVE AND VERIFY DATASET
    # ========================================================

    print("\nDATASET EXPORT")
    print("-" * 70)

    output_path = save_preprocessed_documents(records)

    with output_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        exported_records = [
            json.loads(line)
            for line in file
        ]

    assert len(exported_records) == len(records)

    for original, exported in zip(
        records,
        exported_records
    ):

        assert (
            original["document_id"]
            == exported["document_id"]
        )

        assert (
            original["integer_shingles"].tolist()
            == exported["integer_shingles"]
        )

    print("Dataset Export Validation: PASSED")

    # ========================================================
    # PREPROCESSING SUMMARY
    # ========================================================

    valid_records = [
        record for record in records
        if record["status"] == "VALID"
    ]

    rejected_records = [
        record for record in records
        if record["status"] != "VALID"
    ]

    print("\nPREPROCESSING SUMMARY")
    print("-" * 70)

    print("Total Documents:", len(records))

    print("Valid Documents:", len(valid_records))

    print("Rejected Documents:", len(rejected_records))

    print(
        "Total Unique Shingles Across Documents:",
        sum(
            record["shingle_count"]
            for record in records
        )
    )

    print(
        "Total Integer Shingles:",
        sum(
            record["hashed_shingle_count"]
            for record in records
        )
    )

    print(
        "Total Integer Array Memory:",
        sum(
            record["integer_shingles"].nbytes
            for record in records
        ),
        "bytes"
    )

    assert len(records) == 8
    assert len(valid_records) == 7
    assert len(rejected_records) == 1

    print("\n" + "=" * 80)
    print("STEP 5.1: PASSED")
    print("=" * 80)

    return records, similarity_records


if __name__ == "__main__":

    preprocessed_records, exact_similarity_records = (
        run_preprocessing_test()
    )


# ============================================================
# STEP 5.2 - CPU MINHASH SIGNATURE GENERATION
# ============================================================

import time


# ============================================================
# MINHASH CONFIGURATION
# ============================================================

NUM_HASH_FUNCTIONS = 128
HASH_SEED = 42
SHINGLE_BATCH_SIZE = 4096


# ============================================================
# GENERATE DETERMINISTIC HASH COEFFICIENTS
# ============================================================

def generate_hash_coefficients(
    num_hashes=NUM_HASH_FUNCTIONS,
    seed=HASH_SEED
):

    if num_hashes <= 0:
        raise ValueError(
            "Number of hash functions must be positive."
        )

    rng = np.random.default_rng(seed)

    # Nonzero coefficients
    coefficients_a = rng.integers(
        1,
        PRIME,
        size=num_hashes,
        dtype=np.uint64
    )

    coefficients_b = rng.integers(
        0,
        PRIME,
        size=num_hashes,
        dtype=np.uint64
    )

    return coefficients_a, coefficients_b


# ============================================================
# VALIDATE MINHASH INPUTS
# ============================================================

def validate_minhash_inputs(
    integer_shingles,
    coefficients_a,
    coefficients_b
):

    if integer_shingles.ndim != 1:
        raise ValueError(
            "Shingles must be one-dimensional."
        )

    if integer_shingles.dtype != np.uint64:
        raise TypeError(
            "Integer shingles must use uint64."
        )

    if integer_shingles.size == 0:
        raise ValueError(
            "Cannot generate signature for empty shingles."
        )

    if np.any(integer_shingles >= PRIME):
        raise ValueError(
            "Integer shingles exceed modulus range."
        )

    if (
        coefficients_a.ndim != 1
        or coefficients_b.ndim != 1
    ):
        raise ValueError(
            "Hash coefficients must be one-dimensional."
        )

    if coefficients_a.shape != coefficients_b.shape:
        raise ValueError(
            "Hash coefficient shapes must match."
        )

    if coefficients_a.size == 0:
        raise ValueError(
            "Hash coefficients cannot be empty."
        )

    if (
        coefficients_a.dtype != np.uint64
        or coefficients_b.dtype != np.uint64
    ):
        raise TypeError(
            "Hash coefficients must use uint64."
        )

    if np.any(coefficients_a == 0):
        raise ValueError(
            "Coefficient A must be nonzero."
        )

    if (
        np.any(coefficients_a >= PRIME)
        or np.any(coefficients_b >= PRIME)
    ):
        raise ValueError(
            "Hash coefficients exceed modulus range."
        )


# ============================================================
# CPU MINHASH IMPLEMENTATION
# ============================================================

def minhash_cpu(
    integer_shingles,
    coefficients_a,
    coefficients_b,
    shingle_batch_size=SHINGLE_BATCH_SIZE
):

    validate_minhash_inputs(
        integer_shingles,
        coefficients_a,
        coefficients_b
    )

    if shingle_batch_size <= 0:
        raise ValueError(
            "Shingle batch size must be positive."
        )

    num_hashes = coefficients_a.size

    # Initialize with a value larger than every valid hash
    signature = np.full(
        num_hashes,
        PRIME,
        dtype=np.uint64
    )

    modulus = np.uint64(PRIME)

    # Process shingles in smaller chunks
    for start in range(
        0,
        integer_shingles.size,
        shingle_batch_size
    ):

        end = min(
            start + shingle_batch_size,
            integer_shingles.size
        )

        shingle_batch = integer_shingles[start:end]

        # Broadcasting:
        # coefficients: (num_hashes, 1)
        # shingles:     (1, num_shingles)

        hash_matrix = (
            coefficients_a[:, None]
            * shingle_batch[None, :]
            + coefficients_b[:, None]
        ) % modulus

        # Minimum hash value for each hash function
        batch_minimum = np.min(
            hash_matrix,
            axis=1
        )

        # Merge partial signatures
        np.minimum(
            signature,
            batch_minimum,
            out=signature
        )

        del hash_matrix
        del batch_minimum

    return signature


# ============================================================
# INDEPENDENT SCALAR REFERENCE
# ============================================================

def minhash_scalar_reference(
    integer_shingles,
    coefficients_a,
    coefficients_b
):

    validate_minhash_inputs(
        integer_shingles,
        coefficients_a,
        coefficients_b
    )

    values = [
        int(value)
        for value in integer_shingles
    ]

    signature = []

    for a, b in zip(
        coefficients_a,
        coefficients_b
    ):

        minimum_hash = min(
            (
                int(a) * value + int(b)
            ) % PRIME

            for value in values
        )

        signature.append(minimum_hash)

    return np.array(
        signature,
        dtype=np.uint64
    )


# ============================================================
# ESTIMATED JACCARD SIMILARITY
# ============================================================

def minhash_similarity(signature_a, signature_b):

    if signature_a.shape != signature_b.shape:
        raise ValueError(
            "Signature shapes must match."
        )

    if signature_a.ndim != 1:
        raise ValueError(
            "Signatures must be one-dimensional."
        )

    if signature_a.size == 0:
        raise ValueError(
            "Signatures cannot be empty."
        )

    matching_positions = np.count_nonzero(
        signature_a == signature_b
    )

    return matching_positions / signature_a.size


# ============================================================
# CPU MINHASH VALIDATION
# ============================================================

def run_cpu_minhash_test(
    preprocessed_records,
    exact_similarity_records
):

    print("\n" + "=" * 80)
    print("STEP 5.2 - CPU MINHASH SIGNATURE GENERATION")
    print("=" * 80)

    print(f"Hash Functions: {NUM_HASH_FUNCTIONS}")
    print(f"Random Seed   : {HASH_SEED}")
    print(f"Prime Modulus : {PRIME:,}")
    print(f"Shingle Batch : {SHINGLE_BATCH_SIZE:,}")

    coefficients_a, coefficients_b = (
        generate_hash_coefficients()
    )

    # ========================================================
    # HASH COEFFICIENT VALIDATION
    # ========================================================

    repeat_a, repeat_b = generate_hash_coefficients()

    np.testing.assert_array_equal(
        coefficients_a,
        repeat_a
    )

    np.testing.assert_array_equal(
        coefficients_b,
        repeat_b
    )

    assert np.all(coefficients_a > 0)
    assert np.all(coefficients_a < PRIME)
    assert np.all(coefficients_b < PRIME)

    print("\nHash Coefficient Validation: PASSED")

    # Save coefficients for later CPU/GPU reuse
    coefficient_path = DATA_DIR / "hash_coefficients.npz"

    np.savez(
        coefficient_path,
        a=coefficients_a,
        b=coefficients_b,
        prime=np.uint64(PRIME),
        seed=np.int64(HASH_SEED)
    )

    # ========================================================
    # GENERATE DOCUMENT SIGNATURES
    # ========================================================

    signatures = {}
    signature_records = []

    total_elapsed_ms = 0

    print("\nCPU SIGNATURE GENERATION")
    print("-" * 70)

    for record in preprocessed_records:

        document_id = record["document_id"]

        if record["status"] != "VALID":

            print(
                f"{document_id}: SKIPPED "
                "(empty or insufficient shingles)"
            )

            continue

        integer_shingles = record[
            "integer_shingles"
        ]

        start_time = time.perf_counter()

        signature = minhash_cpu(
            integer_shingles,
            coefficients_a,
            coefficients_b
        )

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        total_elapsed_ms += elapsed_ms

        # Independent scalar implementation
        scalar_signature = minhash_scalar_reference(
            integer_shingles,
            coefficients_a,
            coefficients_b
        )

        np.testing.assert_array_equal(
            signature,
            scalar_signature
        )

        assert signature.shape == (
            NUM_HASH_FUNCTIONS,
        )

        assert signature.dtype == np.uint64
        assert np.all(signature < PRIME)

        signatures[document_id] = signature

        signature_records.append({
            "document_id": document_id,
            "shingle_count": integer_shingles.size,
            "signature_length": signature.size,
            "signature_bytes": signature.nbytes,
            "cpu_elapsed_ms": elapsed_ms,
            "validation": "PASSED"
        })

        print(f"\nDocument: {document_id}")
        print(f"Shingles: {integer_shingles.size}")
        print(f"Signature Length: {signature.size}")

        print(
            "First 8 Signature Values:",
            signature[:8]
        )

        print(
            f"CPU Time: {elapsed_ms:.6f} ms"
        )

        print("Scalar Reference Validation: PASSED")

    # ========================================================
    # EXACT DUPLICATE VALIDATION
    # ========================================================

    print("\nSIGNATURE VALIDATION")
    print("-" * 70)

    np.testing.assert_array_equal(
        signatures["DOC001"],
        signatures["DOC002"]
    )

    np.testing.assert_array_equal(
        signatures["DOC001"],
        signatures["DOC005"]
    )

    print("Exact Duplicate Signatures: PASSED")
    print("Normalized Duplicate Signatures: PASSED")

    assert "DOC008" not in signatures

    print("Empty Document Exclusion: PASSED")

    # ========================================================
    # ORDER AND DUPLICATE INVARIANCE
    # ========================================================

    original = preprocessed_records[0][
        "integer_shingles"
    ]

    shuffled = original[::-1].copy()

    repeated = np.concatenate([
        original,
        original
    ])

    shuffled_signature = minhash_cpu(
        shuffled,
        coefficients_a,
        coefficients_b
    )

    repeated_signature = minhash_cpu(
        repeated,
        coefficients_a,
        coefficients_b
    )

    np.testing.assert_array_equal(
        signatures["DOC001"],
        shuffled_signature
    )

    np.testing.assert_array_equal(
        signatures["DOC001"],
        repeated_signature
    )

    print("Shingle Order Invariance: PASSED")
    print("Repeated Shingle Invariance: PASSED")

    # ========================================================
    # BATCHED SIGNATURE VALIDATION
    # ========================================================

    batched_signature = minhash_cpu(
        original,
        coefficients_a,
        coefficients_b,
        shingle_batch_size=3
    )

    np.testing.assert_array_equal(
        signatures["DOC001"],
        batched_signature
    )

    print("Batched Signature Validation: PASSED")

    # ========================================================
    # INTEGER OVERFLOW BOUNDARY VALIDATION
    # ========================================================

    boundary_shingles = np.array(
        [0, 1, PRIME - 1],
        dtype=np.uint64
    )

    boundary_a = np.array(
        [1, PRIME - 1],
        dtype=np.uint64
    )

    boundary_b = np.array(
        [0, PRIME - 1],
        dtype=np.uint64
    )

    boundary_vectorized = minhash_cpu(
        boundary_shingles,
        boundary_a,
        boundary_b
    )

    boundary_scalar = minhash_scalar_reference(
        boundary_shingles,
        boundary_a,
        boundary_b
    )

    np.testing.assert_array_equal(
        boundary_vectorized,
        boundary_scalar
    )

    # Validate the largest possible intermediate directly
    largest_hash = (
        boundary_a[-1] * boundary_shingles[-1]
        + boundary_b[-1]
    )

    expected_largest_hash = (
        (PRIME - 1) * (PRIME - 1)
        + (PRIME - 1)
    )

    assert int(largest_hash) == expected_largest_hash

    print("Integer Overflow Boundary Validation: PASSED")

    # ========================================================
    # ESTIMATED VS EXACT SIMILARITY
    # ========================================================

    print("\nMINHASH SIMILARITY ESTIMATION")
    print("-" * 80)

    print(
        f"{'Document Pair':<25}"
        f"{'Exact':>12}"
        f"{'Estimated':>12}"
        f"{'Abs Error':>12}"
    )

    print("-" * 80)

    similarity_results = []

    for record in exact_similarity_records:

        first_id = record["document_a"]
        second_id = record["document_b"]

        exact_score = record[
            "jaccard_similarity"
        ]

        estimated_score = minhash_similarity(
            signatures[first_id],
            signatures[second_id]
        )

        absolute_error = abs(
            exact_score - estimated_score
        )

        assert 0 <= estimated_score <= 1

        if exact_score == 1.0:
            assert estimated_score == 1.0

        similarity_results.append({
            "document_a": first_id,
            "document_b": second_id,
            "exact_jaccard": exact_score,
            "estimated_jaccard": estimated_score,
            "absolute_error": absolute_error,
            "signature_length": NUM_HASH_FUNCTIONS
        })

        pair_name = f"{first_id} vs {second_id}"

        print(
            f"{pair_name:<25}"
            f"{exact_score:>12.6f}"
            f"{estimated_score:>12.6f}"
            f"{absolute_error:>12.6f}"
        )

    mean_absolute_error = float(
        np.mean([
            record["absolute_error"]
            for record in similarity_results
        ])
    )

    maximum_absolute_error = max(
        record["absolute_error"]
        for record in similarity_results
    )

    print(
        f"\nMean Absolute Error: "
        f"{mean_absolute_error:.6f}"
    )

    print(
        f"Maximum Absolute Error: "
        f"{maximum_absolute_error:.6f}"
    )

    print("Similarity Range Validation: PASSED")

    # ========================================================
    # SAVE CPU SIGNATURES
    # ========================================================

    signature_path = DATA_DIR / "cpu_minhash_signatures.npz"

    np.savez(
        signature_path,
        **signatures
    )

    # Validate saved signatures
    with np.load(
        signature_path,
        allow_pickle=False
    ) as saved:

        assert set(saved.files) == set(signatures)

        for document_id, signature in signatures.items():

            np.testing.assert_array_equal(
                saved[document_id],
                signature
            )

    with np.load(
        coefficient_path,
        allow_pickle=False
    ) as saved:

        np.testing.assert_array_equal(
            saved["a"],
            coefficients_a
        )

        np.testing.assert_array_equal(
            saved["b"],
            coefficients_b
        )

    print("\nDATA EXPORT")
    print("-" * 70)

    print("Hash Coefficients:", coefficient_path)
    print("CPU Signatures:", signature_path)
    print("Export Validation: PASSED")

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    total_signature_memory = sum(
        signature.nbytes
        for signature in signatures.values()
    )

    print("\nCPU MINHASH SUMMARY")
    print("-" * 70)

    print("Valid Signatures:", len(signatures))
    print("Excluded Documents:", 1)

    print(
        "Hash Functions per Document:",
        NUM_HASH_FUNCTIONS
    )

    print(
        "Total Signature Values:",
        len(signatures) * NUM_HASH_FUNCTIONS
    )

    print(
        "Total Signature Memory:",
        total_signature_memory,
        "bytes"
    )

    print(
        f"Total CPU Signature Time: "
        f"{total_elapsed_ms:.6f} ms"
    )

    print(
        f"Mean Absolute Similarity Error: "
        f"{mean_absolute_error:.6f}"
    )

    assert len(signatures) == 7

    print("\n" + "=" * 80)
    print("STEP 5.2: PASSED")
    print("=" * 80)

    return {
        "signatures": signatures,
        "coefficients_a": coefficients_a,
        "coefficients_b": coefficients_b,
        "signature_records": signature_records,
        "similarity_records": similarity_results,
        "mean_absolute_error": mean_absolute_error
    }


if __name__ == "__main__":

    cpu_minhash_results = run_cpu_minhash_test(
        preprocessed_records,
        exact_similarity_records
    )


# ============================================================
# STEP 5.3 - GPU MINHASH SIGNATURE GENERATION
# ============================================================

import cupy as cp


# ============================================================
# GPU MEMORY CONFIGURATION
# ============================================================

MIB = 1024 ** 2

MEMORY_POOL_LIMIT = 512 * MIB
GPU_MEMORY_TARGET = 1024 * MIB
SAFETY_RESERVE = 64 * MIB

memory_pool = cp.get_default_memory_pool()
memory_pool.set_limit(size=MEMORY_POOL_LIMIT)


# ============================================================
# GPU MEMORY MONITORING
# ============================================================

def get_minhash_memory_snapshot():

    free_bytes, total_bytes = (
        cp.cuda.runtime.memGetInfo()
    )

    return {
        "total_bytes": total_bytes,
        "free_bytes": free_bytes,
        "used_bytes": total_bytes - free_bytes,
        "pool_used_bytes": memory_pool.used_bytes(),
        "pool_total_bytes": memory_pool.total_bytes()
    }


# ============================================================
# MINHASH WORKING MEMORY ESTIMATION
# ============================================================

def estimate_minhash_working_memory(
    num_hashes,
    num_shingles
):

    if num_hashes <= 0 or num_shingles <= 0:
        raise ValueError(
            "Hash and shingle counts must be positive."
        )

    integer_bytes = np.dtype(np.uint64).itemsize

    # Conservative allowance for matrix temporaries
    matrix_memory = (
        num_hashes
        * num_shingles
        * integer_bytes
        * 4
    )

    shingle_memory = (
        num_shingles * integer_bytes
    )

    coefficient_memory = (
        num_hashes * integer_bytes * 2
    )

    signature_memory = (
        num_hashes * integer_bytes * 3
    )

    return (
        matrix_memory
        + shingle_memory
        + coefficient_memory
        + signature_memory
    )


# ============================================================
# GPU MEMORY SAFETY CHECK
# ============================================================

def validate_minhash_memory(required_bytes):

    snapshot = get_minhash_memory_snapshot()

    physical_budget = max(
        0,
        snapshot["free_bytes"] - SAFETY_RESERVE
    )

    pool_budget = max(
        0,
        MEMORY_POOL_LIMIT
        - snapshot["pool_total_bytes"]
    )

    target_budget = max(
        0,
        GPU_MEMORY_TARGET
        - snapshot["used_bytes"]
        - SAFETY_RESERVE
    )

    safe_budget = min(
        physical_budget,
        pool_budget,
        target_budget
    )

    if required_bytes > safe_budget:

        raise MemoryError(
            "Estimated MinHash working memory "
            "exceeds safe GPU budget."
        )

    return safe_budget


# ============================================================
# GPU MINHASH IMPLEMENTATION
# ============================================================

def minhash_gpu(
    integer_shingles,
    coefficients_a,
    coefficients_b,
    shingle_batch_size=SHINGLE_BATCH_SIZE
):

    # Reuse CPU input validation
    validate_minhash_inputs(
        integer_shingles,
        coefficients_a,
        coefficients_b
    )

    if shingle_batch_size <= 0:
        raise ValueError(
            "Shingle batch size must be positive."
        )

    device = cp.cuda.Device(0)

    num_hashes = coefficients_a.size

    effective_batch_size = min(
        shingle_batch_size,
        integer_shingles.size
    )

    required_memory = (
        estimate_minhash_working_memory(
            num_hashes,
            effective_batch_size
        )
    )

    validate_minhash_memory(required_memory)

    gpu_a = None
    gpu_b = None
    gpu_signature = None
    gpu_shingles = None
    hash_matrix = None
    batch_minimum = None

    highest_sampled_memory = 0
    highest_sampled_pool = 0
    completed_batches = 0

    try:

        # Transfer shared coefficients to GPU
        gpu_a = cp.asarray(coefficients_a)
        gpu_b = cp.asarray(coefficients_b)

        # Initialize GPU signature
        gpu_signature = cp.full(
            num_hashes,
            PRIME,
            dtype=cp.uint64
        )

        modulus = np.uint64(PRIME)

        # Process integer shingles in chunks
        for start in range(
            0,
            integer_shingles.size,
            shingle_batch_size
        ):

            end = min(
                start + shingle_batch_size,
                integer_shingles.size
            )

            # Transfer only current shingle batch
            gpu_shingles = cp.asarray(
                integer_shingles[start:end]
            )

            # Parallel integer hash computation
            hash_matrix = (
                gpu_a[:, None]
                * gpu_shingles[None, :]
                + gpu_b[:, None]
            ) % modulus

            # Parallel row-wise minimum reduction
            batch_minimum = cp.min(
                hash_matrix,
                axis=1
            )

            # Merge current partial signature
            cp.minimum(
                gpu_signature,
                batch_minimum,
                out=gpu_signature
            )

            device.synchronize()

            # Capture GPU memory before cleanup
            snapshot = get_minhash_memory_snapshot()

            highest_sampled_memory = max(
                highest_sampled_memory,
                snapshot["used_bytes"]
            )

            highest_sampled_pool = max(
                highest_sampled_pool,
                snapshot["pool_total_bytes"]
            )

            if snapshot["used_bytes"] > GPU_MEMORY_TARGET:

                raise MemoryError(
                    "GPU memory safety target exceeded."
                )

            completed_batches += 1

            # Release current batch references
            gpu_shingles = None
            hash_matrix = None
            batch_minimum = None

        # Return compact final signature to CPU
        signature = cp.asnumpy(
            gpu_signature
        )

        device.synchronize()

        return signature, {
            "completed_batches": completed_batches,
            "highest_gpu_memory_mib":
                highest_sampled_memory / MIB,
            "highest_pool_memory_mib":
                highest_sampled_pool / MIB,
            "estimated_working_memory_mib":
                required_memory / MIB
        }

    except cp.cuda.memory.OutOfMemoryError as error:

        print("\nGPU MINHASH OUT OF MEMORY:", error)

        raise

    finally:

        # Release all GPU references
        gpu_a = None
        gpu_b = None
        gpu_signature = None
        gpu_shingles = None
        hash_matrix = None
        batch_minimum = None

        device.synchronize()

        memory_pool.free_all_blocks()


# ============================================================
# GPU MINHASH VALIDATION
# ============================================================

def run_gpu_minhash_test(
    preprocessed_records,
    cpu_minhash_results
):

    print("\n" + "=" * 80)
    print("STEP 5.3 - GPU MINHASH SIGNATURE GENERATION")
    print("=" * 80)

    properties = cp.cuda.runtime.getDeviceProperties(0)

    print(
        "GPU:",
        properties["name"].decode("utf-8")
    )

    print(
        "Compute Capability:",
        cp.cuda.Device(0).compute_capability
    )

    print(
        "CUDA Runtime:",
        cp.cuda.runtime.runtimeGetVersion()
    )

    print("Hash Functions:", NUM_HASH_FUNCTIONS)

    print(
        f"Memory Pool Limit: "
        f"{MEMORY_POOL_LIMIT / MIB:.0f} MiB"
    )

    # Reuse the exact CPU coefficients
    coefficients_a = cpu_minhash_results[
        "coefficients_a"
    ]

    coefficients_b = cpu_minhash_results[
        "coefficients_b"
    ]

    cpu_signatures = cpu_minhash_results[
        "signatures"
    ]

    # ========================================================
    # GPU WARM-UP
    # ========================================================

    warmup_shingles = np.array(
        [1, 2, 3, 4, 5],
        dtype=np.uint64
    )

    warmup_signature, _ = minhash_gpu(
        warmup_shingles,
        coefficients_a,
        coefficients_b
    )

    expected_warmup = minhash_cpu(
        warmup_shingles,
        coefficients_a,
        coefficients_b
    )

    np.testing.assert_array_equal(
        warmup_signature,
        expected_warmup
    )

    print("\nGPU Warm-up Validation: PASSED")

    # ========================================================
    # GENERATE GPU SIGNATURES
    # ========================================================

    gpu_signatures = {}
    signature_records = []

    print("\nGPU SIGNATURE GENERATION")
    print("-" * 70)

    for record in preprocessed_records:

        document_id = record["document_id"]

        if record["status"] != "VALID":

            print(f"{document_id}: SKIPPED")

            continue

        integer_shingles = record[
            "integer_shingles"
        ]

        start_time = time.perf_counter()

        signature, metrics = minhash_gpu(
            integer_shingles,
            coefficients_a,
            coefficients_b
        )

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        # Exact CPU/GPU signature comparison
        np.testing.assert_array_equal(
            cpu_signatures[document_id],
            signature
        )

        assert signature.dtype == np.uint64
        assert signature.size == NUM_HASH_FUNCTIONS
        assert np.all(signature < PRIME)

        gpu_signatures[document_id] = signature

        matching_positions = np.count_nonzero(
            cpu_signatures[document_id] == signature
        )

        signature_records.append({
            "document_id": document_id,
            "shingle_count": integer_shingles.size,
            "signature_length": signature.size,
            "matching_positions": matching_positions,
            "gpu_elapsed_ms": elapsed_ms,
            "completed_batches":
                metrics["completed_batches"],
            "highest_gpu_memory_mib":
                metrics["highest_gpu_memory_mib"],
            "highest_pool_memory_mib":
                metrics["highest_pool_memory_mib"],
            "validation": "PASSED"
        })

        print(f"\nDocument: {document_id}")

        print("Shingles:", integer_shingles.size)

        print(
            "First 8 GPU Signature Values:",
            signature[:8]
        )

        print(
            f"Matching Positions: "
            f"{matching_positions}/{NUM_HASH_FUNCTIONS}"
        )

        print(
            f"GPU Time: {elapsed_ms:.6f} ms"
        )

        print(
            f"Sampled VRAM: "
            f"{metrics['highest_gpu_memory_mib']:.2f} MiB"
        )

        print("CPU/GPU Exact Equality: PASSED")

        assert memory_pool.used_bytes() == 0
        assert memory_pool.total_bytes() == 0

    # ========================================================
    # DUPLICATE VALIDATION
    # ========================================================

    print("\nGPU SIGNATURE VALIDATION")
    print("-" * 70)

    np.testing.assert_array_equal(
        gpu_signatures["DOC001"],
        gpu_signatures["DOC002"]
    )

    np.testing.assert_array_equal(
        gpu_signatures["DOC001"],
        gpu_signatures["DOC005"]
    )

    assert "DOC008" not in gpu_signatures

    print("Exact Duplicate Validation: PASSED")
    print("Normalized Duplicate Validation: PASSED")
    print("Empty Document Exclusion: PASSED")

    # ========================================================
    # ORDER AND REPEATED SHINGLE VALIDATION
    # ========================================================

    original = preprocessed_records[0][
        "integer_shingles"
    ]

    reversed_signature, _ = minhash_gpu(
        original[::-1].copy(),
        coefficients_a,
        coefficients_b
    )

    repeated_signature, _ = minhash_gpu(
        np.concatenate([original, original]),
        coefficients_a,
        coefficients_b
    )

    np.testing.assert_array_equal(
        gpu_signatures["DOC001"],
        reversed_signature
    )

    np.testing.assert_array_equal(
        gpu_signatures["DOC001"],
        repeated_signature
    )

    print("GPU Shingle Order Invariance: PASSED")
    print("GPU Repeated Shingle Invariance: PASSED")

    # ========================================================
    # MULTI-BATCH MINHASH VALIDATION
    # ========================================================

    batched_signature, batch_metrics = minhash_gpu(
        original,
        coefficients_a,
        coefficients_b,
        shingle_batch_size=3
    )

    np.testing.assert_array_equal(
        gpu_signatures["DOC001"],
        batched_signature
    )

    assert batch_metrics["completed_batches"] == 3

    print("GPU Batched Signature Validation: PASSED")

    # ========================================================
    # INTEGER OVERFLOW BOUNDARY TEST
    # ========================================================

    boundary_shingles = np.array(
        [0, 1, PRIME - 1],
        dtype=np.uint64
    )

    boundary_a = np.array(
        [1, PRIME - 1],
        dtype=np.uint64
    )

    boundary_b = np.array(
        [0, PRIME - 1],
        dtype=np.uint64
    )

    boundary_cpu = minhash_scalar_reference(
        boundary_shingles,
        boundary_a,
        boundary_b
    )

    boundary_gpu, _ = minhash_gpu(
        boundary_shingles,
        boundary_a,
        boundary_b
    )

    np.testing.assert_array_equal(
        boundary_cpu,
        boundary_gpu
    )

    # Test maximum intermediate without reduction
    gpu_boundary = None
    gpu_intermediate = None

    try:

        gpu_boundary = cp.array(
            [PRIME - 1],
            dtype=cp.uint64
        )

        gpu_intermediate = (
            gpu_boundary * gpu_boundary
            + gpu_boundary
        )

        actual_intermediate = int(
            cp.asnumpy(gpu_intermediate)[0]
        )

        expected_intermediate = (
            (PRIME - 1) ** 2
            + (PRIME - 1)
        )

        assert (
            actual_intermediate
            == expected_intermediate
        )

    finally:

        gpu_boundary = None
        gpu_intermediate = None

        cp.cuda.Device(0).synchronize()

        memory_pool.free_all_blocks()

    print("GPU Integer Overflow Boundary: PASSED")

    # ========================================================
    # LARGER SYNTHETIC SHINGLE TEST
    # ========================================================

    print("\nLARGER SHINGLE VALIDATION")
    print("-" * 70)

    rng = np.random.default_rng(seed=42)

    synthetic_shingles = np.unique(
        rng.integers(
            0,
            PRIME,
            size=20_000,
            dtype=np.uint64
        )
    )

    synthetic_cpu = minhash_cpu(
        synthetic_shingles,
        coefficients_a,
        coefficients_b
    )

    synthetic_gpu, synthetic_metrics = minhash_gpu(
        synthetic_shingles,
        coefficients_a,
        coefficients_b
    )

    np.testing.assert_array_equal(
        synthetic_cpu,
        synthetic_gpu
    )

    expected_batches = (
        synthetic_shingles.size
        + SHINGLE_BATCH_SIZE - 1
    ) // SHINGLE_BATCH_SIZE

    assert (
        synthetic_metrics["completed_batches"]
        == expected_batches
    )

    print(
        f"Synthetic Shingles: "
        f"{synthetic_shingles.size:,}"
    )

    print(
        "Hash Computations:",
        f"{synthetic_shingles.size * NUM_HASH_FUNCTIONS:,}"
    )

    print(
        "Completed Shingle Batches:",
        synthetic_metrics["completed_batches"]
    )

    print(
        f"Estimated Working Memory: "
        f"{synthetic_metrics['estimated_working_memory_mib']:.2f} MiB"
    )

    print(
        f"Highest Sampled VRAM: "
        f"{synthetic_metrics['highest_gpu_memory_mib']:.2f} MiB"
    )

    print(
        f"Highest Sampled Pool: "
        f"{synthetic_metrics['highest_pool_memory_mib']:.2f} MiB"
    )

    print("Large Shingle CPU/GPU Equality: PASSED")

    # ========================================================
    # SIMILARITY VALIDATION
    # ========================================================

    print("\nCPU VS GPU SIMILARITY VALIDATION")
    print("-" * 80)

    similarity_results = []

    for record in cpu_minhash_results[
        "similarity_records"
    ]:

        first_id = record["document_a"]
        second_id = record["document_b"]

        cpu_score = record["estimated_jaccard"]

        gpu_score = minhash_similarity(
            gpu_signatures[first_id],
            gpu_signatures[second_id]
        )

        assert cpu_score == gpu_score

        similarity_results.append({
            "document_a": first_id,
            "document_b": second_id,
            "exact_jaccard":
                record["exact_jaccard"],
            "cpu_estimated_jaccard":
                cpu_score,
            "gpu_estimated_jaccard":
                gpu_score,
            "absolute_error":
                abs(record["exact_jaccard"] - gpu_score),
            "validation": "PASSED"
        })

        print(
            f"{first_id} vs {second_id} | "
            f"CPU: {cpu_score:.6f} | "
            f"GPU: {gpu_score:.6f} | PASSED"
        )

    # ========================================================
    # SAVE AND VALIDATE GPU SIGNATURES
    # ========================================================

    signature_path = DATA_DIR / "gpu_minhash_signatures.npz"

    np.savez(
        signature_path,
        **gpu_signatures
    )

    with np.load(
        signature_path,
        allow_pickle=False
    ) as saved:

        assert set(saved.files) == set(cpu_signatures)

        for document_id in gpu_signatures:

            np.testing.assert_array_equal(
                saved[document_id],
                cpu_signatures[document_id]
            )

    print("\nDATA EXPORT")
    print("-" * 70)

    print("GPU Signatures:", signature_path)
    print("Export Validation: PASSED")

    # ========================================================
    # FINAL GPU SIGNATURE SUMMARY
    # ========================================================

    total_values = sum(
        signature.size
        for signature in gpu_signatures.values()
    )

    total_matching = sum(
        row["matching_positions"]
        for row in signature_records
    )

    assert len(gpu_signatures) == 7
    assert total_values == 896
    assert total_matching == total_values

    print("\nGPU MINHASH SUMMARY")
    print("-" * 70)

    print("Valid GPU Signatures:", len(gpu_signatures))

    print("Excluded Documents:", 1)

    print("Total Signature Values:", total_values)

    print("Matching CPU/GPU Values:", total_matching)

    print(
        f"CPU/GPU Signature Equality: "
        f"{total_matching / total_values * 100:.2f}%"
    )

    print(
        "Similarity Comparisons:",
        len(similarity_results)
    )

    print(
        f"Total GPU Signature Time: "
        f"{sum(row['gpu_elapsed_ms'] for row in signature_records):.6f} ms"
    )

    # ========================================================
    # FINAL MEMORY VALIDATION
    # ========================================================

    cp.cuda.Device(0).synchronize()

    memory_pool.free_all_blocks()

    snapshot = get_minhash_memory_snapshot()

    print("\nFINAL GPU MEMORY VALIDATION")
    print("-" * 70)

    print(
        f"GPU Used Memory: "
        f"{snapshot['used_bytes'] / MIB:.2f} MiB"
    )

    print(
        "Pool Used Bytes:",
        snapshot["pool_used_bytes"]
    )

    print(
        "Pool Total Bytes:",
        snapshot["pool_total_bytes"]
    )

    assert snapshot["pool_used_bytes"] == 0
    assert snapshot["pool_total_bytes"] == 0

    assert (
        snapshot["used_bytes"]
        <= GPU_MEMORY_TARGET
    )

    print("Memory Cleanup Validation: PASSED")
    print("GPU Memory Safety Check: PASSED")

    print("\n" + "=" * 80)
    print("STEP 5.3: PASSED")
    print("=" * 80)

    return {
        "signatures": gpu_signatures,
        "signature_records": signature_records,
        "similarity_records": similarity_results,
        "synthetic_validation": synthetic_metrics
    }


if __name__ == "__main__":

    gpu_minhash_results = run_gpu_minhash_test(
        preprocessed_records,
        cpu_minhash_results
    )


# ============================================================
# STEP 5.4 - MINHASH BENCHMARKING AND DUPLICATE DETECTION
# ============================================================

import statistics
from itertools import combinations


# ============================================================
# BENCHMARK CONFIGURATION
# ============================================================

MINHASH_WARMUP_RUNS = 2
MINHASH_MEASURED_RUNS = 5

NEAR_DUPLICATE_THRESHOLD = 0.50


# ============================================================
# TIMING STATISTICS
# ============================================================

def summarize_minhash_timings(timings):

    if not timings:
        raise ValueError("Timing records cannot be empty.")

    return {
        "median_ms": statistics.median(timings),
        "mean_ms": statistics.mean(timings),
        "min_ms": min(timings),
        "max_ms": max(timings),
        "std_ms": statistics.pstdev(timings)
    }


# ============================================================
# CPU/GPU MINHASH BENCHMARK
# ============================================================

def benchmark_minhash_workload(
    integer_shingles,
    coefficients_a,
    coefficients_b
):

    device = cp.cuda.Device(0)

    # Independent CPU reference
    reference_signature = minhash_cpu(
        integer_shingles,
        coefficients_a,
        coefficients_b
    )

    # ========================================================
    # WARM-UP
    # ========================================================

    for _ in range(MINHASH_WARMUP_RUNS):

        cpu_signature = minhash_cpu(
            integer_shingles,
            coefficients_a,
            coefficients_b
        )

        gpu_signature, _ = minhash_gpu(
            integer_shingles,
            coefficients_a,
            coefficients_b
        )

        np.testing.assert_array_equal(
            reference_signature,
            cpu_signature
        )

        np.testing.assert_array_equal(
            reference_signature,
            gpu_signature
        )

    cpu_timings = []
    gpu_timings = []

    gpu_memory_samples = []
    pool_memory_samples = []

    completed_batches = 0

    # ========================================================
    # REPEATED BENCHMARK EXECUTION
    # ========================================================

    for run_number in range(
        1,
        MINHASH_MEASURED_RUNS + 1
    ):

        # CPU benchmark
        start_time = time.perf_counter()

        cpu_signature = minhash_cpu(
            integer_shingles,
            coefficients_a,
            coefficients_b
        )

        cpu_elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        # GPU end-to-end benchmark
        device.synchronize()

        start_time = time.perf_counter()

        gpu_signature, gpu_metrics = minhash_gpu(
            integer_shingles,
            coefficients_a,
            coefficients_b
        )

        device.synchronize()

        gpu_elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        # Validate outside timed intervals
        np.testing.assert_array_equal(
            reference_signature,
            cpu_signature
        )

        np.testing.assert_array_equal(
            cpu_signature,
            gpu_signature
        )

        cpu_timings.append(cpu_elapsed_ms)
        gpu_timings.append(gpu_elapsed_ms)

        gpu_memory_samples.append(
            gpu_metrics["highest_gpu_memory_mib"]
        )

        pool_memory_samples.append(
            gpu_metrics["highest_pool_memory_mib"]
        )

        completed_batches = gpu_metrics[
            "completed_batches"
        ]

        print(
            f"Run {run_number}/{MINHASH_MEASURED_RUNS} | "
            f"CPU: {cpu_elapsed_ms:.4f} ms | "
            f"GPU: {gpu_elapsed_ms:.4f} ms | "
            f"Equality: PASSED"
        )

        assert memory_pool.used_bytes() == 0
        assert memory_pool.total_bytes() == 0

    # ========================================================
    # CALCULATE PERFORMANCE METRICS
    # ========================================================

    cpu_stats = summarize_minhash_timings(
        cpu_timings
    )

    gpu_stats = summarize_minhash_timings(
        gpu_timings
    )

    cpu_median = cpu_stats["median_ms"]
    gpu_median = gpu_stats["median_ms"]

    speedup = cpu_median / gpu_median

    num_shingles = integer_shingles.size
    num_hashes = coefficients_a.size

    total_hash_computations = (
        num_shingles * num_hashes
    )

    gpu_hash_throughput = (
        total_hash_computations
        / (gpu_median / 1000)
    )

    winner = (
        "GPU" if speedup > 1
        else "CPU" if speedup < 1
        else "Equal"
    )

    expected_batches = (
        num_shingles + SHINGLE_BATCH_SIZE - 1
    ) // SHINGLE_BATCH_SIZE

    assert completed_batches == expected_batches

    return {
        "shingle_count": num_shingles,
        "hash_functions": num_hashes,
        "hash_computations": total_hash_computations,
        "shingle_batch_size": SHINGLE_BATCH_SIZE,
        "completed_batches": completed_batches,
        "warmup_runs": MINHASH_WARMUP_RUNS,
        "measured_runs": MINHASH_MEASURED_RUNS,
        "cpu_median_ms": cpu_median,
        "cpu_mean_ms": cpu_stats["mean_ms"],
        "cpu_min_ms": cpu_stats["min_ms"],
        "cpu_max_ms": cpu_stats["max_ms"],
        "cpu_std_ms": cpu_stats["std_ms"],
        "gpu_median_ms": gpu_median,
        "gpu_mean_ms": gpu_stats["mean_ms"],
        "gpu_min_ms": gpu_stats["min_ms"],
        "gpu_max_ms": gpu_stats["max_ms"],
        "gpu_std_ms": gpu_stats["std_ms"],
        "speedup": speedup,
        "gpu_hashes_per_second": gpu_hash_throughput,
        "highest_gpu_memory_mib":
            max(gpu_memory_samples),
        "highest_pool_memory_mib":
            max(pool_memory_samples),
        "matching_signature_values": num_hashes,
        "winner": winner,
        "validation": "PASSED"
    }


# ============================================================
# MINHASH SCALABILITY EXPERIMENT
# ============================================================

def run_minhash_benchmark(cpu_minhash_results):

    print("\n" + "=" * 90)
    print("STEP 5.4A - CPU VS GPU MINHASH BENCHMARK")
    print("=" * 90)

    SHINGLE_COUNTS = [
        100,
        1_000,
        5_000,
        20_000,
        50_000,
        100_000,
        250_000
    ]

    coefficients_a = cpu_minhash_results[
        "coefficients_a"
    ]

    coefficients_b = cpu_minhash_results[
        "coefficients_b"
    ]

    rng = np.random.default_rng(seed=42)

    results = []

    print(f"Hash Functions: {NUM_HASH_FUNCTIONS}")

    print(
        f"Shingle Batch Size: "
        f"{SHINGLE_BATCH_SIZE:,}"
    )

    print(f"Warm-up Runs: {MINHASH_WARMUP_RUNS}")
    print(f"Measured Runs: {MINHASH_MEASURED_RUNS}")

    for requested_count in SHINGLE_COUNTS:

        print("\n" + "-" * 80)
        print(f"SHINGLE COUNT: {requested_count:,}")
        print("-" * 80)

        # Generate exactly the requested number
        # of unique synthetic integer shingles.
        integer_shingles = np.empty(
            0,
            dtype=np.uint64
        )

        while integer_shingles.size < requested_count:

            remaining = (
                requested_count
                - integer_shingles.size
            )

            new_values = rng.integers(
                0,
                PRIME,
                size=remaining,
                dtype=np.uint64
            )

            integer_shingles = np.unique(
                np.concatenate([
                    integer_shingles,
                    new_values
                ])
            )

        assert integer_shingles.size == requested_count

        effective_batch = min(
            requested_count,
            SHINGLE_BATCH_SIZE
        )

        required_memory = estimate_minhash_working_memory(
            NUM_HASH_FUNCTIONS,
            effective_batch
        )

        print(
            f"Estimated Working Memory: "
            f"{required_memory / MIB:.4f} MiB"
        )

        try:

            validate_minhash_memory(
                required_memory
            )

            record = benchmark_minhash_workload(
                integer_shingles,
                coefficients_a,
                coefficients_b
            )

            results.append(record)

            print("\nWORKLOAD SUMMARY")

            print(
                f"CPU Median: "
                f"{record['cpu_median_ms']:.4f} ms"
            )

            print(
                f"GPU Median: "
                f"{record['gpu_median_ms']:.4f} ms"
            )

            print(
                f"GPU Speedup: "
                f"{record['speedup']:.4f}x"
            )

            print(
                f"Hash Throughput: "
                f"{record['gpu_hashes_per_second']:,.0f}/sec"
            )

            print(
                f"Sampled VRAM: "
                f"{record['highest_gpu_memory_mib']:.2f} MiB"
            )

            print(
                f"Sampled Pool Memory: "
                f"{record['highest_pool_memory_mib']:.2f} MiB"
            )

            print(f"Winner: {record['winner']}")
            print("Exact Signature Equality: PASSED")

        except (
            cp.cuda.memory.OutOfMemoryError,
            MemoryError
        ) as error:

            print("MEMORY SAFETY STOP:", error)

            break

        finally:

            cp.cuda.Device(0).synchronize()
            memory_pool.free_all_blocks()

            del integer_shingles

    if not results:
        raise RuntimeError(
            "No MinHash benchmarks completed."
        )

    # ========================================================
    # BENCHMARK SUMMARY
    # ========================================================

    print("\n" + "=" * 115)
    print("MINHASH BENCHMARK SUMMARY")
    print("=" * 115)

    print(
        f"{'Shingles':>12}"
        f"{'Hashes':>15}"
        f"{'Batches':>10}"
        f"{'CPU (ms)':>13}"
        f"{'GPU (ms)':>13}"
        f"{'Speedup':>11}"
        f"{'Pool MiB':>11}"
        f"{'Winner':>10}"
    )

    print("-" * 115)

    for row in results:

        print(
            f"{row['shingle_count']:>12,}"
            f"{row['hash_computations']:>15,}"
            f"{row['completed_batches']:>10}"
            f"{row['cpu_median_ms']:>13.4f}"
            f"{row['gpu_median_ms']:>13.4f}"
            f"{row['speedup']:>10.4f}x"
            f"{row['highest_pool_memory_mib']:>11.2f}"
            f"{row['winner']:>10}"
        )

    best = max(
        results,
        key=lambda row: row["speedup"]
    )

    gpu_wins = [
        row for row in results
        if row["speedup"] > 1
    ]

    print("\nMINHASH PERFORMANCE ANALYSIS")
    print("-" * 70)

    print(
        f"Best Relative GPU Speedup: "
        f"{best['speedup']:.4f}x"
    )

    print(
        f"Best Workload Size: "
        f"{best['shingle_count']:,}"
    )

    print(f"GPU Wins: {len(gpu_wins)}")

    if gpu_wins:

        first_win = min(
            gpu_wins,
            key=lambda row: row["shingle_count"]
        )

        print(
            "First Observed GPU Win:",
            f"{first_win['shingle_count']:,} shingles"
        )

    else:

        print(
            "No GPU advantage observed "
            "within tested workloads."
        )

    print(
        f"Completed Configurations: "
        f"{len(results)}/{len(SHINGLE_COUNTS)}"
    )

    return results


# ============================================================
# DOCUMENT SIMILARITY CLASSIFICATION
# ============================================================

def classify_document_similarity(
    score,
    threshold=NEAR_DUPLICATE_THRESHOLD,
    exact=False
):

    if not 0 <= score <= 1:
        raise ValueError("Invalid similarity score.")

    if not 0 < threshold < 1:
        raise ValueError("Invalid similarity threshold.")

    if score == 1.0:

        return (
            "IDENTICAL_SHINGLE_SETS"
            if exact
            else "IDENTICAL_SIGNATURES"
        )

    if score >= threshold:
        return "NEAR_DUPLICATE"

    return "DISSIMILAR"


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def calculate_detection_metrics(pair_records):

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for row in pair_records:

        actual = row["exact_is_candidate"]
        predicted = row["minhash_is_candidate"]

        if actual and predicted:
            tp += 1

        elif not actual and not predicted:
            tn += 1

        elif not actual and predicted:
            fp += 1

        else:
            fn += 1

    total = tp + tn + fp + fn

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    accuracy = (
        (tp + tn) / total
        if total else 0.0
    )

    f1_score = (
        2 * precision * recall
        / (precision + recall)

        if precision + recall else 0.0
    )

    return {
        "total_pairs": total,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "f1_score": f1_score
    }


# ============================================================
# NEAR-DUPLICATE DOCUMENT DETECTION
# ============================================================

def detect_near_duplicates(
    preprocessed_records,
    cpu_minhash_results,
    gpu_minhash_results,
    threshold=NEAR_DUPLICATE_THRESHOLD
):

    print("\n" + "=" * 90)
    print("STEP 5.4B - NEAR-DUPLICATE DOCUMENT DETECTION")
    print("=" * 90)

    valid_documents = [
        row for row in preprocessed_records
        if row["status"] == "VALID"
    ]

    cpu_signatures = cpu_minhash_results[
        "signatures"
    ]

    gpu_signatures = gpu_minhash_results[
        "signatures"
    ]

    print("Valid Documents:", len(valid_documents))

    print(
        f"Similarity Threshold: "
        f"{threshold:.2f}"
    )

    pair_records = []

    # Compare every unique document pair.
    for first, second in combinations(
        valid_documents,
        2
    ):

        first_id = first["document_id"]
        second_id = second["document_id"]

        exact_score = jaccard_similarity(
            first["shingles"],
            second["shingles"]
        )

        cpu_score = minhash_similarity(
            cpu_signatures[first_id],
            cpu_signatures[second_id]
        )

        gpu_score = minhash_similarity(
            gpu_signatures[first_id],
            gpu_signatures[second_id]
        )

        # Validate backend parity
        assert cpu_score == gpu_score

        exact_classification = (
            classify_document_similarity(
                exact_score,
                threshold,
                exact=True
            )
        )

        estimated_classification = (
            classify_document_similarity(
                gpu_score,
                threshold
            )
        )

        exact_is_candidate = (
            exact_score >= threshold
        )

        minhash_is_candidate = (
            gpu_score >= threshold
        )

        pair_records.append({
            "document_a": first_id,
            "document_b": second_id,
            "exact_jaccard": exact_score,
            "cpu_minhash_similarity": cpu_score,
            "gpu_minhash_similarity": gpu_score,
            "absolute_error":
                abs(exact_score - gpu_score),
            "threshold": threshold,
            "exact_classification":
                exact_classification,
            "minhash_classification":
                estimated_classification,
            "exact_is_candidate":
                exact_is_candidate,
            "minhash_is_candidate":
                minhash_is_candidate,
            "classification_match":
                exact_is_candidate == minhash_is_candidate,
            "cpu_gpu_equality": "PASSED"
        })

    expected_pairs = (
        len(valid_documents)
        * (len(valid_documents) - 1)
        // 2
    )

    assert len(pair_records) == expected_pairs

    unique_pairs = {
        tuple(sorted([
            row["document_a"],
            row["document_b"]
        ]))
        for row in pair_records
    }

    assert len(unique_pairs) == expected_pairs

    print("\nPair Coverage Validation: PASSED")
    print("Unique Pair Validation: PASSED")
    print("CPU/GPU Similarity Equality: PASSED")

    # ========================================================
    # ALL DOCUMENT PAIRS
    # ========================================================

    print("\n" + "=" * 110)
    print("DOCUMENT SIMILARITY MATRIX - UNIQUE PAIRS")
    print("=" * 110)

    print(
        f"{'Document Pair':<25}"
        f"{'Exact':>10}"
        f"{'MinHash':>10}"
        f"{'Error':>10}"
        f"{'MinHash Classification':>30}"
    )

    print("-" * 110)

    for row in pair_records:

        pair_name = (
            f"{row['document_a']} vs "
            f"{row['document_b']}"
        )

        print(
            f"{pair_name:<25}"
            f"{row['exact_jaccard']:>10.4f}"
            f"{row['gpu_minhash_similarity']:>10.4f}"
            f"{row['absolute_error']:>10.4f}"
            f"{row['minhash_classification']:>30}"
        )

    # ========================================================
    # DETECT CANDIDATES
    # ========================================================

    candidates = [
        row for row in pair_records
        if row["minhash_is_candidate"]
    ]

    verified_candidates = [
        row for row in candidates
        if row["exact_is_candidate"]
    ]

    print("\nDETECTED DUPLICATE CANDIDATES")
    print("-" * 90)

    for row in candidates:

        print(
            f"{row['document_a']} <-> "
            f"{row['document_b']} | "
            f"MinHash: "
            f"{row['gpu_minhash_similarity']:.4f} | "
            f"Exact: "
            f"{row['exact_jaccard']:.4f} | "
            f"Verified: {row['exact_is_candidate']}"
        )

    # ========================================================
    # DETECTION QUALITY
    # ========================================================

    metrics = calculate_detection_metrics(
        pair_records
    )

    metrics["threshold"] = threshold

    metrics["mean_absolute_error"] = float(
        np.mean([
            row["absolute_error"]
            for row in pair_records
        ])
    )

    metrics["maximum_absolute_error"] = max(
        row["absolute_error"]
        for row in pair_records
    )

    metrics["candidate_pairs"] = len(candidates)

    metrics["verified_candidate_pairs"] = len(
        verified_candidates
    )

    metrics["identical_shingle_pairs"] = sum(
        row["exact_jaccard"] == 1.0
        for row in pair_records
    )

    metrics["exact_near_duplicate_pairs"] = sum(
        threshold <= row["exact_jaccard"] < 1.0
        for row in pair_records
    )

    print("\nDETECTION QUALITY METRICS")
    print("-" * 70)

    print("Total Document Pairs:", metrics["total_pairs"])

    print(
        "Identical Shingle Pairs:",
        metrics["identical_shingle_pairs"]
    )

    print(
        "Exact Near-Duplicate Pairs:",
        metrics["exact_near_duplicate_pairs"]
    )

    print(
        "Candidate Pairs:",
        metrics["candidate_pairs"]
    )

    print(
        "Verified Candidate Pairs:",
        metrics["verified_candidate_pairs"]
    )

    print("True Positives:", metrics["true_positives"])
    print("True Negatives:", metrics["true_negatives"])
    print("False Positives:", metrics["false_positives"])
    print("False Negatives:", metrics["false_negatives"])

    print(
        f"Precision: "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"Recall: "
        f"{metrics['recall']:.4f}"
    )

    print(
        f"Accuracy: "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"F1 Score: "
        f"{metrics['f1_score']:.4f}"
    )

    print(
        f"Mean Absolute Error: "
        f"{metrics['mean_absolute_error']:.6f}"
    )

    print(
        f"Maximum Absolute Error: "
        f"{metrics['maximum_absolute_error']:.6f}"
    )

    assert metrics["total_pairs"] == 21

    assert (
        metrics["true_positives"]
        + metrics["true_negatives"]
        + metrics["false_positives"]
        + metrics["false_negatives"]
        == metrics["total_pairs"]
    )

    print("\nDetection Metric Validation: PASSED")

    return {
        "pair_records": pair_records,
        "candidate_records": candidates,
        "verified_candidates": verified_candidates,
        "metrics": metrics
    }


# ============================================================
# STEP 5.4 ORCHESTRATION
# ============================================================

def run_minhash_performance_and_detection(
    preprocessed_records,
    cpu_minhash_results,
    gpu_minhash_results
):

    benchmark_records = run_minhash_benchmark(
        cpu_minhash_results
    )

    detection_results = detect_near_duplicates(
        preprocessed_records,
        cpu_minhash_results,
        gpu_minhash_results
    )

    # ========================================================
    # FINAL MEMORY VALIDATION
    # ========================================================

    cp.cuda.Device(0).synchronize()

    memory_pool.free_all_blocks()

    snapshot = get_minhash_memory_snapshot()

    print("\nFINAL GPU MEMORY VALIDATION")
    print("-" * 70)

    print(
        f"GPU Used Memory: "
        f"{snapshot['used_bytes'] / MIB:.2f} MiB"
    )

    print(
        "Pool Used Bytes:",
        snapshot["pool_used_bytes"]
    )

    print(
        "Pool Total Bytes:",
        snapshot["pool_total_bytes"]
    )

    assert snapshot["pool_used_bytes"] == 0
    assert snapshot["pool_total_bytes"] == 0

    assert (
        snapshot["used_bytes"]
        <= GPU_MEMORY_TARGET
    )

    print("Memory Cleanup Validation: PASSED")
    print("GPU Memory Safety Check: PASSED")

    print("\nEXPERIMENT COVERAGE")
    print("-" * 70)

    print(
        "Benchmark Configurations:",
        f"{len(benchmark_records)}/7"
    )

    print(
        "Document Pair Comparisons:",
        f"{len(detection_results['pair_records'])}/21"
    )

    print("\n" + "=" * 90)

    if len(benchmark_records) == 7:
        print("STEP 5.4: PASSED")
    else:
        print("STEP 5.4: PARTIALLY COMPLETED")

    print("=" * 90)

    return {
        "benchmark_records": benchmark_records,
        "detection_results": detection_results
    }


if __name__ == "__main__":

    minhash_performance_results = (
        run_minhash_performance_and_detection(
            preprocessed_records,
            cpu_minhash_results,
            gpu_minhash_results
        )
    )


# ============================================================
# STEP 5.5 - FINAL MINHASH VALIDATION AND CSV EXPORT
# ============================================================

import csv


# ============================================================
# CSV EXPORT UTILITY
# ============================================================

def export_minhash_csv(filename, records):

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

    # Read exported records back
    with output_path.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)
        exported = list(reader)

        assert reader.fieldnames == fieldnames

    assert len(exported) == len(records)

    # Validate every exported field
    for original, saved in zip(records, exported):

        for field in fieldnames:

            assert (
                str(original[field]) == saved[field]
            ), f"CSV mismatch: {filename}, {field}"

    print(f"Exported: {output_path}")
    print(f"Records : {len(records)}")
    print("CSV Validation: PASSED")

    return output_path


# ============================================================
# PREPROCESSING RECORD VALIDATION
# ============================================================

def validate_preprocessing_records(records):

    assert len(records) == 8

    valid = [
        row for row in records
        if row["status"] == "VALID"
    ]

    rejected = [
        row for row in records
        if row["status"] != "VALID"
    ]

    assert len(valid) == 7
    assert len(rejected) == 1

    document_ids = {
        row["document_id"]
        for row in records
    }

    assert len(document_ids) == len(records)

    export_records = []

    for row in records:

        hashes = row["integer_shingles"]

        assert hashes.dtype == np.uint64
        assert np.all(hashes < PRIME)

        assert len(hashes) == len(np.unique(hashes))

        if row["status"] == "VALID":
            assert hashes.size > 0
        else:
            assert hashes.size == 0

        export_records.append({
            "document_id": row["document_id"],
            "token_count": row["token_count"],
            "shingle_count": row["shingle_count"],
            "hashed_shingle_count":
                row["hashed_shingle_count"],
            "integer_memory_bytes": hashes.nbytes,
            "status": row["status"]
        })

    print("Preprocessing Coverage: PASSED")
    print("Document ID Uniqueness: PASSED")
    print("Integer Shingle Validation: PASSED")

    return export_records


# ============================================================
# CPU/GPU SIGNATURE RECONCILIATION
# ============================================================

def validate_signature_records(
    preprocessed_records,
    cpu_results,
    gpu_results
):

    cpu_signatures = cpu_results["signatures"]
    gpu_signatures = gpu_results["signatures"]

    valid_ids = {
        row["document_id"]
        for row in preprocessed_records
        if row["status"] == "VALID"
    }

    assert set(cpu_signatures) == valid_ids
    assert set(gpu_signatures) == valid_ids

    assert len(cpu_results["signature_records"]) == 7
    assert len(gpu_results["signature_records"]) == 7

    total_values = 0
    total_matching = 0

    for document_id in sorted(valid_ids):

        cpu_signature = cpu_signatures[document_id]
        gpu_signature = gpu_signatures[document_id]

        assert cpu_signature.dtype == np.uint64
        assert gpu_signature.dtype == np.uint64

        assert cpu_signature.shape == (
            NUM_HASH_FUNCTIONS,
        )

        assert gpu_signature.shape == (
            NUM_HASH_FUNCTIONS,
        )

        assert np.all(cpu_signature < PRIME)
        assert np.all(gpu_signature < PRIME)

        np.testing.assert_array_equal(
            cpu_signature,
            gpu_signature
        )

        total_values += cpu_signature.size

        total_matching += np.count_nonzero(
            cpu_signature == gpu_signature
        )

    assert total_values == 896
    assert total_matching == total_values

    # Validate exported binary signatures again
    with np.load(
        DATA_DIR / "cpu_minhash_signatures.npz",
        allow_pickle=False
    ) as saved_cpu:

        with np.load(
            DATA_DIR / "gpu_minhash_signatures.npz",
            allow_pickle=False
        ) as saved_gpu:

            assert set(saved_cpu.files) == valid_ids
            assert set(saved_gpu.files) == valid_ids

            for document_id in valid_ids:

                np.testing.assert_array_equal(
                    saved_cpu[document_id],
                    cpu_signatures[document_id]
                )

                np.testing.assert_array_equal(
                    saved_gpu[document_id],
                    gpu_signatures[document_id]
                )

                np.testing.assert_array_equal(
                    saved_cpu[document_id],
                    saved_gpu[document_id]
                )

    print("CPU/GPU Signature Coverage: PASSED")
    print("Exact Signature Reconciliation: PASSED")
    print("NPZ Signature Reconciliation: PASSED")

    return {
        "total_values": total_values,
        "total_matching": total_matching,
        "equality_percent":
            total_matching / total_values * 100
    }


# ============================================================
# MINHASH BENCHMARK VALIDATION
# ============================================================

def validate_minhash_benchmark_records(records):

    expected_sizes = {
        100,
        1_000,
        5_000,
        20_000,
        50_000,
        100_000,
        250_000
    }

    assert len(records) == 7

    assert {
        row["shingle_count"]
        for row in records
    } == expected_sizes

    for row in records:

        assert row["hash_functions"] == NUM_HASH_FUNCTIONS

        assert row["hash_computations"] == (
            row["shingle_count"]
            * NUM_HASH_FUNCTIONS
        )

        assert row["matching_signature_values"] == (
            NUM_HASH_FUNCTIONS
        )

        assert row["validation"] == "PASSED"

        assert row["warmup_runs"] == MINHASH_WARMUP_RUNS

        assert row["measured_runs"] == (
            MINHASH_MEASURED_RUNS
        )

        expected_batches = (
            row["shingle_count"]
            + SHINGLE_BATCH_SIZE - 1
        ) // SHINGLE_BATCH_SIZE

        assert row["completed_batches"] == (
            expected_batches
        )

        assert np.isfinite(row["cpu_median_ms"])
        assert np.isfinite(row["gpu_median_ms"])

        assert row["cpu_median_ms"] > 0
        assert row["gpu_median_ms"] > 0

        expected_speedup = (
            row["cpu_median_ms"]
            / row["gpu_median_ms"]
        )

        np.testing.assert_allclose(
            expected_speedup,
            row["speedup"],
            rtol=1e-9,
            atol=1e-12
        )

        expected_throughput = (
            row["hash_computations"]
            / (row["gpu_median_ms"] / 1000)
        )

        np.testing.assert_allclose(
            expected_throughput,
            row["gpu_hashes_per_second"],
            rtol=1e-9,
            atol=1e-12
        )

        expected_winner = (
            "GPU" if expected_speedup > 1
            else "CPU" if expected_speedup < 1
            else "Equal"
        )

        assert row["winner"] == expected_winner

        assert (
            row["highest_gpu_memory_mib"]
            <= GPU_MEMORY_TARGET / MIB
        )

        assert (
            row["highest_pool_memory_mib"]
            <= MEMORY_POOL_LIMIT / MIB
        )

    print("Benchmark Coverage: PASSED")
    print("Hash Computation Reconciliation: PASSED")
    print("Batch Count Reconciliation: PASSED")
    print("Speedup Reconciliation: PASSED")
    print("Hash Throughput Reconciliation: PASSED")
    print("Benchmark Memory Validation: PASSED")


# ============================================================
# DOCUMENT DETECTION RECONCILIATION
# ============================================================

def validate_detection_records(
    preprocessed_records,
    gpu_results,
    detection_results
):

    pair_records = detection_results["pair_records"]

    document_map = {
        row["document_id"]: row
        for row in preprocessed_records
        if row["status"] == "VALID"
    }

    signatures = gpu_results["signatures"]

    assert len(pair_records) == 21

    expected_pairs = {
        tuple(sorted(pair))
        for pair in combinations(document_map, 2)
    }

    observed_pairs = {
        tuple(sorted([
            row["document_a"],
            row["document_b"]
        ]))
        for row in pair_records
    }

    assert observed_pairs == expected_pairs

    # Independently recalculate every similarity score
    for row in pair_records:

        first_id = row["document_a"]
        second_id = row["document_b"]

        exact_score = jaccard_similarity(
            document_map[first_id]["shingles"],
            document_map[second_id]["shingles"]
        )

        estimated_score = minhash_similarity(
            signatures[first_id],
            signatures[second_id]
        )

        threshold = row["threshold"]

        assert threshold == NEAR_DUPLICATE_THRESHOLD

        assert row["exact_jaccard"] == exact_score

        assert (
            row["gpu_minhash_similarity"]
            == estimated_score
        )

        assert (
            row["cpu_minhash_similarity"]
            == estimated_score
        )

        assert row["absolute_error"] == abs(
            exact_score - estimated_score
        )

        assert row["exact_is_candidate"] == (
            exact_score >= threshold
        )

        assert row["minhash_is_candidate"] == (
            estimated_score >= threshold
        )

        assert row["classification_match"] == (
            row["exact_is_candidate"]
            == row["minhash_is_candidate"]
        )

    # Reconcile detected and verified candidates
    expected_candidates = [
        row for row in pair_records
        if row["minhash_is_candidate"]
    ]

    expected_verified = [
        row for row in expected_candidates
        if row["exact_is_candidate"]
    ]

    assert expected_candidates == (
        detection_results["candidate_records"]
    )

    assert expected_verified == (
        detection_results["verified_candidates"]
    )

    # Recalculate confusion matrix and quality metrics
    recalculated = calculate_detection_metrics(
        pair_records
    )

    reported = detection_results["metrics"]

    for metric, value in recalculated.items():

        np.testing.assert_allclose(
            value,
            reported[metric],
            rtol=1e-9,
            atol=1e-12
        )

    errors = [
        row["absolute_error"]
        for row in pair_records
    ]

    np.testing.assert_allclose(
        np.mean(errors),
        reported["mean_absolute_error"],
        rtol=1e-9
    )

    assert max(errors) == (
        reported["maximum_absolute_error"]
    )

    assert reported["candidate_pairs"] == (
        len(expected_candidates)
    )

    assert reported["verified_candidate_pairs"] == (
        len(expected_verified)
    )

    assert sum(
        row["exact_jaccard"] == 1.0
        for row in pair_records
    ) == reported["identical_shingle_pairs"]

    assert sum(
        NEAR_DUPLICATE_THRESHOLD
        <= row["exact_jaccard"] < 1.0
        for row in pair_records
    ) == reported["exact_near_duplicate_pairs"]

    print("Document Pair Coverage: PASSED")
    print("Similarity Score Reconciliation: PASSED")
    print("Candidate Pair Reconciliation: PASSED")
    print("Confusion Matrix Reconciliation: PASSED")
    print("Detection Metric Reconciliation: PASSED")


# ============================================================
# CONSOLIDATED MINHASH SUMMARY
# ============================================================

def build_minhash_summary(
    preprocessing_records,
    parity_metrics,
    gpu_results,
    performance_results
):

    summary = []

    def add_metric(metric, value, unit, context):

        summary.append({
            "metric": metric,
            "value": value,
            "unit": unit,
            "context": context
        })

    benchmark_records = performance_results[
        "benchmark_records"
    ]

    detection = performance_results[
        "detection_results"
    ]

    metrics = detection["metrics"]

    best = max(
        benchmark_records,
        key=lambda row: row["speedup"]
    )

    largest = max(
        benchmark_records,
        key=lambda row: row["shingle_count"]
    )

    gpu_wins = [
        row for row in benchmark_records
        if row["speedup"] > 1
    ]

    properties = cp.cuda.runtime.getDeviceProperties(0)

    # Hardware and configuration
    add_metric(
        "gpu_name",
        properties["name"].decode("utf-8"),
        "text",
        "GPU hardware"
    )

    add_metric(
        "hash_functions",
        NUM_HASH_FUNCTIONS,
        "functions",
        "MinHash signature length"
    )

    add_metric(
        "hash_seed",
        HASH_SEED,
        "integer",
        "Deterministic coefficient generation"
    )

    add_metric(
        "shingle_size",
        SHINGLE_SIZE,
        "words",
        "Overlapping word shingles"
    )

    add_metric(
        "shingle_batch_size",
        SHINGLE_BATCH_SIZE,
        "shingles",
        "Maximum shingles per GPU batch"
    )

    add_metric(
        "prime_modulus",
        PRIME,
        "integer",
        "Shared CPU/GPU hash modulus"
    )

    # Preprocessing
    add_metric(
        "total_documents",
        len(preprocessing_records),
        "documents",
        "Synthetic document dataset"
    )

    valid_count = sum(
        row["status"] == "VALID"
        for row in preprocessing_records
    )

    add_metric(
        "valid_documents",
        valid_count,
        "documents",
        "Eligible for MinHash"
    )

    add_metric(
        "excluded_documents",
        len(preprocessing_records) - valid_count,
        "documents",
        "Empty or insufficient shingles"
    )

    # CPU/GPU numerical parity
    add_metric(
        "signature_values",
        parity_metrics["total_values"],
        "values",
        "Across all valid documents"
    )

    add_metric(
        "matching_signature_values",
        parity_metrics["total_matching"],
        "values",
        "Exact CPU/GPU matches"
    )

    add_metric(
        "cpu_gpu_signature_equality",
        parity_metrics["equality_percent"],
        "percent",
        "Numerical parity, not detection accuracy"
    )

    # Performance
    add_metric(
        "benchmark_configurations",
        len(benchmark_records),
        "configurations",
        "Repeated numerical MinHash benchmarks"
    )

    add_metric(
        "best_relative_gpu_speedup",
        best["speedup"],
        "x",
        "Best observed numerical MinHash speedup"
    )

    add_metric(
        "best_speedup_workload",
        best["shingle_count"],
        "shingles",
        "Workload with highest relative GPU speedup"
    )

    add_metric(
        "gpu_winning_configurations",
        len(gpu_wins),
        "configurations",
        "Speedup greater than one"
    )

    first_win = (
        min(
            row["shingle_count"]
            for row in gpu_wins
        )
        if gpu_wins
        else "Not observed"
    )

    add_metric(
        "first_observed_gpu_win",
        first_win,
        "shingles",
        "Tested workloads only"
    )

    add_metric(
        "largest_shingle_workload",
        largest["shingle_count"],
        "shingles",
        "Synthetic numerical benchmark"
    )

    add_metric(
        "largest_hash_computation_count",
        largest["hash_computations"],
        "hash evaluations",
        "Per largest signature generation"
    )

    add_metric(
        "largest_workload_cpu_median",
        largest["cpu_median_ms"],
        "ms",
        "Largest numerical workload"
    )

    add_metric(
        "largest_workload_gpu_median",
        largest["gpu_median_ms"],
        "ms",
        "Includes transfers, monitoring and cleanup"
    )

    add_metric(
        "largest_workload_speedup",
        largest["speedup"],
        "x",
        "Relative to CPU implementation"
    )

    add_metric(
        "largest_workload_hash_throughput",
        largest["gpu_hashes_per_second"],
        "hash evaluations/sec",
        "GPU numerical pipeline throughput"
    )

    # Memory allocation comparison
    full_matrix_bytes = (
        largest["shingle_count"]
        * NUM_HASH_FUNCTIONS
        * np.dtype(np.uint64).itemsize
    )

    batch_matrix_bytes = (
        min(
            SHINGLE_BATCH_SIZE,
            largest["shingle_count"]
        )
        * NUM_HASH_FUNCTIONS
        * np.dtype(np.uint64).itemsize
    )

    reduction = (
        1 - batch_matrix_bytes / full_matrix_bytes
    ) * 100

    add_metric(
        "unbatched_matrix_memory",
        full_matrix_bytes / MIB,
        "MiB",
        "Theoretical single full hash matrix"
    )

    add_metric(
        "batched_matrix_memory",
        batch_matrix_bytes / MIB,
        "MiB",
        "Theoretical single batch hash matrix"
    )

    add_metric(
        "theoretical_matrix_memory_reduction",
        reduction,
        "percent",
        "Not measured total VRAM reduction"
    )

    highest_vram = max(
        max(
            row["highest_gpu_memory_mib"]
            for row in benchmark_records
        ),
        max(
            row["highest_gpu_memory_mib"]
            for row in gpu_results["signature_records"]
        ),
        gpu_results["synthetic_validation"][
            "highest_gpu_memory_mib"
        ]
    )

    highest_pool = max(
        max(
            row["highest_pool_memory_mib"]
            for row in benchmark_records
        ),
        max(
            row["highest_pool_memory_mib"]
            for row in gpu_results["signature_records"]
        ),
        gpu_results["synthetic_validation"][
            "highest_pool_memory_mib"
        ]
    )

    add_metric(
        "highest_sampled_vram",
        highest_vram,
        "MiB",
        "Highest observed sample, not true peak"
    )

    add_metric(
        "highest_sampled_pool_memory",
        highest_pool,
        "MiB",
        "Highest observed CuPy pool allocation"
    )

    # Detection quality
    detection_fields = [
        "threshold",
        "total_pairs",
        "identical_shingle_pairs",
        "exact_near_duplicate_pairs",
        "candidate_pairs",
        "verified_candidate_pairs",
        "true_positives",
        "true_negatives",
        "false_positives",
        "false_negatives",
        "precision",
        "recall",
        "accuracy",
        "f1_score",
        "mean_absolute_error",
        "maximum_absolute_error"
    ]

    ratio_metrics = {
        "threshold",
        "precision",
        "recall",
        "accuracy",
        "f1_score",
        "mean_absolute_error",
        "maximum_absolute_error"
    }

    for metric in detection_fields:

        add_metric(
            metric,
            metrics[metric],
            "ratio" if metric in ratio_metrics else "pairs",
            "Synthetic document evaluation"
        )

    add_metric(
        "signature_validation",
        "PASSED",
        "status",
        "Exact CPU/GPU numerical equality"
    )

    add_metric(
        "memory_safety_validation",
        "PASSED",
        "status",
        "Sampled GPU memory within project limits"
    )

    return summary


# ============================================================
# FINAL VALIDATION AND EXPORT
# ============================================================

def finalize_minhash_results(
    preprocessed_records,
    cpu_results,
    gpu_results,
    performance_results
):

    print("\n" + "=" * 90)
    print("STEP 5.5 - FINAL MINHASH VALIDATION AND EXPORT")
    print("=" * 90)

    print("\nRECORD VALIDATION")
    print("-" * 70)

    preprocessing_records = (
        validate_preprocessing_records(
            preprocessed_records
        )
    )

    parity_metrics = validate_signature_records(
        preprocessed_records,
        cpu_results,
        gpu_results
    )

    benchmark_records = performance_results[
        "benchmark_records"
    ]

    detection = performance_results[
        "detection_results"
    ]

    validate_minhash_benchmark_records(
        benchmark_records
    )

    validate_detection_records(
        preprocessed_records,
        gpu_results,
        detection
    )

    # Validate five original similarity comparisons
    similarity_records = gpu_results[
        "similarity_records"
    ]

    assert len(similarity_records) == 5

    for row in similarity_records:

        assert (
            row["cpu_estimated_jaccard"]
            == row["gpu_estimated_jaccard"]
        )

        assert row["validation"] == "PASSED"

    print("Original Similarity Validation: PASSED")

    # Build summary
    summary = build_minhash_summary(
        preprocessing_records,
        parity_metrics,
        gpu_results,
        performance_results
    )

    detection_metrics = [
        {
            "metric": name,
            "value": value
        }

        for name, value in detection["metrics"].items()
    ]

    # Export structured results
    exports = {
        "minhash_preprocessing.csv":
            preprocessing_records,

        "minhash_cpu_signatures.csv":
            cpu_results["signature_records"],

        "minhash_gpu_signatures.csv":
            gpu_results["signature_records"],

        "minhash_similarity_validation.csv":
            similarity_records,

        "minhash_benchmark.csv":
            benchmark_records,

        "document_similarity.csv":
            detection["pair_records"],

        "duplicate_candidates.csv":
            detection["candidate_records"],

        "minhash_detection_metrics.csv":
            detection_metrics,

        "minhash_summary.csv":
            summary
    }

    print("\nCSV EXPORT")
    print("-" * 70)

    for filename, records in exports.items():

        export_minhash_csv(
            filename,
            records
        )

        print()

    # Display performance and detection findings
    print("\n" + "=" * 90)
    print("FINAL MINHASH SUMMARY")
    print("=" * 90)

    for row in summary:

        value = row["value"]

        if isinstance(value, float):
            value = f"{value:.6f}"

        print(
            f"{row['metric']:<43}"
            f"{str(value):>18} "
            f"{row['unit']}"
        )

    # Experiment coverage
    print("\nEXPERIMENT COVERAGE")
    print("-" * 70)

    print(
        "Preprocessed Documents:",
        f"{len(preprocessing_records)}/8"
    )

    print(
        "CPU Signatures:",
        f"{len(cpu_results['signatures'])}/7"
    )

    print(
        "GPU Signatures:",
        f"{len(gpu_results['signatures'])}/7"
    )

    print(
        "Matching Signature Values:",
        f"{parity_metrics['total_matching']}/896"
    )

    print(
        "Benchmark Configurations:",
        f"{len(benchmark_records)}/7"
    )

    print(
        "Document Pair Comparisons:",
        f"{len(detection['pair_records'])}/21"
    )

    print(
        "Detected Candidates:",
        len(detection["candidate_records"])
    )

    print(
        "Verified Candidates:",
        len(detection["verified_candidates"])
    )

    print(
        "Result Files Exported:",
        f"{len(exports)}/9"
    )

    # Final GPU cleanup
    cp.cuda.Device(0).synchronize()

    memory_pool.free_all_blocks()

    snapshot = get_minhash_memory_snapshot()

    print("\nFINAL GPU MEMORY VALIDATION")
    print("-" * 70)

    print(
        f"GPU Used Memory: "
        f"{snapshot['used_bytes'] / MIB:.2f} MiB"
    )

    print(
        "Pool Used Bytes:",
        snapshot["pool_used_bytes"]
    )

    print(
        "Pool Total Bytes:",
        snapshot["pool_total_bytes"]
    )

    assert snapshot["pool_used_bytes"] == 0
    assert snapshot["pool_total_bytes"] == 0

    assert (
        snapshot["used_bytes"]
        <= GPU_MEMORY_TARGET
    )

    print("Memory Cleanup Validation: PASSED")
    print("GPU Memory Safety Check: PASSED")

    print("\n" + "=" * 90)
    print("STEP 5.5: PASSED")
    print("STEP 5 - GPU MINHASH AND DATA CURATION: COMPLETED")
    print("=" * 90)

    return summary


if __name__ == "__main__":

    final_minhash_summary = finalize_minhash_results(
        preprocessed_records,
        cpu_minhash_results,
        gpu_minhash_results,
        minhash_performance_results
    )
