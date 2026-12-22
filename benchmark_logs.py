"""Summarise paired elapsed times from the historical serving CSV."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def summary(values):
    ordered = sorted(values)
    return {
        "median_seconds": round(statistics.median(values), 6),
        "p95_nearest_rank_seconds": round(ordered[math.ceil(0.95 * len(ordered)) - 1], 6),
        "min_seconds": round(ordered[0], 6),
        "max_seconds": round(ordered[-1], 6),
    }


def original_digest(row, originals, line):
    # Historical paths may come from another OS or machine. Use the basename
    # only and resolve it inside the directory supplied by the caller.
    name = (row.get("original_filepath") or "").replace("\\", "/").rsplit("/", 1)[-1]
    path = (originals / name).resolve()
    if not name or path.parent != originals or not path.is_file():
        raise ValueError(f"Missing bundled original at CSV line {line}")
    try:
        expected_size = int(row.get("file_size") or "")
    except ValueError:
        raise ValueError(f"Invalid original file size at CSV line {line}") from None
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as image:
        for block in iter(lambda: image.read(1024 * 1024), b""):
            size += len(block)
            digest.update(block)
    if size != expected_size:
        raise ValueError(f"Original file size differs from CSV at line {line}")
    return digest.hexdigest()


def detail_status(row, model, details):
    filename = f"{row['image_id']}_model_{model}.json"
    path = details / filename
    if path.name != filename or path.resolve().parent != details:
        return "invalid"
    try:
        detections = json.loads(path.read_text(encoding="utf-8"))
        expected = int(row.get(f"model_{model}_detection_count") or "")
    except FileNotFoundError:
        return "missing"
    except (ValueError, OSError):
        return "invalid"
    if expected < 0 or not isinstance(detections, list) or not all(isinstance(item, dict) for item in detections):
        return "invalid"
    return "matching_count" if len(detections) == expected else "count_mismatch"


def benchmark(path, *, originals=None, details=None):
    pairs = {}
    names = Counter()
    content_groups = defaultdict(list)
    content_by_id = {}
    detail_counts = {model: dict.fromkeys(("matching_count", "count_mismatch", "missing", "invalid"), 0)
                     for model in ("a", "b")}
    matching_gaps = []
    if originals is not None:
        originals = originals.resolve()
    if details is not None:
        details = details.resolve()
        if not details.is_dir():
            raise ValueError("Archived details path must be an existing directory")
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            key = row["image_id"]
            if not key or key in pairs:
                raise ValueError(f"Missing or repeated image ID: {key!r}")
            a, b = (float(row[f"model_{m}_inference_time"]) for m in ("a", "b"))
            if not all(math.isfinite(value) and value > 0 for value in (a, b)):
                raise ValueError(f"Expected positive, finite elapsed times for image {key}")
            pairs[key] = (a, b)
            names[row["original_filename"]] += 1
            if originals is not None:
                digest = original_digest(row, originals, reader.line_num)
                content_groups[digest].append(b - a)
                content_by_id[key] = digest
            if details is not None:
                statuses = {model: detail_status(row, model, details) for model in detail_counts}
                for model, status in statuses.items():
                    detail_counts[model][status] += 1
                if all(status == "matching_count" for status in statuses.values()):
                    matching_gaps.append(b - a)
    if not pairs:
        raise ValueError("The CSV contains no timing pairs.")

    a_times, b_times = zip(*pairs.values())
    report = {
        "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "logged_requests": len(pairs),
        "distinct_original_filenames": len(names),
        "ssd_model_a": summary(a_times),
        "faster_rcnn_model_b": summary(b_times),
        "median_paired_gap_b_minus_a_seconds": round(
            statistics.median(b - a for a, b in pairs.values()), 6,
        ),
        "model_a_faster_requests": sum(a < b for a, b in pairs.values()),
        "model_b_faster_requests": sum(b < a for a, b in pairs.values()),
        "ties": sum(b == a for a, b in pairs.values()),
    }
    if originals is not None:
        # Keep the SSD and Faster R-CNN measurements paired within each request.
        gaps = [statistics.median(group) for group in content_groups.values()]
        content_mapping = json.dumps(content_by_id, sort_keys=True, separators=(",", ":"))
        report["by_original_content"] = {
            "content_mapping_sha256": hashlib.sha256(content_mapping.encode("utf-8")).hexdigest(),
            "distinct_file_contents": len(content_groups),
            "largest_group_requests": max(map(len, content_groups.values())),
            "median_of_group_median_gaps_b_minus_a_seconds": round(statistics.median(gaps), 6),
            "model_a_faster_groups": sum(gap > 0 for gap in gaps),
            "model_b_faster_groups": sum(gap < 0 for gap in gaps),
            "ties": sum(gap == 0 for gap in gaps),
        }
    if details is not None:
        report["archived_details"] = {
            "model_a": detail_counts["a"],
            "model_b": detail_counts["b"],
            "requests_with_both_counts_matching": len(matching_gaps),
            "median_paired_gap_b_minus_a_seconds": (
                round(statistics.median(matching_gaps), 6) if matching_gaps else None
            ),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", type=Path, default=Path(__file__).with_name("detection_results.csv"),
    )
    parser.add_argument("--originals", type=Path, help="Also compare timings grouped by exact original file bytes")
    parser.add_argument("--details", type=Path, help="Audit bundled detection counts and summarise matching timing pairs")
    args = parser.parse_args()
    try:
        report = benchmark(args.csv, originals=args.originals, details=args.details)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Benchmark failed: {error}\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
