import csv
import tempfile
import unittest
from pathlib import Path

from benchmark_logs import benchmark


class ContentWeightedBenchmarkTests(unittest.TestCase):
    def test_identical_bytes_group_across_names_and_distinct_bytes_do_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            originals = root / "originals"
            originals.mkdir()
            for name, content in (("one.png", b"a"), ("two.png", b"a"), ("three.png", b"b")):
                (originals / name).write_bytes(content)
            csv_path = root / "log.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["image_id", "original_filename", "original_filepath", "file_size",
                                 "model_a_inference_time", "model_b_inference_time"])
                writer.writerows([
                    ("one", "first.png", "/app/originals/one.png", 1, 1, 4),
                    ("two", "second.png", r"C:\originals\two.png", 1, 1, 2),
                    ("three", "first.png", "/app/originals/three.png", 1, 5, 1),
                ])
            report = benchmark(csv_path, originals=originals)
            groups = report.pop("by_original_content")
            self.assertEqual(report, benchmark(csv_path))
            self.assertEqual(groups["distinct_file_contents"], 2)
            self.assertEqual(groups["largest_group_requests"], 2)
            self.assertEqual(groups["median_of_group_median_gaps_b_minus_a_seconds"], -1)
            self.assertEqual((groups["model_a_faster_groups"], groups["model_b_faster_groups"]), (1, 1))
            (originals / "three.png").write_bytes(b"changed size")
            with self.assertRaisesRegex(ValueError, "size differs"):
                benchmark(csv_path, originals=originals)
            (originals / "three.png").unlink()
            with self.assertRaisesRegex(ValueError, "Missing bundled original"):
                benchmark(csv_path, originals=originals)


class ArchivedDetailsTests(unittest.TestCase):
    def test_details_counts_and_paired_median_use_only_matching_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            details = root / "details"
            details.mkdir()
            log = root / "log.csv"
            with log.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["image_id", "original_filename", "model_a_inference_time", "model_b_inference_time",
                                 "model_a_detection_count", "model_b_detection_count"])
                writer.writerows([
                    ("pair", "one.png", 2, 1, 0, 1),
                    ("missing", "two.png", 2, 12, 0, 1),
                    ("mismatch", "three.png", 2, 12, 1, 0),
                    ("malformed", "four.png", 2, 12, 1, 0),
                ])
            for name, contents in {
                "pair_model_a.json": "[]", "pair_model_b.json": "[{}]",
                "missing_model_b.json": "[{}]",
                "mismatch_model_a.json": "[]", "mismatch_model_b.json": "[]",
                "malformed_model_a.json": "{", "malformed_model_b.json": "[null]",
            }.items():
                (details / name).write_text(contents, encoding="utf-8")

            report = benchmark(log, details=details)
            audited = report.pop("archived_details")
            self.assertEqual(report, benchmark(log))
            self.assertEqual(audited, {
                "model_a": {"matching_count": 1, "missing": 1, "count_mismatch": 1, "invalid": 1},
                "model_b": {"matching_count": 3, "missing": 0, "count_mismatch": 0, "invalid": 1},
                "requests_with_both_counts_matching": 1,
                "median_paired_gap_b_minus_a_seconds": -1,
            })
            (details / "pair_model_a.json").unlink()
            empty = benchmark(log, details=details)["archived_details"]
            self.assertEqual(empty["requests_with_both_counts_matching"], 0)
            self.assertIsNone(empty["median_paired_gap_b_minus_a_seconds"])


if __name__ == "__main__":
    unittest.main()
