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


if __name__ == "__main__":
    unittest.main()
