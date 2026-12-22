# Wildlife detection serving comparison

A Flask application for uploading one image, running it against two TensorFlow Serving detectors, and inspecting the resulting bounding boxes. The request invokes SSD and Faster R-CNN sequentially. The UI and REST endpoints expose individual model results and recorded elapsed times.

## What the repository can reproduce

```bash
python benchmark_logs.py --originals originals
```

This command summarises the bundled CSV without running either model. The recorded sample contains 41 requests and 13 distinct original filenames.

| Logged elapsed time | SSD | Faster R-CNN |
|---|---:|---:|
| Median | 2.624 s | 2.777 s |
| 95th percentile | 14.595 s | 6.952 s |
| Requests where it was faster | 23 | 18 |

The median within-request difference (Faster R-CNN minus SSD) is 0.056 seconds. The timings cover image preparation, HTTP inference and result processing. They include an unknown mix of warm and cold requests. The CSV has no per-model success flag or hardware metadata, and filenames repeat. These results characterise the historical log, with no claim about model-only speed, accuracy or behaviour on new data. [Recorded counts and input hash](benchmark_results.json).

With `--originals`, the script matches every row to a bundled file using the saved basename and recorded file size, then groups the requests by the file's SHA-256. The 41 requests represent 25 distinct file contents, and one file accounts for 8 requests. Giving every group equal weight, the median of the within-group median differences is **−0.060 s**. Faster R-CNN has the lower median paired time in 14 groups and SSD in 11. The direction changes when repeated requests stop carrying extra weight.

The groups describe exact files. Re-encoded copies may form separate groups, and the historical log recorded no file hash to authenticate the original at request time. The report includes a hash of the current request-to-content mapping. Omit `--originals` for the CSV-only summary.

Audit the archived detection counts alongside the timings:

```bash
python benchmark_logs.py --details results_details
```

The audit compares the number of detection objects in each saved JSON file with the model's logged count. It separates missing files, invalid records, and count mismatches. An empty list matches a logged count of zero. Both models have matching counts for **26 of 41 requests**. The median paired gap is **−0.141 s** in that subset, compared with **+0.056 s** across the full log. Archive coverage may be selective. A count match only checks consistency between the saved files and the CSV.

## Run inference with model weights

The Git checkout includes SavedModel graphs and label maps. It requires matching TensorFlow variable files to serve predictions. Install both complete SavedModels under `models/ssd/1/` and `models/faster_rcnn/1/`, including their `variables/` directories. Keep their output signatures and class IDs consistent with the app.

The inference path requires one TensorFlow Serving prediction object with equally sized `detection_boxes`, `detection_scores` and `detection_classes` arrays. Active detections require finite, ordered box coordinates, probability scores and integer class IDs. Optional `num_detections` limits processing to the active entries, excluding padding. A valid response with zero detections succeeds. Missing fields, inconsistent array lengths and invalid values return a failed inference and the upload route displays a model failure warning.

Uploads and direct sample requests both show which model failed after redirecting to the results page. An unavailable sample returns to the upload page with an error and skips inference.

Run the response and route regression tests with `python -m unittest test_inference_response -v` in an environment with the Flask application dependencies. These tests use generated fixture images and mocked model responses. Live validation with the complete trained weights remains separate. The legacy CSV continues to contain timings without model success flags.

```bash
docker compose up --build
curl http://localhost/health
curl -f http://localhost/ready
curl -F file=@wildlife.jpg http://localhost/inference
```

The [original Docker image listing](https://hub.docker.com/r/ahakrami98/object-detection-comparison) is retained as a legacy distribution reference. The offline analysis requires Python and the checked-in CSV.

[API](docs/API.md) · [Architecture](docs/ARCHITECTURE.md) · [Training notebook repository](https://github.com/amirosseinz/sub-saharan-wildlife-object-detection)

The serving label map uses lion for class 3. The companion training pre-processing notebook lists eland. Model lineage and evaluation inputs must be reconciled before associating the published training AP with the serving timings.
