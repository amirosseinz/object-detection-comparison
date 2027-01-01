import csv
import io
import json
import logging
import tempfile
import unittest
from http.cookies import SimpleCookie
from pathlib import Path
from unittest.mock import Mock, call, patch
from werkzeug.test import Client
from werkzeug.wrappers import Response

from inference_response import parse_detections


def response(boxes=None, scores=None, classes=None, count=None):
    prediction = {
        'detection_boxes': boxes if boxes is not None else [[0.1, 0.2, 0.7, 0.8]],
        'detection_scores': scores if scores is not None else [0.9],
        'detection_classes': classes if classes is not None else [1.0],
    }
    if count is not None:
        prediction['num_detections'] = count
    return {'predictions': [prediction]}


class ResponseValidationTests(unittest.TestCase):
    def test_valid_detections_and_threshold_boundary(self):
        body = response(boxes=[[0, 0, 1, 1]] * 3, scores=[0.9, 0.5, 0.2], classes=[1.0, 2.0, 3.0])
        self.assertEqual(parse_detections(body, 0.5), [([0, 0, 1, 1], 0.9, 1)])

    def test_valid_empty_output(self):
        self.assertEqual(parse_detections(response([], [], []), 0.5), [])

    def test_num_detections_excludes_padding(self):
        body = response(boxes=[[0, 0, 1, 1], []], scores=[0.9, None], classes=[1, None], count=1.0)
        self.assertEqual(len(parse_detections(body, 0.5)), 1)
        self.assertEqual(parse_detections(response(count=0.0), 0.5), [])

    def test_missing_or_wrong_prediction_structure_fails(self):
        for body in (None, [], {}, {'predictions': []}, {'predictions': [None]},
                     {'predictions': [{}]}, {'predictions': [{}, {}]}, {'error': 'Model failed'}):
            with self.subTest(body=body):
                with self.assertRaises(ValueError):
                    parse_detections(body, 0.5)

    def test_inconsistent_lengths_fail_instead_of_truncating(self):
        for field in ('detection_boxes', 'detection_scores', 'detection_classes'):
            body = response()
            body['predictions'][0][field] = []
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    parse_detections(body, 0.5)

    def test_invalid_boxes_scores_classes_and_counts_fail(self):
        for field, values in {
            'detection_boxes': [[[0, 0, 1]], [[0, 0, float('inf'), 1]], [[1, 0, 0, 1]], [[False, 0, 1, 1]]],
            'detection_scores': [[float('nan')], [-0.1], [1.1], [True], ['0.9']],
            'detection_classes': [[1.5], [-1], [True], [float('inf')]],
            'num_detections': [-1, 2, 0.5, True, '1'],
        }.items():
            for value in values:
                body = response()
                body['predictions'][0][field] = value
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        parse_detections(body, 0.5)


class InferenceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Import the real app with only its external model health request mocked.
        logging.disable(logging.CRITICAL)
        with patch('requests.get', return_value=Mock(status_code=200)):
            import app
        cls.module = app

    @classmethod
    def tearDownClass(cls):
        logging.disable(logging.NOTSET)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.config = patch.dict(self.module.app.config, {
            'RESULTS_DETAILS_FOLDER': str(self.root / 'details'),
            'CLASSIFIED_FOLDER_A': str(self.root / 'model-a'),
            'CLASSIFIED_FOLDER_B': str(self.root / 'model-b'),
            'UPLOAD_FOLDER': str(self.root / 'uploads'),
            'STATIC_FOLDER': str(self.root / 'static'),
            'RESULTS_CSV': str(self.root / 'results.csv'),
            'TESTING': True,
            'SECRET_KEY': 'fixture-key',
        })
        self.config.start()
        self.addCleanup(self.config.stop)
        self.image = self.root / 'image.png'
        self.module.Image.new('RGB', (48, 48)).save(self.image)

    def process(self, body):
        upstream = Mock()
        upstream.json.return_value = body
        with patch.object(self.module.requests, 'post', return_value=upstream):
            return self.module.process_image_with_model(
                str(self.image), 'http://model.test/predict', str(self.root / 'output'), 'fixture', 'model_a',
            )

    def write_mixed_results(self):
        self.module.init_csv()
        rows = [
            ['new', '2025-04-23 13:02:00.000000', 'new.png', '/app/originals/new.png',
             150, '', 1.5, 2, '', 2.0, 0],
            ['bad-number', '2025-04-23 13:01:00.000000', 'bad-number.png', '/app/originals/bad-number.png',
             130, '', 'invalid', 0, '', 2.0, 0],
            ['bad-date', 'invalid', 'bad-date.png', '/app/originals/bad-date.png',
             140, '', 1.25, 0, '', 2.0, 0],
            ['old', '2025-04-23 13:00:00.000000', 'old.png', '/app/originals/old.png',
             120, '', 1.25, 0, '', 2.0, 3],
            ['truncated', '2025-04-23 13:03:00.000000', 'truncated.png'],
            ['blank-time', '2025-04-23 13:04:00.000000', 'blank-time.png', '/app/originals/blank-time.png',
             150, '', '', 0, '', 2.0, 0],
            ['nan-time', '2025-04-23 13:05:00.000000', 'nan-time.png', '/app/originals/nan-time.png',
             150, '', 1.25, 0, '', 'NaN', 0],
            ['negative-count', '2025-04-23 13:06:00.000000', 'negative-count.png', '/app/originals/negative-count.png',
             150, '', 1.25, -1, '', 2.0, 0],
        ]
        with (self.root / 'results.csv').open('a', encoding='utf-8', newline='') as file:
            csv.writer(file).writerows(rows)

    def test_comparison_route_keeps_valid_results_readable_after_bad_rows(self):
        self.write_mixed_results()
        client = Client(self.module.app, Response)
        for image_id, size, elapsed in (('old', 120, 1.25), ('new', 150, 1.5)):
            with self.subTest(image_id=image_id):
                result = client.get(f'/api/comparison/{image_id}')
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.json['image']['file_size'], size)
                self.assertEqual(result.json['inferences']['model_a']['inference_time'], elapsed)
        for image_id in ('bad-number', 'bad-date', 'truncated', 'blank-time', 'nan-time', 'negative-count'):
            with self.subTest(image_id=image_id):
                self.assertEqual(client.get(f'/api/comparison/{image_id}').status_code, 404)

    def test_recent_results_skip_bad_rows_and_keep_chronological_order(self):
        self.write_mixed_results()
        result = Client(self.module.app, Response).get('/results')
        self.assertEqual(result.status_code, 200)
        body = result.get_data(as_text=True)
        self.assertLess(body.index('new.png'), body.index('old.png'))
        for stem in ('bad-number', 'bad-date', 'truncated', 'blank-time', 'nan-time', 'negative-count'):
            self.assertNotIn(f'{stem}.png', body)

    def test_dashboard_and_api_metrics_count_only_valid_comparison_rows(self):
        self.write_mixed_results()
        client = Client(self.module.app, Response)
        result = client.get('/api/metrics')
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json, {
            'total_images': 2,
            'model_a': {'avg_time': 1.375, 'total_detections': 2, 'avg_detections': 1.0},
            'model_b': {'avg_time': 2.0, 'total_detections': 3, 'avg_detections': 1.5},
        })
        dashboard = client.get('/metrics')
        self.assertEqual(dashboard.status_code, 200)
        self.assertIn('Aggregate statistics from 2 processed images', dashboard.get_data(as_text=True))

    def test_readiness_uses_configured_model_names_and_versions(self):
        ready = Mock(status_code=200)
        ready.json.return_value = {'model_version_status': [
            {'version': '7', 'state': 'AVAILABLE', 'status': {'error_code': 'OK'}},
        ]}
        with patch.multiple(self.module,
                            TF_SERVING_URL_MODEL_A='http://a.test/v1/models/renamed/versions/7:predict',
                            TF_SERVING_URL_MODEL_B='http://b.test/v1/models/other/labels/live:predict'), \
                patch.object(self.module.requests, 'get', return_value=ready) as get:
            result = Client(self.module.app, Response).get('/ready')
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json, {'status': 'ready', 'tf_serving': {
            'model_a_available': True, 'model_b_available': True,
        }})
        self.assertEqual(get.call_args_list, [
            call('http://a.test/v1/models/renamed/versions/7', timeout=5),
            call('http://b.test/v1/models/other/labels/live', timeout=5),
        ])

    def test_readiness_blocks_when_a_model_is_loading_or_unreachable(self):
        ready = Mock(status_code=200)
        ready.json.return_value = {'model_version_status': [{'state': 'AVAILABLE'}]}
        loading = Mock(status_code=200)
        loading.json.return_value = {'model_version_status': [{'state': 'LOADING'}]}
        malformed = Mock(status_code=200)
        malformed.json.side_effect = ValueError('invalid JSON')
        failed = Mock(status_code=200)
        failed.json.return_value = {'model_version_status': [
            {'state': 'AVAILABLE', 'status': {'error_code': 'INTERNAL'}},
        ]}
        client = Client(self.module.app, Response)
        expected = {'model_a_available': True, 'model_b_available': False}
        for unavailable in (loading, malformed, failed, self.module.requests.exceptions.Timeout()):
            with self.subTest(unavailable=unavailable), patch.object(
                self.module.requests, 'get', side_effect=[ready, unavailable, ready, unavailable],
            ):
                readiness = client.get('/ready')
                self.assertEqual(readiness.status_code, 503)
                self.assertEqual(readiness.json, {'status': 'not_ready', 'tf_serving': expected})
                health = client.get('/health')
                self.assertEqual(health.status_code, 200)
                self.assertEqual(health.json['tf_serving'], expected)

    def test_malformed_response_cannot_create_successful_detection_details(self):
        result = self.process({'predictions': [{}]})
        self.assertFalse(result['success'])
        self.assertFalse(result['details_saved'])
        self.assertIn('requires', result['error'])
        self.assertFalse((self.root / 'details' / 'fixture_model_a.json').exists())

    def test_empty_detection_is_a_successful_inference(self):
        result = self.process(response([], [], []))
        self.assertTrue(result['success'])
        self.assertEqual(result['detection_count'], 0)
        self.assertEqual(json.loads((self.root / 'details' / 'fixture_model_a.json').read_text()), [])

    def test_valid_response_preserves_saved_detection_schema(self):
        result = self.process(response())
        self.assertTrue(result['success'])
        self.assertEqual(result['detections'], [{
            'class_id': 1, 'class_name': self.module.LABEL_MAP[1], 'confidence': 0.9,
            'bbox_normalized': [0.1, 0.2, 0.7, 0.8],
        }])
        self.assertTrue(Path(result['output_filepath']).is_file())

    def test_upload_route_reports_failed_model_to_user(self):
        bad, good = Mock(), Mock()
        bad.json.return_value = {'predictions': [{}]}
        good.json.return_value = response([], [], [])
        with patch.object(self.module.requests, 'post', side_effect=[bad, good]):
            client = Client(self.module.app, Response)
            result = client.post('/inference', data={
                'file': (io.BytesIO(self.image.read_bytes()), 'fixture.png'),
            })
            self.assertEqual(result.status_code, 302)
            cookies = SimpleCookie()
            cookies.load(result.headers['Set-Cookie'])
            serializer = self.module.app.session_interface.get_signing_serializer(self.module.app)
            messages = serializer.loads(cookies['session'].value)['_flashes']
            self.assertTrue(any(kind == 'warning' and 'Model A failed' in message for kind, message in messages))

    def test_invalid_uploads_never_create_results(self):
        png = self.image.read_bytes()
        with patch.object(self.module.requests, 'post') as post:
            client = Client(self.module.app, Response)
            for payload, filename in ((b'plain text', 'text.png'),
                                      (png[:len(png) // 2], 'partial.png'),
                                      (png, 'mislabeled.jpg')):
                with self.subTest(filename=filename):
                    result = client.post('/inference', data={
                        'file': (io.BytesIO(payload), filename),
                    }, follow_redirects=True)
                    self.assertEqual(result.status_code, 200)
                    self.assertTrue('Upload a readable JPEG or PNG with the correct extension.'
                                    in result.get_data(as_text=True), 'Missing upload validation message')
            self.assertEqual(post.call_count, 0)
        self.assertFalse((self.root / 'uploads').exists())
        self.assertFalse((self.root / 'results.csv').exists())

    def test_valid_jpeg_upload_rewinds_stream_before_saving(self):
        self.module.init_csv()
        image = io.BytesIO()
        with self.module.Image.new('RGB', (20, 24), 'blue') as fixture:
            fixture.save(image, format='JPEG')
        expected = image.getvalue()
        ok = Mock()
        ok.json.return_value = response([], [], [])
        with patch.object(self.module.requests, 'post', return_value=ok) as post:
            result = Client(self.module.app, Response).post('/inference', data={
                'file': (io.BytesIO(expected), 'fixture.JPEG'),
            })
        self.assertEqual(result.status_code, 302)
        self.assertIn('/results?id=', result.headers['Location'])
        self.assertEqual(post.call_count, 2)
        saved, = (self.root / 'uploads').iterdir()
        self.assertEqual(saved.read_bytes(), expected)

    def test_sample_route_reports_model_failure_and_preserves_successful_details(self):
        sample_folder = self.root / 'static' / 'originals'
        sample_folder.mkdir(parents=True)
        (sample_folder / 'fixture.png').write_bytes(self.image.read_bytes())
        self.module.init_csv()
        bad, good = Mock(), Mock()
        bad.json.return_value = {'predictions': [{}]}
        good.json.return_value = response([], [], [])
        with patch.object(self.module.requests, 'post', side_effect=[bad, good]) as post:
            client = Client(self.module.app, Response)
            result = client.get('/inference?sample=fixture.png', follow_redirects=True)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(post.call_count, 2)
        self.assertIn('Model A failed to process the image.', result.get_data(as_text=True))
        self.assertNotIn('Model B failed', result.get_data(as_text=True))
        files = list((self.root / 'details').glob('*.json'))
        self.assertEqual(len(files), 1)
        self.assertTrue(files[0].name.endswith('_model_b.json'))
        self.assertEqual(json.loads(files[0].read_text()), [])

    def test_unavailable_sample_reports_error_without_calling_models(self):
        with patch.object(self.module.requests, 'post') as post:
            client = Client(self.module.app, Response)
            result = client.get('/inference?sample=missing.png', follow_redirects=True)
        self.assertEqual(result.status_code, 200)
        self.assertIn('Sample image is unavailable.', result.get_data(as_text=True))
        post.assert_not_called()
        self.assertFalse((self.root / 'uploads').exists())


if __name__ == '__main__':
    unittest.main()
