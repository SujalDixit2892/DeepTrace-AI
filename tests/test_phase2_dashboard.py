import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import inference

with patch.object(inference.ModelManager, 'load', lambda self: self):
    import app as dashboard

import video_utils


class DashboardHistoryTests(unittest.TestCase):
    def test_history_is_capped_and_newest_analysis_is_first_in_table(self):
        history = []
        for index in range(dashboard.HISTORY_LIMIT + 3):
            history, _, _ = dashboard.record_analysis(
                history, 'Image', f'/tmp/image-{index}.png', 'REAL', .1, .5, .05
            )

        summary, table = dashboard.history_view(history)

        self.assertEqual(len(history), dashboard.HISTORY_LIMIT)
        self.assertEqual(table.iloc[0]['File'], 'image-27.png')
        self.assertEqual(table.iloc[-1]['File'], 'image-3.png')
        self.assertIn('25 recent analyses', summary)

    def test_threshold_simulation_reclassifies_without_changing_scores(self):
        latest = {'media': 'Image', 'fake_score': .68}

        result = dashboard.simulate_threshold(.7, .05, latest)

        self.assertTrue(result.startswith('### INCONCLUSIVE'))
        self.assertEqual(latest['fake_score'], .68)
        self.assertIn('Simulation only', result)

    def test_video_simulation_uses_frame_agreement(self):
        latest = {'media': 'Video', 'frame_scores': [.8, .7, .2, .9]}

        self.assertTrue(dashboard.simulate_threshold(.5, .05, latest).startswith('### FAKE'))
        self.assertTrue(dashboard.simulate_threshold(.7, .05, latest).startswith('### INCONCLUSIVE'))


class VideoScoreRetentionTests(unittest.TestCase):
    def test_analyze_video_returns_full_precision_sampled_scores(self):
        class FakeCapture:
            def __init__(self):
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                return {
                    video_utils.cv2.CAP_PROP_FPS: 2.0,
                    video_utils.cv2.CAP_PROP_FRAME_COUNT: 4,
                }[prop]

            def read(self):
                if self.index >= 4:
                    return False, None
                self.index += 1
                return True, np.zeros((16, 16, 3), dtype=np.uint8)

            def release(self):
                pass

        scores = iter([.123456789, .987654321])
        with tempfile.NamedTemporaryFile(suffix='.mp4') as video:
            with patch.object(video_utils.cv2, 'VideoCapture', return_value=FakeCapture()):
                result = video_utils.analyze_video(video.name, lambda frame: next(scores))

        self.assertEqual(result['frame_scores'], [.123456789, .987654321])
        self.assertEqual(len(result['chart_data']), 2)


if __name__ == '__main__':
    unittest.main()
