import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import inference

with patch.object(inference.ModelManager, 'load', lambda self: self):
    import app as dashboard


class ImageEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.image_path = Path(self.temp_dir.name) / 'sample.png'
        Image.new('RGB', (64, 48), (80, 120, 160)).save(self.image_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_image_analysis_returns_original_and_model_sized_preview(self):
        with patch.object(dashboard, 'ensure_model'), \
                patch.object(dashboard.manager, 'predict_rgb', return_value=.8):
            output = dashboard.run_image(
                str(self.image_path), .5, .05, [], None, dashboard.gr.Progress()
            )

        self.assertEqual(len(output), 10)
        self.assertEqual(output[6], str(self.image_path))
        model_input = output[7]
        if model_input is None:
            self.fail('Model input preview should be returned after a successful analysis.')
        self.assertEqual(model_input.shape, (224, 224, 3))
        self.assertEqual(model_input.dtype, np.uint8)
        self.assertIsNone(output[8])
        self.assertTrue(output[9].empty)
        self.assertEqual(output[0], '### FAKE\n\n**Fake score** · 80.0%')

    def test_compression_comparison_is_opt_in_and_bounded(self):
        scores = [.5, .51, .52, .53]
        with patch.object(dashboard, 'ensure_model'), \
                patch.object(dashboard.manager, 'predict_rgb', side_effect=scores) as predict:
            result = dashboard.run_compression_test(str(self.image_path))

        self.assertEqual(predict.call_count, 4)
        self.assertEqual(result['Version'].tolist(), ['Original', 'JPEG 90%', 'JPEG 70%', 'JPEG 50%'])
        self.assertEqual(result['P(fake)'].tolist(), scores)

    def test_gradcam_returns_a_rgb_overlay_for_a_compatible_model(self):
        import tensorflow as tf

        image = tf.keras.Input(shape=(224, 224, 3))
        augmented = tf.keras.layers.Activation('linear', name='data_augmentation')(image)
        backbone_input = tf.keras.Input(shape=(224, 224, 3))
        activation = tf.keras.layers.Conv2D(
            4, 3, strides=32, padding='same', activation='relu', name='top_activation'
        )(backbone_input)
        backbone = tf.keras.Model(backbone_input, activation, name='efficientnetb0')
        features = backbone(augmented)
        pooled = tf.keras.layers.GlobalAveragePooling2D(
            name='global_average_pooling2d'
        )(features)
        dropped = tf.keras.layers.Dropout(0, name='dropout')(pooled)
        score = tf.keras.layers.Dense(1, activation='sigmoid', name='dense')(dropped)
        model = tf.keras.Model(image, score)

        manager = inference.ModelManager('unused.keras')
        manager.model = model
        overlay = manager.gradcam_rgb(np.full((224, 224, 3), 128, dtype=np.uint8))

        self.assertEqual(overlay.shape, (224, 224, 3))
        self.assertEqual(overlay.dtype, np.uint8)
        self.assertTrue(np.isfinite(overlay).all())


if __name__ == '__main__':
    unittest.main()
