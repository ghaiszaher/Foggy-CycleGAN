import os
import tempfile
import unittest
from pathlib import Path

import tensorflow as tf

from lib.dataset import DatasetInitializer
from lib.models import ModelsBuilder
from lib.plot import plot_clear2fog_intensity
from lib.train import Trainer


class WorkflowTests(unittest.TestCase):
    def test_notebook_inference_with_reloaded_weights(self):
        image_path = Path(__file__).resolve().parents[1] / "custom-images/input/image.png"
        image = tf.io.decode_png(tf.io.read_file(str(image_path)), channels=3)
        image, _ = DatasetInitializer(256, 256).preprocess_image_test(image, 0)
        inputs = (image[None], tf.constant([[-0.2]]))

        builder = ModelsBuilder()
        generator = builder.build_generator()
        prediction = generator(inputs, training=False)
        self.assertEqual(prediction.shape, (1, 256, 256, 3))
        tf.debugging.assert_all_finite(prediction, "Inference produced non-finite pixels")

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = os.path.join(directory, "generator.weights.h5")
            generator.save_weights(checkpoint)
            restored = builder.build_generator()
            restored.load_weights(checkpoint)
            _, foggy = plot_clear2fog_intensity(restored, image, 0.4, close_fig=True)
            tf.debugging.assert_near(foggy, prediction[0] * 0.5 + 0.5)
            encoded = tf.io.encode_png(tf.image.convert_image_dtype(foggy, tf.uint8))
            self.assertEqual(tf.io.decode_png(encoded, channels=3).shape, (256, 256, 3))

    def test_training_updates_all_four_models(self):
        # Exercise the trainer and both discriminator signatures with tiny models.
        def generator():
            image = tf.keras.Input(shape=(8, 8, 3))
            intensity = tf.keras.Input(shape=(1,))
            tiled = tf.keras.layers.RepeatVector(64)(intensity)
            tiled = tf.keras.layers.Reshape((8, 8, 1))(tiled)
            features = tf.keras.layers.Concatenate()([image, tiled])
            output = tf.keras.layers.Conv2D(3, 1, activation="tanh")(features)
            return tf.keras.Model([image, intensity], output)

        def discriminator(use_intensity):
            image = tf.keras.Input(shape=(8, 8, 3))
            if use_intensity:
                intensity = tf.keras.Input(shape=(1,))
                tiled = tf.keras.layers.RepeatVector(64)(intensity)
                tiled = tf.keras.layers.Reshape((8, 8, 1))(tiled)
                features = tf.keras.layers.Concatenate()([image, tiled])
                return tf.keras.Model([image, intensity], tf.keras.layers.Conv2D(1, 1)(features))
            return tf.keras.Model(image, tf.keras.layers.Conv2D(1, 1)(image))

        clear = (tf.ones((2, 8, 8, 3)) * 0.1, tf.constant([[0.2], [0.4]]))
        fog = (tf.ones((2, 8, 8, 3)) * 0.5, tf.constant([[0.3], [0.5]]))

        for use_intensity in (False, True):
            with self.subTest(use_intensity=use_intensity):
                models = [generator(), generator(), discriminator(use_intensity), discriminator(False)]
                trainer = Trainer(*models)
                initial = [tf.identity(model.trainable_variables[0]) for model in models]
                losses = trainer.train_step(clear, fog, use_intensity_for_fog_discriminator=use_intensity)
                tf.debugging.assert_all_finite(tf.stack(losses), "Training produced non-finite losses")
                for model, before in zip(models, initial):
                    self.assertTrue(tf.reduce_any(model.trainable_variables[0] != before))
