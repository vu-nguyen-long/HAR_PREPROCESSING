"""
EXP05 - Optimized Data Augmentation.

Dataset: V1.1
Reference experiment: EXP03

Reduced geometric transformations to preserve
human posture information.

Applied to training data only.
"""

import tensorflow as tf
from tensorflow import keras


SEED = 42
IMAGE_SHAPE = (224, 224, 3)

ROTATION_FACTOR = 0.0125
TRANSLATION_FACTOR = 0.02
ZOOM_FACTOR = 0.02
CONTRAST_FACTOR = 0.1
BRIGHTNESS_FACTOR = 0.1


def build_optimized_augmentation(seed=SEED):
    """
    Build the EXP05 augmentation pipeline.
    """

    return keras.Sequential(
        [
            keras.layers.RandomFlip(
                mode="horizontal",
                seed=seed
            ),

            keras.layers.RandomRotation(
                factor=ROTATION_FACTOR,
                fill_mode="constant",
                fill_value=0.0,
                interpolation="bilinear",
                seed=seed + 1
            ),

            keras.layers.RandomTranslation(
                height_factor=TRANSLATION_FACTOR,
                width_factor=TRANSLATION_FACTOR,
                fill_mode="constant",
                fill_value=0.0,
                interpolation="bilinear",
                seed=seed + 2
            ),

            keras.layers.RandomZoom(
                height_factor=ZOOM_FACTOR,
                width_factor=ZOOM_FACTOR,
                fill_mode="constant",
                fill_value=0.0,
                interpolation="bilinear",
                seed=seed + 3
            ),

            keras.layers.RandomContrast(
                factor=CONTRAST_FACTOR,
                value_range=(0.0, 1.0),
                seed=seed + 4
            ),

            keras.layers.RandomBrightness(
                factor=BRIGHTNESS_FACTOR,
                value_range=(0.0, 1.0),
                seed=seed + 5
            )
        ],

        name="har_optimized_augmentation"
    )


def augment_training_dataset_optimized(
    dataset,
    seed=SEED
):
    """
    Apply EXP05 augmentation to a batched
    training dataset.

    Input:
        Images: (batch, 224, 224, 3)
        Labels: original class IDs

    Output:
        Augmented float32 images in [0, 1]
        Unchanged labels
    """

    augmentation = build_optimized_augmentation(
        seed=seed
    )

    def augment_batch(images, labels):

        images = tf.cast(
            images,
            tf.float32
        )

        images = augmentation(
            images,
            training=True
        )

        images = tf.clip_by_value(
            images,
            clip_value_min=0.0,
            clip_value_max=1.0
        )

        images = tf.ensure_shape(
            images,
            (None, *IMAGE_SHAPE)
        )

        return images, labels

    return dataset.map(
        augment_batch,
        num_parallel_calls=1,
        deterministic=True
    ).prefetch(tf.data.AUTOTUNE)