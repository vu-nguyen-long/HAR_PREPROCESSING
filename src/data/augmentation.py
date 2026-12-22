"""
EXP03 - Online Data Augmentation
Human Activity Recognition CNN Project

Classes:
    0: standing
    1: sitting
    2: moving

Augmentation is applied to training data only.
"""

import tensorflow as tf
from tensorflow import keras


SEED = 42

IMAGE_SHAPE = (224, 224, 3)


def build_augmentation(seed=SEED):
    """
    Build a lightweight augmentation pipeline.

    Input:
        RGB images normalized to [0, 1].

    Output:
        Augmented RGB images in [0, 1].
    """

    return keras.Sequential(
        [
            keras.layers.RandomFlip(
                mode="horizontal",
                seed=seed
            ),

            keras.layers.RandomRotation(
                factor=0.025,
                fill_mode="constant",
                fill_value=0.0,
                interpolation="bilinear",
                seed=seed + 1
            ),

            keras.layers.RandomTranslation(
                height_factor=0.05,
                width_factor=0.05,
                fill_mode="constant",
                fill_value=0.0,
                interpolation="bilinear",
                seed=seed + 2
            ),

            keras.layers.RandomZoom(
                height_factor=0.05,
                width_factor=0.05,
                fill_mode="constant",
                fill_value=0.0,
                interpolation="bilinear",
                seed=seed + 3
            ),

            keras.layers.RandomContrast(
                factor=0.1,
                value_range=(0.0, 1.0),
                seed=seed + 4
            ),

            keras.layers.RandomBrightness(
                factor=0.1,
                value_range=(0.0, 1.0),
                seed=seed + 5
            )
        ],
        name="har_data_augmentation"
    )


def augment_training_dataset(dataset, seed=SEED):
    """
    Apply online augmentation to a batched
    training dataset.

    Labels remain unchanged.
    """

    augmentation = build_augmentation(seed)

    def augment_batch(images, labels):

        images = tf.cast(images, tf.float32)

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