"""EfficientNet-B0 architecture, loader, and training utility for FreshVision AI."""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict, List, Optional, Tuple

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.applications import EfficientNetB0

    TF_AVAILABLE = True
    TF_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - environment dependent
    tf = None
    keras = None
    layers = None
    EfficientNetB0 = None
    TF_AVAILABLE = False
    TF_IMPORT_ERROR = str(exc)


def build_efficientnet_b0_model(
    num_classes: int = 20,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    fine_tune_layers: int = 20,
    learning_rate: float = 1e-4,
):
    """Build and compile an EfficientNet-B0 transfer-learning classifier.

    Connects directly to ``base_model.input`` and ``base_model.output`` so
    internal convolutional layers (such as ``top_conv``) remain directly
    accessible for Grad-CAM visualization.
    """
    if not TF_AVAILABLE:
        raise RuntimeError(f"TensorFlow is not available: {TF_IMPORT_ERROR}")

    base_model = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
    )

    # Freeze earlier layers and fine-tune the top convolutional block
    for layer in base_model.layers:
        layer.trainable = False
    if fine_tune_layers > 0:
        for layer in base_model.layers[-fine_tune_layers:]:
            if not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True

    x = base_model.output
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(0.3, name="head_dropout_1")(x)
    x = layers.Dense(256, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.2, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=base_model.input, outputs=outputs, name="FreshVision_EfficientNetB0")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


class FreshVisionModelManager:
    """Manages loading and status reporting of the trained EfficientNet-B0 model."""

    def __init__(self, model_path: str, class_names: List[str]) -> None:
        self.model_path = model_path
        self.class_names = list(class_names)
        self.model: Optional[Any] = None
        self.is_loaded: bool = False
        self.status_message: str = ""
        self.reload()

    def reload(self) -> bool:
        """Attempt to load the trained Keras model from disk."""
        self.model = None
        self.is_loaded = False

        if not TF_AVAILABLE:
            self.status_message = (
                "TensorFlow/Keras is not installed in the current Python environment. "
                f"Install dependencies from requirements.txt to enable AI inference. ({TF_IMPORT_ERROR})"
            )
            return False

        if not os.path.isfile(self.model_path):
            self.status_message = (
                f"Trained model file not found at '{self.model_path}'. "
                "Running in Model-Not-Loaded mode (no fake predictions are generated). "
                "Train or place 'trained_model.keras' in models/ to enable real predictions."
            )
            return False

        try:
            loaded_model = keras.models.load_model(self.model_path, compile=False)
            output_dim = loaded_model.output_shape[-1]
            if output_dim != len(self.class_names):
                self.status_message = (
                    f"Loaded model output dimension ({output_dim}) does not match "
                    f"configured {len(self.class_names)} classes."
                )
                return False

            self.model = loaded_model
            self.is_loaded = True
            self.status_message = "EfficientNet-B0 model loaded and ready for inference."
            return True
        except Exception as exc:
            self.status_message = f"Failed to load trained model: {exc}"
            return False

    def get_status(self) -> Dict[str, Any]:
        """Return structured model status metadata for UI templates and APIs."""
        return {
            "tf_available": TF_AVAILABLE,
            "model_loaded": self.is_loaded,
            "model_exists": os.path.isfile(self.model_path),
            "model_path": self.model_path,
            "architecture": "EfficientNet-B0",
            "num_classes": len(self.class_names),
            "status_message": self.status_message,
        }


def train_efficientnet_model(
    train_dir: str,
    val_dir: str,
    output_path: str,
    class_names: List[str],
    epochs: int = 15,
    batch_size: int = 32,
    image_size: Tuple[int, int] = (224, 224),
) -> None:
    """Train EfficientNet-B0 on a 20-class directory dataset and save the Keras model."""
    if not TF_AVAILABLE:
        raise RuntimeError(f"TensorFlow is required for training: {TF_IMPORT_ERROR}")

    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )

    train_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True,
    )
    val_ds = keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(
        lambda x, y: (data_augmentation(x, training=True), y),
        num_parallel_calls=autotune,
    ).prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    model = build_efficientnet_b0_model(
        num_classes=len(class_names),
        input_shape=(image_size[0], image_size[1], 3),
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=output_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        ),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    model.save(output_path)


if __name__ == "__main__":  # pragma: no cover
    from config import Config

    parser = argparse.ArgumentParser(description="Train FreshVision AI EfficientNet-B0 model.")
    parser.add_argument("--train-dir", required=True, help="Path to training dataset folder.")
    parser.add_argument("--val-dir", required=True, help="Path to validation dataset folder.")
    parser.add_argument("--output", default=Config.MODEL_PATH, help="Output .keras model path.")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    args = parser.parse_args()

    train_efficientnet_model(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        output_path=args.output,
        class_names=Config.CLASS_NAMES,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=Config.IMAGE_SIZE,
    )
