"""Explainable AI (Grad-CAM) generation and visualization for FreshVision AI."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend safe for Flask threads
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

try:
    import cv2

    CV2_AVAILABLE = True
except Exception:  # pragma: no cover
    cv2 = None
    CV2_AVAILABLE = False

try:
    import tensorflow as tf

    TF_AVAILABLE = True
except Exception:  # pragma: no cover
    tf = None
    TF_AVAILABLE = False


def _find_target_conv_layer(model: Any) -> Tuple[Optional[Any], Optional[str], Optional[int]]:
    """Locate the final 4D convolutional layer in a flat or nested EfficientNet model.

    Returns:
        Tuple of ``(nested_submodel_or_None, conv_layer_name, submodel_index_or_None)``.
    """
    # 1. Check top-level layers in reverse order
    for idx in range(len(model.layers) - 1, -1, -1):
        layer = model.layers[idx]
        # Nested Functional model (e.g., 'efficientnetb0')
        if hasattr(layer, "layers") and layer.layers:
            for sub_layer in reversed(layer.layers):
                output_shape = getattr(sub_layer, "output_shape", None)
                if output_shape is None and hasattr(sub_layer, "output"):
                    output_shape = tuple(sub_layer.output.shape)
                if output_shape and len(output_shape) == 4:
                    return layer, sub_layer.name, idx

        output_shape = getattr(layer, "output_shape", None)
        if output_shape is None and hasattr(layer, "output"):
            output_shape = tuple(layer.output.shape)
        if output_shape and len(output_shape) == 4:
            return None, layer.name, None

    return None, None, None


def compute_gradcam_heatmap(
    model: Any,
    img_tensor: np.ndarray,
    class_index: Optional[int] = None,
) -> np.ndarray:
    """Compute a normalized [0, 1] Grad-CAM heatmap for ``img_tensor``."""
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow is required to compute Grad-CAM heatmaps.")

    nested_submodel, conv_layer_name, submodel_idx = _find_target_conv_layer(model)
    if conv_layer_name is None:
        raise ValueError("Could not locate a 4D convolutional layer for Grad-CAM.")

    input_tensor = tf.cast(img_tensor, tf.float32)

    if nested_submodel is None:
        # Flat Functional graph: direct access to conv layer output & final predictions
        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(conv_layer_name).output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(input_tensor, training=False)
            if class_index is None:
                class_index = int(tf.argmax(predictions[0]))
            class_channel = predictions[:, class_index]
    else:
        # Nested sub-model graph: trace conv layer through sub-model and remaining head layers
        sub_grad_model = tf.keras.models.Model(
            inputs=nested_submodel.inputs,
            outputs=[nested_submodel.get_layer(conv_layer_name).output, nested_submodel.output],
        )
        head_layers = model.layers[submodel_idx + 1 :]
        with tf.GradientTape() as tape:
            conv_outputs, x = sub_grad_model(input_tensor, training=False)
            for layer in head_layers:
                x = layer(x, training=False)
            predictions = x
            if class_index is None:
                class_index = int(tf.argmax(predictions[0]))
            class_channel = predictions[:, class_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        raise RuntimeError("Grad-CAM gradients evaluated to None.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy().astype(np.float32)


def _apply_colormap_overlay(original_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    """Resize heatmap to original image dimensions and blend with JET colormap."""
    height, width = original_rgb.shape[:2]

    if CV2_AVAILABLE:
        heatmap_resized = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_CUBIC)
        heatmap_uint8 = np.uint8(np.clip(heatmap_resized * 255.0, 0, 255))
        colored_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
        blended = cv2.addWeighted(original_rgb, 1.0 - alpha, colored_rgb, alpha, 0)
        return blended

    # Fallback using matplotlib colormap + Pillow if cv2 is unavailable
    heatmap_pil = Image.fromarray(np.uint8(np.clip(heatmap * 255.0, 0, 255))).resize(
        (width, height), Image.Resampling.BILINEAR
    )
    heatmap_norm = np.asarray(heatmap_pil, dtype=np.float32) / 255.0
    colored_rgb = (plt.get_cmap("jet")(heatmap_norm)[:, :, :3] * 255.0).astype(np.uint8)
    blended = np.clip((1.0 - alpha) * original_rgb + alpha * colored_rgb, 0, 255).astype(np.uint8)
    return blended


def build_gradcam_explanation(
    food_category: str,
    freshness_status: str,
    confidence: float,
    heatmap: np.ndarray,
) -> str:
    """Create a concise, data-grounded explanation from Grad-CAM activation statistics."""
    high_focus_pct = float(np.mean(heatmap >= 0.6) * 100.0)
    peak_y, peak_x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    rows, cols = heatmap.shape
    vertical_pos = "upper" if peak_y < rows / 3 else ("lower" if peak_y > 2 * rows / 3 else "central")
    horizontal_pos = "left" if peak_x < cols / 3 else ("right" if peak_x > 2 * cols / 3 else "middle")
    region_desc = "central surface" if (vertical_pos == "central" and horizontal_pos == "middle") else f"{vertical_pos}-{horizontal_pos} region"

    if freshness_status == "Fresh":
        cue_note = "uniform surface color, intact skin texture, and absence of decay patterns"
    else:
        cue_note = "surface discoloration, blemishes, bruising, or spoilage texture cues"

    return (
        f"Grad-CAM highlights the {region_desc} of the {food_category.lower()} as the strongest driver "
        f"for the '{freshness_status}' classification ({confidence:.1f}% confidence), with "
        f"{high_focus_pct:.1f}% of feature-map space showing high activation (>= 0.60) around {cue_note}."
    )


def save_gradcam_visualizations(
    original_image_path: str,
    heatmap: np.ndarray,
    heatmap_folder: str,
    base_stem: str,
    food_category: str,
    freshness_status: str,
    confidence: float,
) -> Dict[str, str]:
    """Generate and save both the overlay heatmap and Matplotlib side-by-side comparison."""
    os.makedirs(heatmap_folder, exist_ok=True)

    with Image.open(original_image_path) as img:
        original_rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)

    overlay_rgb = _apply_colormap_overlay(original_rgb, heatmap, alpha=0.42)

    overlay_filename = f"heatmap_{base_stem}.png"
    overlay_abs_path = os.path.join(heatmap_folder, overlay_filename)
    Image.fromarray(overlay_rgb).save(overlay_abs_path, format="PNG")

    comparison_filename = f"comparison_{base_stem}.png"
    comparison_abs_path = os.path.join(heatmap_folder, comparison_filename)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=130)
    axes[0].imshow(original_rgb)
    axes[0].set_title("Original Produce Image", fontsize=11, fontweight="bold", color="#1e293b")
    axes[0].axis("off")

    axes[1].imshow(overlay_rgb)
    axes[1].set_title(
        f"Grad-CAM Focus ({freshness_status} {food_category} - {confidence:.1f}%)",
        fontsize=11,
        fontweight="bold",
        color="#15803d" if freshness_status == "Fresh" else "#b91c1c",
    )
    axes[1].axis("off")

    # Add reference colorbar for activation intensity
    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.025, pad=0.03)
    cbar.set_label("Model Attention Intensity", fontsize=9)

    fig.tight_layout()
    fig.savefig(comparison_abs_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "heatmap_filename": overlay_filename,
        "heatmap_relative_path": f"heatmaps/{overlay_filename}",
        "comparison_filename": comparison_filename,
        "comparison_relative_path": f"heatmaps/{comparison_filename}",
    }
