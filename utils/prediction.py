"""AI food freshness prediction pipeline for FreshVision AI."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

import numpy as np

from models.efficientnet_model import FreshVisionModelManager
from utils.gradcam import (
    build_gradcam_explanation,
    compute_gradcam_heatmap,
    save_gradcam_visualizations,
)
from utils.preprocessing import preprocess_image_for_model


def parse_class_label(raw_label: str) -> Tuple[str, str]:
    """Split a class label like 'Fresh_Bell_Pepper' into ('Fresh', 'Bell Pepper')."""
    if "_" not in raw_label:
        return "Unknown", raw_label.replace("_", " ").title()
    freshness, food_part = raw_label.split("_", 1)
    return freshness.strip().title(), food_part.replace("_", " ").strip().title()


def run_food_inspection(
    image_path: str,
    model_manager: FreshVisionModelManager,
    heatmap_folder: str,
    target_size: Tuple[int, int] = (224, 224),
) -> Dict[str, Any]:
    """Run EfficientNet-B0 inference and Grad-CAM explanation on an image.

    Strictly avoids fake predictions: if the trained model is not loaded,
    returns ``model_loaded=False`` with diagnostic guidance.
    """
    if not model_manager.is_loaded or model_manager.model is None:
        return {
            "success": False,
            "model_loaded": False,
            "status_message": model_manager.status_message,
            "food_category": None,
            "freshness_status": "Model Not Loaded",
            "confidence": None,
            "top_predictions": [],
            "heatmap_relative_path": None,
            "comparison_relative_path": None,
            "explanation": (
                "No trained EfficientNet-B0 weights are currently loaded. "
                "FreshVision AI never generates synthetic or randomized predictions."
            ),
        }

    img_tensor, _ = preprocess_image_for_model(image_path, target_size=target_size)
    raw_probs = model_manager.model.predict(img_tensor, verbose=0)[0]
    raw_probs = np.asarray(raw_probs, dtype=np.float64)

    top_idx = int(np.argmax(raw_probs))
    top_label = model_manager.class_names[top_idx]
    freshness_status, food_category = parse_class_label(top_label)
    confidence = round(float(raw_probs[top_idx]) * 100.0, 2)

    # Top-3 predictions for transparency
    top_indices = np.argsort(raw_probs)[::-1][:3]
    top_predictions: List[Dict[str, Any]] = []
    for idx in top_indices:
        f_status, f_name = parse_class_label(model_manager.class_names[int(idx)])
        top_predictions.append(
            {
                "raw_label": model_manager.class_names[int(idx)],
                "freshness_status": f_status,
                "food_category": f_name,
                "confidence": round(float(raw_probs[int(idx)]) * 100.0, 2),
            }
        )

    # Generate Grad-CAM heatmap and side-by-side comparison figure
    base_stem = os.path.splitext(os.path.basename(image_path))[0]
    heatmap = compute_gradcam_heatmap(model_manager.model, img_tensor, class_index=top_idx)
    vis_paths = save_gradcam_visualizations(
        original_image_path=image_path,
        heatmap=heatmap,
        heatmap_folder=heatmap_folder,
        base_stem=base_stem,
        food_category=food_category,
        freshness_status=freshness_status,
        confidence=confidence,
    )
    explanation = build_gradcam_explanation(
        food_category=food_category,
        freshness_status=freshness_status,
        confidence=confidence,
        heatmap=heatmap,
    )

    return {
        "success": True,
        "model_loaded": True,
        "status_message": "Inspection completed successfully.",
        "raw_label": top_label,
        "food_category": food_category,
        "freshness_status": freshness_status,
        "confidence": confidence,
        "top_predictions": top_predictions,
        "heatmap_relative_path": vis_paths["heatmap_relative_path"],
        "comparison_relative_path": vis_paths["comparison_relative_path"],
        "explanation": explanation,
    }
