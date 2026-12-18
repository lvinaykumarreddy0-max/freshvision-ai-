"""Image validation and preprocessing helpers for FreshVision AI."""

from __future__ import annotations

import os
import uuid
from datetime import datetime
from typing import Any, Dict, Set, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

try:
    import cv2

    CV2_AVAILABLE = True
except Exception:  # pragma: no cover
    cv2 = None
    CV2_AVAILABLE = False

try:
    from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
except Exception:  # pragma: no cover
    efficientnet_preprocess = None


def allowed_file(filename: str, allowed_extensions: Set[str]) -> bool:
    """Return True if filename has a supported image extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_extensions


def validate_and_save_image(
    file_storage: FileStorage,
    upload_folder: str,
    allowed_extensions: Set[str],
) -> Dict[str, Any]:
    """Validate an uploaded image and save a clean RGB copy to ``upload_folder``.

    Raises:
        ValueError: If the file is missing, unsupported, empty, or corrupted.
    """
    if file_storage is None or not file_storage.filename:
        raise ValueError("Please select an image file to analyze.")

    original_name = secure_filename(file_storage.filename)
    if not original_name or not allowed_file(original_name, allowed_extensions):
        raise ValueError("Unsupported file format. Please upload a JPG, JPEG, or PNG image.")

    os.makedirs(upload_folder, exist_ok=True)

    # Verify image content integrity before writing to disk
    file_storage.stream.seek(0, os.SEEK_END)
    byte_size = file_storage.stream.tell()
    file_storage.stream.seek(0)
    if byte_size == 0:
        raise ValueError("The uploaded file is empty.")

    try:
        img_verify = Image.open(file_storage.stream)
        img_verify.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    file_storage.stream.seek(0)
    with Image.open(file_storage.stream) as img:
        img = ImageOps.exif_transpose(img)
        image_format = (img.format or original_name.rsplit(".", 1)[1]).upper()
        rgb_img = img.convert("RGB")
        width, height = rgb_img.size

        ext = original_name.rsplit(".", 1)[1].lower()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = uuid.uuid4().hex[:8]
        stem = os.path.splitext(original_name)[0][:40] or "produce"
        saved_filename = f"{timestamp}_{unique_id}_{stem}.{ext}"
        saved_path = os.path.join(upload_folder, saved_filename)

        save_format = "JPEG" if ext in {"jpg", "jpeg"} else "PNG"
        rgb_img.save(saved_path, format=save_format, quality=95)

    file_size_kb = round(os.path.getsize(saved_path) / 1024.0, 2)
    return {
        "original_name": original_name,
        "saved_filename": saved_filename,
        "saved_path": saved_path,
        "relative_path": f"uploads/{saved_filename}",
        "width": width,
        "height": height,
        "format": image_format,
        "file_size_kb": file_size_kb,
    }


def preprocess_image_for_model(
    image_path: str,
    target_size: Tuple[int, int] = (224, 224),
) -> Tuple[np.ndarray, np.ndarray]:
    """Load an image, resize for EfficientNet-B0, and return (batch_tensor, rgb_resized)."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found at '{image_path}'.")

    if CV2_AVAILABLE:
        bgr = cv2.imread(image_path)
        if bgr is None:
            raise ValueError(f"OpenCV could not decode image at '{image_path}'.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_resized = cv2.resize(rgb, target_size, interpolation=cv2.INTER_AREA)
    else:
        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB").resize(target_size, Image.Resampling.BILINEAR)
            rgb_resized = np.asarray(rgb_img, dtype=np.uint8)

    img_array = rgb_resized.astype(np.float32)
    batch_tensor = np.expand_dims(img_array, axis=0)
    if efficientnet_preprocess is not None:
        batch_tensor = efficientnet_preprocess(batch_tensor)

    return batch_tensor, rgb_resized
