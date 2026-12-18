import os


class Config:
    """Application configuration for FreshVision AI."""

    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    SECRET_KEY = os.environ.get("FRESHVISION_SECRET_KEY", "freshvision-ai-2026-secret-key")

    # SQLite database path
    DATABASE_PATH = os.path.join(BASE_DIR, "database.db")

    # AI Model configuration
    MODEL_PATH = os.path.join(BASE_DIR, "models", "trained_model.keras")
    IMAGE_SIZE = (224, 224)

    # Storage folders
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
    HEATMAP_FOLDER = os.path.join(BASE_DIR, "static", "heatmaps")
    IMAGE_ASSETS_FOLDER = os.path.join(BASE_DIR, "static", "images")

    # Upload validation rules
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB

    # Configured 20-class produce freshness dataset (10 items x Fresh/Rotten)
    CLASS_NAMES = [
        "Fresh_Apple",
        "Rotten_Apple",
        "Fresh_Banana",
        "Rotten_Banana",
        "Fresh_Bell_Pepper",
        "Rotten_Bell_Pepper",
        "Fresh_Carrot",
        "Rotten_Carrot",
        "Fresh_Cucumber",
        "Rotten_Cucumber",
        "Fresh_Mango",
        "Rotten_Mango",
        "Fresh_Orange",
        "Rotten_Orange",
        "Fresh_Potato",
        "Rotten_Potato",
        "Fresh_Strawberry",
        "Rotten_Strawberry",
        "Fresh_Tomato",
        "Rotten_Tomato",
    ]
