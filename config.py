"""
KRA Engine Configuration
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration loaded from environment variables."""

    # Flask
    DEBUG = os.getenv("FLASK_DEBUG", "True").lower() in ("true", "1")
    HOST = os.getenv("FLASK_HOST", "0.0.0.0")
    PORT = int(os.getenv("FLASK_PORT", 5000))

    # Supabase
    SUPABASE_URL = os.getenv("SUPABASE_URL", "")
    SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")
    SUPABASE_BUCKET = os.getenv("SUPABASE_BUCKET", "kra-storage")

    # Google Vision OCR
    GOOGLE_APPLICATION_CREDENTIALS = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")

    # Engine defaults
    CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.85))
    MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", 10))
    MAX_RECOMMENDED_TESTS = int(os.getenv("MAX_RECOMMENDED_TESTS", 5))
    ENTROPY_THRESHOLD = float(os.getenv("ENTROPY_THRESHOLD", 0.3))
