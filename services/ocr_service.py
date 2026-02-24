from __future__ import annotations

"""
OCR Service — Google Vision API integration for lab report images.

Accepts multiple images, extracts text via Google Vision API (using google-cloud-vision SDK),
and merges into a single text block for parsing.
"""
import logging
import os
from google.cloud import vision

logger = logging.getLogger(__name__)


def extract_text_from_images(image_files: list[tuple[str, bytes]]) -> dict:
    """
    Extract text from multiple lab report images using Google Cloud Vision.

    Args:
        image_files: list of (filename, image_bytes) tuples

    Returns:
        dict with combined OCR text ready for parse_ocr_output()
    """
    from config import Config
    credentials_path = Config.GOOGLE_APPLICATION_CREDENTIALS
    
    # Check if credentials are set and exist
    if not credentials_path or not os.path.exists(credentials_path):
        logger.warning(f"Google Vision API credentials not configured or missing at: {credentials_path}")
        return {
            "error": "GOOGLE_APPLICATION_CREDENTIALS not configured or file missing",
            "text": "",
            "pages": [],
        }

    # Verify that the environment variable is actually set for the client library
    if "GOOGLE_APPLICATION_CREDENTIALS" not in os.environ:
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = credentials_path

    all_text = []
    page_results = []
    
    try:
        # Initialize the client. This automatically picks up GOOGLE_APPLICATION_CREDENTIALS from env block
        client = vision.ImageAnnotatorClient()
    except Exception as e:
        logger.error(f"Failed to initialize Google Vision Client: {e}")
        return {
            "error": f"Failed to initialize Google Vision Client: {str(e)}",
            "text": "",
            "pages": [],
        }

    for filename, img_bytes in image_files:
        try:
            logger.info(f"OCR processing: {filename} ({len(img_bytes)} bytes)")
            
            # Construct image object
            image = vision.Image(content=img_bytes)
            
            # Call vision API text detection
            response = client.text_detection(image=image)
            
            # Check for API errors in the response
            if response.error.message:
                raise Exception(response.error.message)

            texts = response.text_annotations
            extracted_text = texts[0].description if texts else ""
            
            all_text.append(extracted_text)
            page_results.append({
                "filename": filename,
                "status": "success",
                "text_length": len(extracted_text),
                "text_preview": extracted_text[:200] if extracted_text else "",
            })
        except Exception as e:
            logger.error(f"OCR failed for {filename}: {e}")
            page_results.append({
                "filename": filename,
                "status": "error",
                "error": str(e),
            })

    combined_text = "\n\n".join(all_text)

    return {
        "text": combined_text,
        "pages": page_results,
        "total_pages": len(image_files),
        "successful_pages": sum(1 for p in page_results if p["status"] == "success"),
    }
