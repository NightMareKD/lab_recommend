"""
KRA — Knowledge Reasoning Agent
Flask API for Cardiac Lab Recommendation Engine

Endpoints:
  POST /api/kra/analyze            - Initial lab analysis
  POST /api/kra/analyze/direct     - Direct lab value analysis
  POST /api/kra/analyze/images     - Upload lab images for OCR analysis
  POST /api/kra/recommend/initial  - Suggest initial tests (no labs)
  POST /api/kra/update/<id>        - Update with new results
  GET  /api/kra/session/<id>       - Get session state
  GET  /api/kra/health             - Health check
"""
import logging
import os
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

from config import Config
from services.engine import CardiacLabEngine

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("kra")

# Initialize Flask app
app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB max upload

# Initialize engine
engine = CardiacLabEngine()


# ───────────────────────────── Dashboard UI ─────────────────────────────

@app.route("/", methods=["GET"])
def dashboard():
    """Serve the test dashboard UI."""
    return render_template("index.html")


# ───────────────────────────── Health Check ─────────────────────────────

@app.route("/api/kra/health", methods=["GET"])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "service": "KRA - Cardiac Lab Recommendation Engine",
        "version": "1.1.0",
        "ocr_enabled": bool(Config.GOOGLE_APPLICATION_CREDENTIALS),
    })


# ──────────────────── Initial Recommendation (No Labs) ──────────────────

@app.route("/api/kra/recommend/initial", methods=["POST"])
def recommend_initial():
    """
    Suggest initial test set when patient has NO lab data.

    Request body:
    {
        "demographics": {"age": 58, "sex": "M"}
    }

    Returns:
        Recommended panels, individual tests, and clinical reasoning.
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Request body is required"}), 400

        demographics = data.get("demographics", {})
        if not demographics.get("age") or not demographics.get("sex"):
            return jsonify({
                "error": "Demographics with 'age' and 'sex' are required"
            }), 400

        result = engine.recommend_initial(demographics)
        return jsonify(result), 200

    except Exception as e:
        logger.exception("Error in /api/kra/recommend/initial")
        return jsonify({"error": str(e)}), 500


# ──────────────────── Image Upload + OCR Analysis ──────────────────────

@app.route("/api/kra/analyze/images", methods=["POST"])
def analyze_images():
    """
    Upload multiple lab report images for OCR + analysis.

    Multipart form data:
      - images: one or more image files
      - age: patient age (form field)
      - sex: patient sex M/F (form field)
      - session_id: optional session ID (form field)

    Returns:
        Full analysis result (same as /api/kra/analyze)
    """
    try:
        # Get uploaded files
        files = request.files.getlist("images")
        if not files or all(f.filename == "" for f in files):
            return jsonify({"error": "At least one image file is required"}), 400

        # Get demographics from form data
        age = request.form.get("age")
        sex = request.form.get("sex")
        session_id = request.form.get("session_id")

        if not age or not sex:
            return jsonify({
                "error": "'age' and 'sex' form fields are required"
            }), 400

        demographics = {"age": int(age), "sex": sex.upper()}

        # Read image bytes
        image_files = []
        for f in files:
            if f.filename:
                image_files.append((f.filename, f.read()))

        logger.info(f"Received {len(image_files)} image(s) for OCR analysis")

        # Run OCR
        from services.ocr_service import extract_text_from_images
        ocr_result = extract_text_from_images(image_files)

        if ocr_result.get("error"):
            return jsonify({
                "error": ocr_result["error"],
                "hint": "Set GOOGLE_VISION_API_KEY in .env to enable OCR"
            }), 503

        if not ocr_result.get("text", "").strip():
            return jsonify({
                "error": "OCR extracted no text from images",
                "ocr_details": ocr_result.get("pages", []),
            }), 422

        # Parse OCR text through the engine pipeline
        result = engine.analyze_initial(
            ocr_data={"text": ocr_result["text"]},
            demographics=demographics,
            session_id=session_id,
        )

        # Attach OCR metadata
        result["ocr_meta"] = {
            "total_pages": ocr_result["total_pages"],
            "successful_pages": ocr_result["successful_pages"],
            "pages": ocr_result["pages"],
        }

        return jsonify(result), 200

    except Exception as e:
        logger.exception("Error in /api/kra/analyze/images")
        return jsonify({"error": str(e)}), 500


# ───────────────────────────── Initial Analysis ─────────────────────────────

@app.route("/api/kra/analyze", methods=["POST"])
def analyze():
    """
    Run initial KRA analysis on lab data.

    Request body:
    {
        "ocr_data": { ... },          # Google OCR output (or structured lab values)
        "demographics": {
            "age": 58,
            "sex": "M"
        },
        "tests_already_done": [],     # Optional: tests already performed
        "session_id": "...",          # Optional: custom session ID
        "supabase_link": "..."        # Optional: fetch OCR data from Supabase
    }

    Returns:
        Full analysis result with condition probabilities and recommended tests.
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Request body is required"}), 400

        ocr_data = data.get("ocr_data")
        supabase_link = data.get("supabase_link")

        # Fetch from Supabase if link provided
        if supabase_link and not ocr_data:
            try:
                from services.supabase_client import fetch_data_from_link
                fetched = fetch_data_from_link(supabase_link)
                ocr_data = fetched.get("ocr_data", fetched.get("lab_data", fetched))
                if "demographics" not in data and "demographics" in fetched:
                    data["demographics"] = fetched["demographics"]
            except Exception as e:
                logger.error(f"Failed to fetch from Supabase: {e}")
                return jsonify({
                    "error": f"Failed to fetch data from Supabase: {str(e)}"
                }), 502

        if not ocr_data:
            return jsonify({
                "error": "Either 'ocr_data' or 'supabase_link' is required"
            }), 400

        demographics = data.get("demographics", {})
        if not demographics.get("age") or not demographics.get("sex"):
            return jsonify({
                "error": "Demographics with 'age' and 'sex' are required"
            }), 400

        tests_already_done = data.get("tests_already_done", [])
        session_id = data.get("session_id")

        result = engine.analyze_initial(
            ocr_data=ocr_data,
            demographics=demographics,
            tests_already_done=tests_already_done,
            session_id=session_id,
        )

        if Config.SUPABASE_URL and Config.SUPABASE_KEY:
            try:
                from services.supabase_client import save_result, save_result_to_storage
                save_result(result["session_id"], result)
                storage_link = save_result_to_storage(result["session_id"], result)
                result["supabase_result_link"] = storage_link
            except Exception as e:
                logger.warning(f"Supabase save failed (non-critical): {e}")
                result["supabase_result_link"] = None

        return jsonify(result), 200

    except Exception as e:
        logger.exception("Error in /api/kra/analyze")
        return jsonify({"error": str(e)}), 500


# ───────────────────────────── Sequential Update ─────────────────────────────

@app.route("/api/kra/update/<session_id>", methods=["POST"])
def update_analysis(session_id: str):
    """Update an existing analysis session with new test results."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Request body is required"}), 400

        ocr_data = data.get("ocr_data")
        supabase_link = data.get("supabase_link")

        if supabase_link and not ocr_data:
            try:
                from services.supabase_client import fetch_data_from_link
                fetched = fetch_data_from_link(supabase_link)
                ocr_data = fetched.get("ocr_data", fetched.get("lab_data", fetched))
            except Exception as e:
                return jsonify({
                    "error": f"Failed to fetch from Supabase: {str(e)}"
                }), 502

        if not ocr_data:
            return jsonify({
                "error": "Either 'ocr_data' or 'supabase_link' is required"
            }), 400

        result = engine.analyze_update(session_id, ocr_data)

        if Config.SUPABASE_URL and Config.SUPABASE_KEY:
            try:
                from services.supabase_client import save_result, save_result_to_storage
                save_result(session_id, result)
                storage_link = save_result_to_storage(session_id, result)
                result["supabase_result_link"] = storage_link
            except Exception as e:
                logger.warning(f"Supabase save failed (non-critical): {e}")

        return jsonify(result), 200

    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        logger.exception(f"Error in /api/kra/update/{session_id}")
        return jsonify({"error": str(e)}), 500


# ───────────────────────────── Session State ─────────────────────────────

@app.route("/api/kra/session/<session_id>", methods=["GET"])
def get_session(session_id: str):
    """Get the current state of an analysis session."""
    state = engine.get_session_state(session_id)
    if not state:
        if Config.SUPABASE_URL and Config.SUPABASE_KEY:
            try:
                from services.supabase_client import get_session as sb_get
                state = sb_get(session_id)
            except Exception:
                pass

    if not state:
        return jsonify({"error": f"Session '{session_id}' not found"}), 404

    return jsonify(state), 200


# ───────────────────────────── Direct Analysis ─────────────────

@app.route("/api/kra/analyze/direct", methods=["POST"])
def analyze_direct():
    """Direct lab value analysis (no OCR / Supabase)."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Request body is required"}), 400

        lab_values = data.get("lab_values", {})
        demographics = data.get("demographics", {})

        if not lab_values:
            return jsonify({"error": "'lab_values' dict is required"}), 400
        if not demographics.get("age") or not demographics.get("sex"):
            return jsonify({"error": "'demographics' with age and sex required"}), 400

        result = engine.analyze_initial(
            ocr_data=lab_values,
            demographics=demographics,
            session_id=data.get("session_id"),
        )

        return jsonify(result), 200

    except Exception as e:
        logger.exception("Error in /api/kra/analyze/direct")
        return jsonify({"error": str(e)}), 500


# ───────────────────────────── Run ─────────────────────────────

if __name__ == "__main__":
    app.run(
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG,
    )
