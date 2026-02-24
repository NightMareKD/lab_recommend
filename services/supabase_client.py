"""
Supabase Client — Storage and database operations for KRA engine.
"""
import json
import logging
from typing import Optional

from supabase import create_client, Client

from config import Config

logger = logging.getLogger(__name__)

_client: Optional[Client] = None


def get_client() -> Client:
    """Get or create Supabase client singleton."""
    global _client
    if _client is None:
        if not Config.SUPABASE_URL or not Config.SUPABASE_KEY:
            raise RuntimeError(
                "SUPABASE_URL and SUPABASE_KEY must be set in environment. "
                "Copy .env.example to .env and fill in your Supabase credentials."
            )
        _client = create_client(Config.SUPABASE_URL, Config.SUPABASE_KEY)
    return _client


def fetch_data_from_link(link: str) -> dict:
    """
    Fetch patient data from a Supabase Storage link.

    The link can be:
    1. A direct Supabase storage URL
    2. A Supabase storage path (bucket/path/to/file)
    3. A record ID to look up in the database

    Returns parsed JSON data.
    """
    try:
        client = get_client()

        # If it's a storage path
        if "/" in link and not link.startswith("http"):
            parts = link.split("/", 1)
            bucket = parts[0] if len(parts) > 1 else Config.SUPABASE_BUCKET
            file_path = parts[1] if len(parts) > 1 else parts[0]

            response = client.storage.from_(bucket).download(file_path)
            return json.loads(response)

        # If it's an HTTP URL (direct download)
        elif link.startswith("http"):
            import urllib.request
            with urllib.request.urlopen(link) as resp:
                return json.loads(resp.read().decode())

        # If it's a record ID, look up in kra_inputs table
        else:
            response = (
                client.table("kra_inputs")
                .select("*")
                .eq("id", link)
                .single()
                .execute()
            )
            return response.data

    except Exception as e:
        logger.error(f"Failed to fetch data from link '{link}': {e}")
        raise


def save_session(session_id: str, session_data: dict) -> dict:
    """Save or update a KRA session in the database."""
    try:
        client = get_client()

        # Upsert: insert or update
        response = (
            client.table("kra_sessions")
            .upsert({
                "session_id": session_id,
                "data": json.dumps(session_data, default=str),
                "iteration": session_data.get("iteration", 1),
                "confidence": session_data.get("diagnostic_confidence", 0.0),
                "should_continue": session_data.get("should_continue", True),
            })
            .execute()
        )
        return response.data

    except Exception as e:
        logger.error(f"Failed to save session '{session_id}': {e}")
        raise


def get_session(session_id: str) -> Optional[dict]:
    """Retrieve a KRA session from the database."""
    try:
        client = get_client()
        response = (
            client.table("kra_sessions")
            .select("*")
            .eq("session_id", session_id)
            .single()
            .execute()
        )
        if response.data:
            data = response.data.get("data")
            if isinstance(data, str):
                return json.loads(data)
            return data
        return None

    except Exception as e:
        logger.warning(f"Session '{session_id}' not found: {e}")
        return None


def save_result(session_id: str, result: dict) -> dict:
    """Save a KRA analysis result to the database."""
    try:
        client = get_client()
        response = (
            client.table("kra_results")
            .insert({
                "session_id": session_id,
                "iteration": result.get("iteration", 1),
                "result": json.dumps(result, default=str),
                "confidence": result.get("diagnostic_confidence", 0.0),
            })
            .execute()
        )
        return response.data

    except Exception as e:
        logger.error(f"Failed to save result for session '{session_id}': {e}")
        raise


def save_result_to_storage(session_id: str, result: dict) -> str:
    """
    Save KRA output to Supabase Storage and return the link.
    This is the link that gets passed to the ORA agent.
    """
    try:
        client = get_client()
        file_path = f"kra_outputs/{session_id}.json"
        content = json.dumps(result, indent=2, default=str).encode()

        # Upload to storage (upsert mode)
        client.storage.from_(Config.SUPABASE_BUCKET).upload(
            file_path,
            content,
            file_options={"content-type": "application/json", "upsert": "true"},
        )

        # Get public URL
        public_url = client.storage.from_(Config.SUPABASE_BUCKET).get_public_url(
            file_path
        )
        return public_url

    except Exception as e:
        logger.error(f"Failed to save result to storage: {e}")
        raise
