"""List the Gemini models your GEMINI_API_KEY can call with generateContent.

Run: uv run python -m scripts.list_gemini_models
Then put one id in backend/.env as GEMINI_MODEL=<id> (without the 'models/' prefix).
"""

from google import genai

from app.config.settings import get_settings

key = get_settings().gemini_api_key
if not key:
    raise SystemExit("GEMINI_API_KEY is not set in backend/.env")

# keep a reference: a Client that is garbage-collected closes its HTTP session
client = genai.Client(api_key=key)
for m in sorted(client.models.list(), key=lambda m: m.name):
    if "generateContent" in (getattr(m, "supported_actions", None) or []):
        print(m.name.removeprefix("models/"))
