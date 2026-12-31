import json
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from django.http import HttpRequest, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_http_methods, require_POST

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from engine import Transliterator  # noqa: E402
from engine.transliterator import normalize  # noqa: E402

from .models import LearnedWord  # noqa: E402

MAX_TEXT_LENGTH = 100_000
MAX_WORD_LENGTH = 100
_engine: Transliterator | None = None
_engine_lock = threading.Lock()


def get_predictor() -> Transliterator:
    """The shared engine, loaded once together with the user's learned words."""
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                engine = Transliterator()
                for word in LearnedWord.objects.all():
                    engine.learn(word.roman, word.devanagari)
                _engine = engine
    return _engine


def _error(message: str, status: int) -> JsonResponse:
    return JsonResponse({"error": message}, status=status)


def _json(data: dict) -> JsonResponse:
    return JsonResponse(data, json_dumps_params={"ensure_ascii": False})


def _json_body(view: Callable) -> Callable:
    """Parse a JSON object body.

    Insisting on application/json also keeps other websites out: browsers will
    not send that type across origins without a CORS approval we never give.
    """

    @csrf_exempt
    def wrapper(request: HttpRequest) -> JsonResponse:
        if request.content_type != "application/json":
            return _error("Content-Type must be application/json.", 415)
        try:
            payload: Any = json.loads(request.body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return _error("Request body must contain valid JSON.", 400)
        if not isinstance(payload, dict):
            return _error("JSON body must be an object.", 400)
        return view(request, payload)

    return wrapper


@require_POST
@_json_body
def translate(request: HttpRequest, payload: dict) -> JsonResponse:
    text = payload.get("text")
    if not isinstance(text, str):
        return _error("JSON body must contain a string field named 'text'.", 400)
    if len(text) > MAX_TEXT_LENGTH:
        return _error(f"Text must be at most {MAX_TEXT_LENGTH} characters long.", 413)
    return _json({"translation": get_predictor().translate(text)})


@require_POST
@_json_body
def suggest(request: HttpRequest, payload: dict) -> JsonResponse:
    """Ranked candidates for the single word being typed."""
    word, previous = payload.get("word"), payload.get("previous", "")
    limit = payload.get("limit", 5)
    if not isinstance(word, str) or not isinstance(previous, str):
        return _error("'word' and 'previous' must be strings.", 400)
    if not isinstance(limit, int) or not 1 <= limit <= 10:
        return _error("'limit' must be a number from 1 to 10.", 400)
    if len(word) > MAX_WORD_LENGTH:
        return _error(f"'word' must be at most {MAX_WORD_LENGTH} characters long.", 413)
    found = get_predictor().suggest(word, limit, previous)
    return _json({"suggestions": [s.word for s in found]})


@require_http_methods(["POST", "DELETE"])
@_json_body
def words(request: HttpRequest, payload: dict) -> JsonResponse:
    """Remember (POST) or forget (DELETE) the user's own spelling of a word."""
    roman = payload.get("roman")
    key = normalize(roman) if isinstance(roman, str) else ""
    if not key or len(key) > MAX_WORD_LENGTH:
        return _error("'roman' must be a word in Roman letters.", 400)
    if request.method == "DELETE":
        LearnedWord.objects.filter(roman=key).delete()
        get_predictor().forget(key)
        return _json({"forgotten": key})
    devanagari = payload.get("devanagari")
    if not isinstance(devanagari, str) or not 0 < len(devanagari.strip()) <= 200:
        return _error("'devanagari' must be a non-empty word.", 400)
    LearnedWord.objects.update_or_create(
        roman=key, defaults={"devanagari": devanagari.strip()}
    )
    get_predictor().learn(key, devanagari.strip())
    return _json({"learned": key})


@require_GET
def health(request: HttpRequest) -> JsonResponse:
    get_predictor()
    return _json({"status": "ok"})
