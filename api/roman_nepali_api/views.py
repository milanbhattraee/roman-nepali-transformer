import json
import sys
import threading
from pathlib import Path
from typing import Any

from django.http import HttpRequest, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from predict import Predictor


MAX_TEXT_LENGTH = 100_000
_predictor: Predictor | None = None
_predictor_lock = threading.Lock()


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        with _predictor_lock:
            if _predictor is None:
                _predictor = Predictor.load(
                    model_dir=str(REPOSITORY_ROOT / "models")
                )
    return _predictor


def _error(message: str, status: int) -> JsonResponse:
    return JsonResponse({"error": message}, status=status)


@csrf_exempt
@require_POST
def translate(request: HttpRequest) -> JsonResponse:
    if request.content_type != "application/json":
        return _error("Content-Type must be application/json.", 415)

    try:
        payload: Any = json.loads(request.body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return _error("Request body must contain valid JSON.", 400)

    if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
        return _error("JSON body must contain a string field named 'text'.", 400)

    text = payload["text"]
    if len(text) > MAX_TEXT_LENGTH:
        return _error(
            f"Text must be at most {MAX_TEXT_LENGTH} characters long.", 413
        )

    translation = get_predictor().translate(text)
    return JsonResponse(
        {"translation": translation},
        json_dumps_params={"ensure_ascii": False},
    )
