import os
import sys
from pathlib import Path

# PyInstaller unpacks bundled files below sys._MEIPASS.
REPOSITORY_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
VISUALS_DIR = REPOSITORY_ROOT / "visuals"


def _user_data_dir() -> Path:
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home()))
    else:
        base = Path.home() / ".local" / "share"
    return base / "NepaliTyping"


DATA_DIR = Path(os.environ.get("NEPALI_TYPING_DATA", _user_data_dir()))
DATA_DIR.mkdir(parents=True, exist_ok=True)

SECRET_KEY = os.environ.get(
    "DJANGO_SECRET_KEY", "local-development-key-not-for-production"
)
DEBUG = os.environ.get("DJANGO_DEBUG", "0") == "1"
ALLOWED_HOSTS = os.environ.get(
    "DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1,testserver"
).split(",")

ROOT_URLCONF = "roman_nepali_api.urls"
WSGI_APPLICATION = "roman_nepali_api.wsgi.application"

INSTALLED_APPS = ["django.contrib.staticfiles", "roman_nepali_api"]
MIDDLEWARE: list[str] = []
TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [str(VISUALS_DIR)],
        "APP_DIRS": True,
        "OPTIONS": {"context_processors": []},
    }
]
STATIC_URL = "/visuals/"
STATICFILES_DIRS = [VISUALS_DIR]
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": DATA_DIR / "words.sqlite3",
    }
}

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
USE_TZ = True
