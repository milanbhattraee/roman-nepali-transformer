import os
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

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
        "DIRS": [str(REPOSITORY_ROOT / "visuals")],
        "APP_DIRS": True,
        "OPTIONS": {"context_processors": []},
    }
]
STATIC_URL = "/visuals/"
STATICFILES_DIRS = [REPOSITORY_ROOT / "visuals"]
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": ":memory:",
    }
}

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
USE_TZ = True
