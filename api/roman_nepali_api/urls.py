from django.conf import settings
from django.urls import path
from django.views.generic import TemplateView
from django.views.static import serve

from roman_nepali_api import views

urlpatterns = [
    path("", TemplateView.as_view(template_name="index.html"), name="home"),
    path("api/translate/", views.translate, name="translate"),
    path("api/suggest/", views.suggest, name="suggest"),
    path("api/words/", views.words, name="words"),
    path("api/health/", views.health, name="health"),
    # The server only listens on this computer, so Django may serve the page itself.
    path("visuals/<path:path>", serve, {"document_root": settings.VISUALS_DIR}),
]
