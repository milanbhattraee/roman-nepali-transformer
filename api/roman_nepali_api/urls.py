from django.conf import settings
from django.contrib.staticfiles.urls import staticfiles_urlpatterns
from django.urls import path
from django.views.generic import TemplateView

from roman_nepali_api.views import translate


urlpatterns = [
    path("", TemplateView.as_view(template_name="index.html"), name="home"),
    path("api/translate/", translate, name="translate"),
]

if settings.DEBUG:
    urlpatterns += staticfiles_urlpatterns()
