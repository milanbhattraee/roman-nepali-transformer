from django.db import models


class LearnedWord(models.Model):
    """A spelling the user picked themselves; always preferred from then on."""

    roman = models.CharField(max_length=100, primary_key=True)
    devanagari = models.CharField(max_length=200)
    updated = models.DateTimeField(auto_now=True)

    def __str__(self) -> str:
        return f"{self.roman} = {self.devanagari}"
