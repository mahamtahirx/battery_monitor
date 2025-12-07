from django.contrib import admin
from .models import VoiceForm

@admin.register(VoiceForm)
class VoiceFormAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "terminal_voltage",
        "terminal_current",
        "temperature",
        "charge_current",
        "charge_voltage",
        "time",
        "capacity",
        "cycle",
        "soh",
        "created_at",
    )

    list_filter = (
        "cycle",
        "soh",
        "time",
    )

    search_fields = (
        "cycle",
        "soh",
    )
