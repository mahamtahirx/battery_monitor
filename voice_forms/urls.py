# from django.urls import path
# from .views import VoiceFormWebhook

# urlpatterns = [
#     path("submit-form/", VoiceFormWebhook.as_view(), name="submit_form"),
# ]

# voice_forms/urls.py
from django.urls import path
from .views import VoiceFormWebhook, VoiceFormList

urlpatterns = [
    # Webhook endpoint to submit a new voice form
    path('submit-form/', VoiceFormWebhook.as_view(), name='voiceform-submit'),

    # Endpoint to list all saved voice forms
    path('list/', VoiceFormList.as_view(), name='voiceform-list'),
]

