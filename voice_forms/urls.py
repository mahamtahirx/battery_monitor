from django.urls import path
from .views import VoiceFormWebhook, VoiceFormList, AnomalyDetectionView, AnomalyDetectionJSONView

urlpatterns = [
    # Webhook endpoint to submit a new voice form
    path('submit-form/', VoiceFormWebhook.as_view(), name='voiceform-submit'),

    # Endpoint to list all saved voice forms
    path('list/', VoiceFormList.as_view(), name='voiceform-list'),

    # JSON-based anomaly detection (for mobile apps)
    path('detect/', AnomalyDetectionJSONView.as_view(), name='anomaly-detect-json'),
]
