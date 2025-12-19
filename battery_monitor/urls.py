from django.contrib import admin
from django.urls import path, include
from django.shortcuts import render
from voice_forms.views import AnomalyDetectionView

def home(request):
    """Render the BatteryGuard anomaly detection UI"""
    return render(request, 'index.html')

urlpatterns = [
    path('', home, name='home'),
    path('admin/', admin.site.urls),
    path('api/voice/', include('voice_forms.urls')),
    path('api/detect/', AnomalyDetectionView.as_view(), name='detect-csv'),  # CSV upload for web UI
]
