# from django.shortcuts import render

# # Create your views here.
# from rest_framework.views import APIView
# from rest_framework.response import Response
# from rest_framework import status
# from .serializers import VoiceFormSerializer
# from django.views.decorators.csrf import csrf_exempt
# from django.utils.decorators import method_decorator

# @method_decorator(csrf_exempt, name="dispatch")
# class VoiceFormWebhook(APIView):
#     """
#     Accepts POST from ElevenLabs agent (or other voice agent).
#     Expects JSON matching the VoiceFormSerializer fields.
#     """

#     def post(self, request, format=None):
#         # Save incoming raw payload for debugging
#         data = request.data.copy()
#         data["raw_payload"] = request.data

#         serializer = VoiceFormSerializer(data=data)
#         if serializer.is_valid():
#             serializer.save()
#             return Response({"status": "success", "message": "Form saved successfully"}, status=status.HTTP_201_CREATED)
#         else:
#             return Response({"status": "error", "errors": serializer.errors}, status=status.HTTP_400_BAD_REQUEST)




from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status, generics
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator
from .serializers import VoiceFormSerializer
from .models import VoiceForm

@method_decorator(csrf_exempt, name="dispatch")
class VoiceFormWebhook(APIView):
    """
    Accepts POST from ElevenLabs agent (or other voice agent).
    Expects JSON matching the VoiceFormSerializer fields.
    """
    def post(self, request, format=None):
        # Save incoming raw payload for debugging
        data = request.data.copy()
        data["raw_payload"] = request.data

        serializer = VoiceFormSerializer(data=data)
        if serializer.is_valid():
            serializer.save()
            return Response({"status": "success", "message": "Form saved successfully"}, status=status.HTTP_201_CREATED)
        else:
            return Response({"status": "error", "errors": serializer.errors}, status=status.HTTP_400_BAD_REQUEST)


class VoiceFormList(generics.ListAPIView):
    """
    Returns all VoiceForm entries, ordered by newest first.
    """
    queryset = VoiceForm.objects.all().order_by("-created_at")
    serializer_class = VoiceFormSerializer
