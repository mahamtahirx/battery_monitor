from rest_framework import serializers
from .models import VoiceForm
from django.utils.dateparse import parse_datetime

# class VoiceFormSerializer(serializers.ModelSerializer):
#     class Meta:
#         model = VoiceForm
#         fields = "__all__"
#         read_only_fields = ("id", "created_at")

#     def validate_task_datetime(self, value):
#         # ensures Django receives a timezone-aware datetime if possible
#         if isinstance(value, str):
#             dt = parse_datetime(value)
#             if dt is None:
#                 raise serializers.ValidationError("task_datetime must be ISO8601 datetime string")
#             return dt
#         return value


class VoiceFormSerializer(serializers.ModelSerializer):
    class Meta:
        model = VoiceForm
        fields = "__all__"
        read_only_fields = ("id", "created_at")

    def validate_time(self, value):
        if isinstance(value, str):
            dt = parse_datetime(value)
            if dt is None:
                raise serializers.ValidationError("time must be ISO8601 datetime string")
            return dt
        return value
