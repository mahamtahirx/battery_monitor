from django.db import models

# Create your models here.

# class VoiceForm(models.Model):
#     operator_name = models.CharField(max_length=255)
#     battery_id = models.CharField(max_length=100)
#     task_datetime = models.DateTimeField()
#     environment = models.TextField(blank=True, null=True)
#     observations = models.TextField(blank=True, null=True)
#     fault_description = models.TextField(blank=True, null=True)
#     additional_notes = models.TextField(blank=True, null=True)

#     # optional: store raw JSON payload for debugging
#     raw_payload = models.JSONField(blank=True, null=True)

#     created_at = models.DateTimeField(auto_now_add=True)

#     def __str__(self):
#         return f"{self.operator_name} - {self.battery_id} - {self.task_datetime}"


class VoiceForm(models.Model):
    terminal_voltage = models.FloatField()
    terminal_current = models.FloatField()
    temperature = models.FloatField()
    charge_current = models.FloatField()
    charge_voltage = models.FloatField()
    time = models.DateTimeField()
    capacity = models.FloatField()
    cycle = models.IntegerField()
    soh = models.FloatField()  # State of Health (percentage)

    raw_payload = models.JSONField(blank=True, null=True)

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Battery Data at {self.time}"
