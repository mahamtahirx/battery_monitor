import csv
import io
import numpy as np
from datetime import datetime, timedelta
from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status, generics
from rest_framework.parsers import MultiPartParser, FormParser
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
        data = request.data.copy()
        data["raw_payload"] = request.data

        serializer = VoiceFormSerializer(data=data)
        if serializer.is_valid():
            serializer.save()
            return Response({"status": "success", "message": "Form saved successfully"}, status=status.HTTP_201_CREATED)
        else:
            return Response({"status": "error", "errors": serializer.errors}, status=status.HTTP_400_BAD_REQUEST)


class VoiceFormList(generics.ListAPIView):
    """Returns all VoiceForm entries, ordered by newest first."""
    queryset = VoiceForm.objects.all().order_by("-created_at")
    serializer_class = VoiceFormSerializer


class AnomalyDetectionView(APIView):
    """
    Accepts CSV file upload and performs anomaly detection using ALGAN, GAN, or BERT models.
    """
    parser_classes = (MultiPartParser, FormParser)

    # Map frontend model names to backend model types
    MODEL_MAP = {
        'isolation_forest': 'algan',  # Use ALGAN for Isolation Forest option
        'autoencoder': 'bert',         # Use BERT for Autoencoder option
        'ocsvm': 'gan',                # Use GAN for One-Class SVM option
        'algan': 'algan',
        'gan': 'gan',
        'bert': 'bert',
    }

    def post(self, request, format=None):
        file = request.FILES.get('file')
        model_type = request.data.get('model', 'algan')

        if not file:
            return Response({
                'status': 'error',
                'message': 'No file uploaded'
            }, status=status.HTTP_400_BAD_REQUEST)

        try:
            # Parse CSV
            decoded = file.read().decode('utf-8')
            reader = csv.DictReader(io.StringIO(decoded))
            rows = list(reader)

            if not rows:
                return Response({
                    'status': 'error',
                    'message': 'CSV file is empty'
                }, status=status.HTTP_400_BAD_REQUEST)

            # Extract data from CSV
            results, numeric_data = self._parse_csv_data(rows)

            if not numeric_data:
                return Response({
                    'status': 'error',
                    'message': 'No numeric data found in CSV'
                }, status=status.HTTP_400_BAD_REQUEST)

            # Run anomaly detection with ML models
            ml_model_type = self.MODEL_MAP.get(model_type, 'algan')
            results = self._run_ml_detection(results, numeric_data, ml_model_type)

            # Calculate statistics
            total_records = len(results)
            anomaly_count = sum(1 for r in results if r['is_anomaly'])
            anomaly_rate = round((anomaly_count / total_records * 100), 2) if total_records > 0 else 0

            return Response({
                'status': 'success',
                'model': model_type,
                'total_records': total_records,
                'anomaly_count': anomaly_count,
                'anomaly_rate': anomaly_rate,
                'results': results
            })

        except Exception as e:
            import traceback
            traceback.print_exc()
            return Response({
                'status': 'error',
                'message': str(e)
            }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    def _parse_csv_data(self, rows):
        """Parse CSV rows and extract battery data."""
        column_mapping = {
            'voltage': ['voltage', 'terminal_voltage', 'volt', 'v'],
            'current': ['current', 'terminal_current', 'amp', 'a', 'i'],
            'temperature': ['temperature', 'temp', 't', 'celsius'],
            'soh': ['soh', 'state_of_health', 'health'],
            'capacity': ['capacity', 'cap'],
            'cycle': ['cycle', 'cycles', 'cycle_count'],
            'timestamp': ['timestamp', 'time', 'datetime', 'date'],
        }

        def find_column(row, names):
            row_lower = {k.lower().strip(): k for k in row.keys()}
            for name in names:
                if name in row_lower:
                    return row_lower[name]
            return None

        results = []
        numeric_data = []
        base_time = datetime.now()

        for idx, row in enumerate(rows):
            voltage_col = find_column(row, column_mapping['voltage'])
            current_col = find_column(row, column_mapping['current'])
            temp_col = find_column(row, column_mapping['temperature'])
            soh_col = find_column(row, column_mapping['soh'])
            timestamp_col = find_column(row, column_mapping['timestamp'])

            try:
                voltage = float(row[voltage_col]) if voltage_col and row.get(voltage_col) else None
            except (ValueError, TypeError):
                voltage = None
            
            try:
                current = float(row[current_col]) if current_col and row.get(current_col) else None
            except (ValueError, TypeError):
                current = None
            
            try:
                temperature = float(row[temp_col]) if temp_col and row.get(temp_col) else None
            except (ValueError, TypeError):
                temperature = None
            
            try:
                soh = float(row[soh_col]) if soh_col and row.get(soh_col) else None
            except (ValueError, TypeError):
                soh = None

            # Get timestamp or generate one
            if timestamp_col and row.get(timestamp_col):
                timestamp = row[timestamp_col]
            else:
                timestamp = (base_time - timedelta(seconds=(len(rows) - idx) * 5)).strftime('%Y-%m-%d %H:%M:%S')

            results.append({
                'timestamp': timestamp,
                'voltage': voltage,
                'current': current,
                'temperature': temperature,
                'soh': soh,
                'anomaly_score': 0.0,
                'is_anomaly': False
            })

            # Collect numeric values for ML model
            values = []
            if voltage is not None:
                values.append(voltage)
            if current is not None:
                values.append(current)
            if temperature is not None:
                values.append(temperature)
            if soh is not None:
                values.append(soh)

            if values:
                numeric_data.append(values)

        return results, numeric_data

    def _run_ml_detection(self, results, numeric_data, model_type):
        """Run anomaly detection using ML models."""
        try:
            from .ml_models import detect_anomalies
            
            # Ensure all rows have same number of features (pad with zeros if needed)
            max_features = max(len(v) for v in numeric_data)
            padded_data = []
            for values in numeric_data:
                padded = values + [0.0] * (max_features - len(values))
                padded_data.append(padded)
            
            data_array = np.array(padded_data, dtype=np.float32)
            
            # Run ML model
            is_anomaly, anomaly_scores = detect_anomalies(data_array, model_type)
            
            # Update results with ML predictions
            for i in range(min(len(results), len(is_anomaly))):
                results[i]['is_anomaly'] = bool(is_anomaly[i])
                results[i]['anomaly_score'] = round(float(anomaly_scores[i]), 3)
            
        except Exception as e:
            # Fallback to statistical detection if ML models fail
            print(f"ML model failed, using fallback: {e}")
            results = self._fallback_detection(results, numeric_data)
        
        return results

    def _fallback_detection(self, results, numeric_data):
        """Fallback statistical anomaly detection."""
        if not numeric_data:
            return results
        
        # Pad data
        max_features = max(len(v) for v in numeric_data)
        padded_data = [v + [0.0] * (max_features - len(v)) for v in numeric_data]
        data_array = np.array(padded_data)
        
        # Z-score based detection
        means = np.mean(data_array, axis=0)
        stds = np.std(data_array, axis=0)
        threshold = 2.5
        
        for i, values in enumerate(padded_data):
            z_scores = np.abs((np.array(values) - means) / (stds + 1e-10))
            max_z = float(np.max(z_scores))
            anomaly_score = round((max_z - threshold) / threshold, 3)
            results[i]['anomaly_score'] = anomaly_score
            results[i]['is_anomaly'] = max_z > threshold
        
        return results



@method_decorator(csrf_exempt, name="dispatch")
class AnomalyDetectionJSONView(APIView):
    """
    JSON-based anomaly detection endpoint for mobile apps.
    Accepts JSON array of battery data and returns anomaly predictions.
    """
    
    MODEL_MAP = {
        'algan': 'algan',
        'gan': 'gan',
        'bert': 'bert',
    }

    def post(self, request, format=None):
        data = request.data.get('data', [])
        model_type = request.data.get('model', 'algan')

        if not data:
            return Response({
                'status': 'error',
                'message': 'No data provided'
            }, status=status.HTTP_400_BAD_REQUEST)

        try:
            results = []
            numeric_data = []
            
            for idx, item in enumerate(data):
                # Extract values from JSON
                voltage = item.get('terminal_voltage') or item.get('voltage')
                current = item.get('terminal_current') or item.get('current')
                temperature = item.get('temperature')
                charge_current = item.get('charge_current', 0)
                charge_voltage = item.get('charge_voltage', 0)
                capacity = item.get('capacity', 0)
                soh = item.get('soh')
                timestamp = item.get('time') or item.get('timestamp') or datetime.now().isoformat()
                
                results.append({
                    'timestamp': timestamp,
                    'voltage': voltage,
                    'current': current,
                    'temperature': temperature,
                    'soh': soh,
                    'anomaly_score': 0.0,
                    'is_anomaly': False
                })
                
                # Build feature vector (7 features for ALGAN/GAN, 8 for BERT)
                values = [
                    float(voltage) if voltage is not None else 0.0,
                    float(current) if current is not None else 0.0,
                    float(temperature) if temperature is not None else 0.0,
                    float(charge_current) if charge_current is not None else 0.0,
                    float(charge_voltage) if charge_voltage is not None else 0.0,
                    float(capacity) if capacity is not None else 0.0,
                    float(soh) if soh is not None else 0.0,
                ]
                numeric_data.append(values)
            
            if not numeric_data:
                return Response({
                    'status': 'error',
                    'message': 'No valid numeric data found'
                }, status=status.HTTP_400_BAD_REQUEST)
            
            # Run ML detection
            ml_model_type = self.MODEL_MAP.get(model_type, 'algan')
            
            try:
                from .ml_models import detect_anomalies
                
                data_array = np.array(numeric_data, dtype=np.float32)
                is_anomaly, anomaly_scores = detect_anomalies(data_array, ml_model_type)
                
                for i in range(min(len(results), len(is_anomaly))):
                    results[i]['is_anomaly'] = bool(is_anomaly[i])
                    results[i]['anomaly_score'] = round(float(anomaly_scores[i]), 3)
                    
            except Exception as e:
                print(f"ML model failed: {e}")
                # Fallback to statistical detection
                data_array = np.array(numeric_data)
                means = np.mean(data_array, axis=0)
                stds = np.std(data_array, axis=0)
                threshold = 2.5
                
                for i, values in enumerate(numeric_data):
                    z_scores = np.abs((np.array(values) - means) / (stds + 1e-10))
                    max_z = float(np.max(z_scores))
                    results[i]['anomaly_score'] = round((max_z - threshold) / threshold, 3)
                    results[i]['is_anomaly'] = max_z > threshold
            
            # Calculate statistics
            total_records = len(results)
            anomaly_count = sum(1 for r in results if r['is_anomaly'])
            anomaly_rate = round((anomaly_count / total_records * 100), 2) if total_records > 0 else 0

            return Response({
                'status': 'success',
                'model': model_type,
                'total_records': total_records,
                'anomaly_count': anomaly_count,
                'anomaly_rate': anomaly_rate,
                'results': results
            })

        except Exception as e:
            import traceback
            traceback.print_exc()
            return Response({
                'status': 'error',
                'message': str(e)
            }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
