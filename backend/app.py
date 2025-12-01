"""
API Flask para servir el modelo de Machine Learning
Esta API recibe datos de Pokémon y predice si es legendario o no
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd

# ============================================
# CONFIGURACIÓN DE LA APLICACIÓN
# ============================================

# Crear instancia de Flask
app = Flask(__name__)

# Habilitar CORS para permitir peticiones desde el frontend
# CORS (Cross-Origin Resource Sharing) permite que React se comunique con Flask
CORS(app)

# ============================================
# CARGAR MODELO Y HERRAMIENTAS
# ============================================

print("Cargando modelo y herramientas...")

# Cargar modelo entrenado
model = joblib.load('../models/xgboost_model.pkl')

# Cargar scaler (para normalizar datos entrantes)
scaler = joblib.load('../models/scaler.pkl')

# Cargar label encoders (para codificar tipos de Pokémon)
le_type1 = joblib.load('../models/label_encoder_type1.pkl')
le_type2 = joblib.load('../models/label_encoder_type2.pkl')

# Cargar nombres de características
feature_names = joblib.load('../models/feature_names.pkl')

print("Modelo cargado exitosamente!")
print(f"Características esperadas: {feature_names}")

# ============================================
# ENDPOINT: PÁGINA PRINCIPAL
# ============================================

@app.route('/', methods=['GET'])
def home():
    """
    Endpoint de bienvenida
    Ruta: http://localhost:5000/
    Método: GET
    """
    return jsonify({
        'message': 'API de Predicción de Pokémon Legendarios',
        'status': 'online',
        'version': '1.0',
        'endpoints': {
            '/': 'Información de la API',
            '/predict': 'Realizar predicción (POST)',
            '/health': 'Estado de salud de la API',
            '/model-info': 'Información del modelo'
        }
    })

# ============================================
# ENDPOINT: VERIFICAR SALUD DE LA API
# ============================================

@app.route('/health', methods=['GET'])
def health():
    """
    Endpoint para verificar que la API está funcionando
    Ruta: http://localhost:5000/health
    Método: GET
    """
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    })

# ============================================
# ENDPOINT: INFORMACIÓN DEL MODELO
# ============================================

@app.route('/model-info', methods=['GET'])
def model_info():
    """
    Endpoint que retorna información sobre el modelo
    Ruta: http://localhost:5000/model-info
    Método: GET
    """
    return jsonify({
        'algorithm': 'XGBoost',
        'features': feature_names,
        'n_features': len(feature_names),
        'types_type1': le_type1.classes_.tolist(),
        'types_type2': le_type2.classes_.tolist()
    })

# ============================================
# ENDPOINT: REALIZAR PREDICCIÓN
# ============================================

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint principal para hacer predicciones
    Ruta: http://localhost:5000/predict
    Método: POST
    
    Entrada esperada (JSON):
    {
        "Type 1": "Fire",
        "Type 2": "Flying",
        "Total": 534,
        "HP": 78,
        "Attack": 84,
        "Defense": 78,
        "Sp. Atk": 109,
        "Sp. Def": 85,
        "Speed": 100,
        "Generation": 1
    }
    
    Salida (JSON):
    {
        "prediction": "Legendary" o "Not Legendary",
        "probability": 0.85,
        "confidence": "High"
    }
    """
    
    try:
        # ============================================
        # PASO 1: RECIBIR Y VALIDAR DATOS
        # ============================================
        
        # Obtener datos JSON del request
        data = request.get_json()
        
        # Validar que se enviaron datos
        if not data:
            return jsonify({
                'error': 'No se recibieron datos',
                'message': 'Debe enviar un JSON con los datos del Pokémon'
            }), 400
        
        print(f"\nDatos recibidos: {data}")
        
        # ============================================
        # PASO 2: VALIDAR CAMPOS REQUERIDOS
        # ============================================
        
        required_fields = [
            'Type 1', 'Type 2', 'Total', 'HP', 'Attack', 
            'Defense', 'Sp. Atk', 'Sp. Def', 'Speed', 'Generation'
        ]
        
        missing_fields = [field for field in required_fields if field not in data]
        
        if missing_fields:
            return jsonify({
                'error': 'Campos faltantes',
                'missing_fields': missing_fields,
                'required_fields': required_fields
            }), 400
        
        # ============================================
        # PASO 3: PREPROCESAR DATOS
        # ============================================
        
        # Codificar Type 1
        try:
            type1_encoded = le_type1.transform([data['Type 1']])[0]
        except ValueError:
            return jsonify({
                'error': f"Tipo 1 '{data['Type 1']}' no válido",
                'valid_types': le_type1.classes_.tolist()
            }), 400
        
        # Codificar Type 2
        try:
            # Si Type 2 está vacío o es None, usar 'None'
            type2_value = data['Type 2'] if data['Type 2'] else 'None'
            type2_encoded = le_type2.transform([type2_value])[0]
        except ValueError:
            return jsonify({
                'error': f"Tipo 2 '{data['Type 2']}' no válido",
                'valid_types': le_type2.classes_.tolist()
            }), 400
        
        # Crear array con características en el orden correcto
        features = [
            type1_encoded,
            type2_encoded,
            float(data['Total']),
            float(data['HP']),
            float(data['Attack']),
            float(data['Defense']),
            float(data['Sp. Atk']),
            float(data['Sp. Def']),
            float(data['Speed']),
            int(data['Generation'])
        ]
        
        # Convertir a numpy array y reshape para una sola predicción
        features_array = np.array(features).reshape(1, -1)
        
        print(f"Features procesadas: {features_array}")
        
        # ============================================
        # PASO 4: NORMALIZAR DATOS
        # ============================================
        
        # Aplicar el mismo escalado que usamos en entrenamiento
        features_scaled = scaler.transform(features_array)
        
        # ============================================
        # PASO 5: HACER PREDICCIÓN
        # ============================================
        
        # predict() retorna 0 (No Legendario) o 1 (Legendario)
        prediction = model.predict(features_scaled)[0]
        
        # predict_proba() retorna probabilidades [prob_no_legendario, prob_legendario]
        probabilities = model.predict_proba(features_scaled)[0]
        probability_legendary = float(probabilities[1])
        
        print(f"Predicción: {prediction}")
        print(f"Probabilidades: {probabilities}")
        
        # ============================================
        # PASO 6: PREPARAR RESPUESTA
        # ============================================
        
        # Convertir predicción a texto legible
        prediction_text = "Legendary" if prediction == 1 else "Not Legendary"
        
        # Calcular nivel de confianza
        if probability_legendary >= 0.8 or probability_legendary <= 0.2:
            confidence = "High"
        elif probability_legendary >= 0.6 or probability_legendary <= 0.4:
            confidence = "Medium"
        else:
            confidence = "Low"
        
        # Preparar respuesta
        response = {
            'prediction': prediction_text,
            'is_legendary': bool(prediction),
            'probability': round(probability_legendary, 4),
            'confidence': confidence,
            'probabilities': {
                'not_legendary': round(float(probabilities[0]), 4),
                'legendary': round(float(probabilities[1]), 4)
            },
            'input_data': data
        }
        
        print(f"Respuesta: {response}")
        
        return jsonify(response), 200
    
    except ValueError as ve:
        # Error de validación de datos
        return jsonify({
            'error': 'Error de validación',
            'message': str(ve)
        }), 400
    
    except Exception as e:
        # Error inesperado
        print(f"Error: {str(e)}")
        return jsonify({
            'error': 'Error interno del servidor',
            'message': str(e)
        }), 500

# ============================================
# INICIAR SERVIDOR
# ============================================

if __name__ == '__main__':
    print("\n" + "="*50)
    print("API Flask iniciada")
    print("="*50)
    print("Endpoints disponibles:")
    print("  - http://localhost:5000/")
    print("  - http://localhost:5000/health")
    print("  - http://localhost:5000/model-info")
    print("  - http://localhost:5000/predict")
    print("="*50 + "\n")
    
    # Iniciar servidor
    # debug=True permite ver errores detallados y auto-reload
    # host='0.0.0.0' permite acceso desde otras máquinas
    # port=5000 es el puerto donde escucha la API
    app.run(debug=True, host='0.0.0.0', port=5000)