"""
Script de Entrenamiento del Modelo de Machine Learning
Algoritmo: XGBoost (Extreme Gradient Boosting)

XGBoost es un algoritmo de aprendizaje supervisado basado en árboles de decisión
que utiliza gradient boosting. Funciona creando múltiples árboles de forma
secuencial, donde cada nuevo árbol intenta corregir los errores del anterior.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import xgboost as xgb
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# PASO 1: CARGAR Y EXPLORAR LOS DATOS
# ============================================
print("=" * 50)
print("PASO 1: Cargando datos...")
print("=" * 50)

# Cargar el dataset
df = pd.read_csv('../data/pokemon.csv')

# Mostrar información básica
print(f"\nDimensiones del dataset: {df.shape}")
print(f"Total de registros: {df.shape[0]}")
print(f"\nPrimeras 5 filas:")
print(df.head())

print(f"\nInformación de columnas:")
print(df.info())

print(f"\nValores nulos por columna:")
print(df.isnull().sum())

# ============================================
# PASO 2: PREPROCESAMIENTO DE DATOS
# ============================================
print("\n" + "=" * 50)
print("PASO 2: Preprocesamiento de datos...")
print("=" * 50)

# Eliminar columna # (índice redundante)
df = df.drop(['#'], axis=1)

# Manejar valores nulos en Type 2 (rellenar con 'None')
df['Type 2'] = df['Type 2'].fillna('None')

# Verificar distribución de clases
print(f"\nDistribución de Pokémon Legendarios:")
print(df['Legendary'].value_counts())
print(f"\nPorcentaje de legendarios: {df['Legendary'].sum() / len(df) * 100:.2f}%")

# Codificar variables categóricas
# LabelEncoder convierte texto a números (ej: 'Fire' -> 0, 'Water' -> 1, etc.)
le_type1 = LabelEncoder()
le_type2 = LabelEncoder()

df['Type 1'] = le_type1.fit_transform(df['Type 1'])
df['Type 2'] = le_type2.fit_transform(df['Type 2'])

# Guardar los encoders para usarlos en la API
joblib.dump(le_type1, '../models/label_encoder_type1.pkl')
joblib.dump(le_type2, '../models/label_encoder_type2.pkl')

# Eliminar columna Name (no es útil para predicción)
df = df.drop(['Name'], axis=1)

# ============================================
# PASO 3: SEPARAR FEATURES Y TARGET
# ============================================
print("\n" + "=" * 50)
print("PASO 3: Separando variables...")
print("=" * 50)

# X = características (features) - todo excepto Legendary
# y = variable objetivo (target) - lo que queremos predecir
X = df.drop('Legendary', axis=1)
y = df['Legendary']

print(f"\nCaracterísticas seleccionadas:")
print(X.columns.tolist())
print(f"\nForma de X: {X.shape}")
print(f"Forma de y: {y.shape}")

# ============================================
# PASO 4: DIVIDIR EN CONJUNTO DE ENTRENAMIENTO Y PRUEBA
# ============================================
print("\n" + "=" * 50)
print("PASO 4: División train/test...")
print("=" * 50)

# Dividir 80% para entrenamiento, 20% para prueba
# random_state=42 asegura reproducibilidad
# stratify=y mantiene la proporción de clases en ambos conjuntos
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTamaño conjunto de entrenamiento: {X_train.shape[0]}")
print(f"Tamaño conjunto de prueba: {X_test.shape[0]}")

# ============================================
# PASO 5: NORMALIZAR DATOS
# ============================================
print("\n" + "=" * 50)
print("PASO 5: Normalizando datos...")
print("=" * 50)

# StandardScaler transforma los datos para que tengan media=0 y desviación=1
# Esto ayuda a que el modelo converja más rápido
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Guardar el scaler para usarlo en la API
joblib.dump(scaler, '../models/scaler.pkl')

print("Normalización completada.")

# ============================================
# PASO 6: ENTRENAR MODELO XGBOOST
# ============================================
print("\n" + "=" * 50)
print("PASO 6: Entrenando modelo XGBoost...")
print("=" * 50)

"""
Parámetros de XGBoost explicados:
- max_depth=5: Profundidad máxima de cada árbol (evita overfitting)
- learning_rate=0.1: Velocidad de aprendizaje (más bajo = más conservador)
- n_estimators=200: Número de árboles a construir
- objective='binary:logistic': Clasificación binaria
- eval_metric='logloss': Métrica para evaluar el modelo
- use_label_encoder=False: Evita warnings
- random_state=42: Reproducibilidad
"""

model = xgb.XGBClassifier(
    max_depth=5,
    learning_rate=0.1,
    n_estimators=200,
    objective='binary:logistic',
    eval_metric='logloss',
    use_label_encoder=False,
    random_state=42
)

# Entrenar el modelo
model.fit(X_train_scaled, y_train)

print("Entrenamiento completado.")

# ============================================
# PASO 7: EVALUAR EL MODELO
# ============================================
print("\n" + "=" * 50)
print("PASO 7: Evaluando modelo...")
print("=" * 50)

# Hacer predicciones en el conjunto de prueba
y_pred = model.predict(X_test_scaled)

# Calcular métricas
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"\n{'MÉTRICAS DEL MODELO':^50}")
print("=" * 50)
print(f"Accuracy (Exactitud):  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision (Precisión): {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall (Sensibilidad): {recall:.4f} ({recall*100:.2f}%)")
print(f"F1-Score:              {f1:.4f} ({f1*100:.2f}%)")
print("=" * 50)

"""
Explicación de métricas:
- Accuracy: % de predicciones correctas totales
- Precision: De los que predije como legendarios, cuántos lo son realmente
- Recall: De todos los legendarios, cuántos detecté
- F1-Score: Balance entre precision y recall
"""

# Matriz de confusión
cm = confusion_matrix(y_test, y_pred)
print(f"\nMatriz de Confusión:")
print(cm)

# Visualizar matriz de confusión
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Matriz de Confusión')
plt.ylabel('Real')
plt.xlabel('Predicción')
plt.savefig('../models/confusion_matrix.png')
print("\nMatriz de confusión guardada en: ../models/confusion_matrix.png")

# Importancia de características
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\nImportancia de características:")
print(feature_importance)

# Visualizar importancia
plt.figure(figsize=(10, 6))
plt.barh(feature_importance['feature'], feature_importance['importance'])
plt.xlabel('Importancia')
plt.title('Importancia de Características')
plt.tight_layout()
plt.savefig('../models/feature_importance.png')
print("Importancia de características guardada en: ../models/feature_importance.png")

# ============================================
# PASO 8: GUARDAR EL MODELO
# ============================================
print("\n" + "=" * 50)
print("PASO 8: Guardando modelo...")
print("=" * 50)

joblib.dump(model, '../models/xgboost_model.pkl')
print("Modelo guardado en: ../models/xgboost_model.pkl")

# Guardar nombres de columnas para referencia
joblib.dump(X.columns.tolist(), '../models/feature_names.pkl')
print("Nombres de características guardados.")

print("\n" + "=" * 50)
print("¡ENTRENAMIENTO COMPLETADO EXITOSAMENTE!")
print("=" * 50)