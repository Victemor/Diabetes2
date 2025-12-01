/**
 * Aplicación React para Predicción de Pokémon Legendarios
 * 
 * Este componente permite al usuario ingresar estadísticas de un Pokémon
 * y predecir si es legendario usando el modelo de ML.
 */

import React, { useState, useEffect } from 'react';
import axios from 'axios';
import './App.css';

function App() {
  // ============================================
  // ESTADO DEL COMPONENTE
  // ============================================
  
  /**
   * useState es un Hook de React que permite manejar estado en componentes funcionales
   * Cada variable de estado tiene un valor inicial y una función para actualizarlo
   */
  
  // Datos del formulario
  const [formData, setFormData] = useState({
    'Type 1': 'Fire',
    'Type 2': '',
    'Total': 500,
    'HP': 80,
    'Attack': 80,
    'Defense': 80,
    'Sp. Atk': 80,
    'Sp. Def': 80,
    'Speed': 80,
    'Generation': 1
  });
  
  // Estado de la predicción
  const [prediction, setPrediction] = useState(null);
  
  // Estado de carga (mientras esperamos respuesta de la API)
  const [loading, setLoading] = useState(false);
  
  // Estado de error
  const [error, setError] = useState(null);
  
  // Tipos de Pokémon disponibles (se cargan de la API)
  const [types, setTypes] = useState([]);
  
  // Estado de conexión con la API
  const [apiOnline, setApiOnline] = useState(false);

  // ============================================
  // EFECTO: VERIFICAR CONEXIÓN Y CARGAR TIPOS
  // ============================================
  
  /**
   * useEffect se ejecuta cuando el componente se monta
   * Similar a componentDidMount en componentes de clase
   */
  useEffect(() => {
    checkAPIHealth();
    loadTypes();
  }, []); // [] significa que solo se ejecuta una vez al montar

  /**
   * Verifica si la API está en línea
   */
  const checkAPIHealth = async () => {
    try {
      const response = await axios.get('http://localhost:5000/health');
      setApiOnline(response.data.status === 'healthy');
    } catch (err) {
      setApiOnline(false);
      console.error('API no disponible:', err);
    }
  };

  /**
   * Carga los tipos de Pokémon disponibles desde la API
   */
  const loadTypes = async () => {
    try {
      const response = await axios.get('http://localhost:5000/model-info');
      setTypes(response.data.types_type1);
    } catch (err) {
      console.error('Error cargando tipos:', err);
      // Tipos por defecto si falla la carga
      setTypes(['Fire', 'Water', 'Grass', 'Electric', 'Psychic', 'Dragon']);
    }
  };

  // ============================================
  // MANEJADORES DE EVENTOS
  // ============================================

  /**
   * Maneja cambios en los campos del formulario
   * Se ejecuta cada vez que el usuario escribe o selecciona algo
   */
  const handleInputChange = (e) => {
    const { name, value } = e.target;
    
    setFormData(prevData => ({
      ...prevData, // Mantiene los valores anteriores
      [name]: value // Actualiza solo el campo que cambió
    }));
  };

  /**
   * Calcula el total de estadísticas automáticamente
   */
  const calculateTotal = () => {
    const total = 
      parseInt(formData.HP || 0) +
      parseInt(formData.Attack || 0) +
      parseInt(formData.Defense || 0) +
      parseInt(formData['Sp. Atk'] || 0) +
      parseInt(formData['Sp. Def'] || 0) +
      parseInt(formData.Speed || 0);
    
    setFormData(prevData => ({
      ...prevData,
      Total: total
    }));
  };

  /**
   * Maneja el envío del formulario
   */
  const handleSubmit = async (e) => {
    e.preventDefault(); // Previene recarga de página
    
    setLoading(true);
    setError(null);
    setPrediction(null);

    try {
      // Hacer petición POST a la API
      const response = await axios.post(
        'http://localhost:5000/predict',
        formData,
        {
          headers: {
            'Content-Type': 'application/json'
          }
        }
      );

      // Guardar resultado
      setPrediction(response.data);
      
    } catch (err) {
      // Manejar errores
      if (err.response) {
        // La API respondió con un error
        setError(err.response.data.message || 'Error al hacer predicción');
      } else if (err.request) {
        // No hubo respuesta de la API
        setError('No se pudo conectar con la API. ¿Está corriendo?');
      } else {
        // Otro tipo de error
        setError('Error inesperado: ' + err.message);
      }
      console.error('Error:', err);
    } finally {
      setLoading(false);
    }
  };

  /**
   * Resetea el formulario
   */
  const handleReset = () => {
    setFormData({
      'Type 1': 'Fire',
      'Type 2': '',
      'Total': 500,
      'HP': 80,
      'Attack': 80,
      'Defense': 80,
      'Sp. Atk': 80,
      'Sp. Def': 80,
      'Speed': 80,
      'Generation': 1
    });
    setPrediction(null);
    setError(null);
  };

  // ============================================
  // RENDERIZADO
  // ============================================

  return (
    <div className="App">
      {/* Header */}
      <header className="app-header">
        <h1>🔮 Predictor de Pokémon Legendarios</h1>
        <p>Usa Machine Learning para predecir si un Pokémon es legendario</p>
        
        {/* Indicador de estado de la API */}
        <div className={`api-status ${apiOnline ? 'online' : 'offline'}`}>
          <span className="status-dot"></span>
          API: {apiOnline ? 'Online' : 'Offline'}
        </div>
      </header>

      <div className="container">
        {/* Formulario */}
        <div className="form-section">
          <h2>Datos del Pokémon</h2>
          
          <form onSubmit={handleSubmit}>
            {/* Tipos */}
            <div className="form-row">
              <div className="form-group">
                <label>Tipo 1:</label>
                <select
                  name="Type 1"
                  value={formData['Type 1']}
                  onChange={handleInputChange}
                  required
                >
                  {types.map(type => (
                    <option key={type} value={type}>{type}</option>
                  ))}
                </select>
              </div>

              <div className="form-group">
                <label>Tipo 2:</label>
                <select
                  name="Type 2"
                  value={formData['Type 2']}
                  onChange={handleInputChange}
                >
                  <option value="">Ninguno</option>
                  {types.map(type => (
                    <option key={type} value={type}>{type}</option>
                  ))}
                </select>
              </div>
            </div>

            {/* Estadísticas */}
            <div className="stats-grid">
              <div className="form-group">
                <label>HP:</label>
                <input
                  type="number"
                  name="HP"
                  value={formData.HP}
                  onChange={handleInputChange}
                  min="1"
                  max="255"
                  required
                />
              </div>

              <div className="form-group">
                <label>Ataque:</label>
                <input
                  type="number"
                  name="Attack"
                  value={formData.Attack}
                  onChange={handleInputChange}
                  min="1"
                  max="255"
                  required
                />
              </div>

              <div className="form-group">
                <label>Defensa:</label>
                <input
                  type="number"
                  name="Defense"
                  value={formData.Defense}
                  onChange={handleInputChange}
                  min="1"
                  max="255"
                  required
                />
              </div>

              <div className="form-group">
                <label>Ataque Esp.:</label>
                <input
                  type="number"
                  name="Sp. Atk"
                  value={formData['Sp. Atk']}
                  onChange={handleInputChange}
                  min="1"
                  max="255"
                  required
                />
              </div>

              <div className="form-group">
                <label>Defensa Esp.:</label>
                <input
                  type="number"
                  name="Sp. Def"
                  value={formData['Sp. Def']}
                  onChange={handleInputChange}
                  min="1"
                  max="255"
                  required
                />
              </div>

              <div className="form-group">
                <label>Velocidad:</label>
                <input
                  type="number"
                  name="Speed"
                  value={formData.Speed}
                  onChange={handleInputChange}
                  min="1"
                  max="255"
                  required
                />
              </div>
            </div>

            {/* Total y Generación */}
            <div className="form-row">
              <div className="form-group">
                <label>Total:</label>
                <input
                  type="number"
                  name="Total"
                  value={formData.Total}
                  readOnly
                  className="readonly"
                />
                <button 
                  type="button" 
                  onClick={calculateTotal}
                  className="btn-secondary"
                >
                  Calcular Total
                </button>
              </div>

              <div className="form-group">
                <label>Generación:</label>
                <select
                  name="Generation"
                  value={formData.Generation}
                  onChange={handleInputChange}
                  required
                >
                  {[1, 2, 3, 4, 5, 6].map(gen => (
                    <option key={gen} value={gen}>Gen {gen}</option>
                  ))}
                </select>
              </div>
            </div>

            {/* Botones */}
            <div className="button-group">
              <button 
                type="submit" 
                className="btn-primary"
                disabled={loading || !apiOnline}
              >
                {loading ? 'Prediciendo...' : '🔮 Predecir'}
              </button>
              
              <button 
                type="button" 
                onClick={handleReset}
                className="btn-secondary"
              >
                Limpiar
              </button>
            </div>
          </form>
        </div>

        {/* Resultados */}
        <div className="results-section">
          {/* Mensaje de error */}
          {error && (
            <div className="error-message">
              <h3>❌ Error</h3>
              <p>{error}</p>
            </div>
          )}

          {/* Resultado de predicción */}
          {prediction && (
            <div className={`prediction-result ${prediction.is_legendary ? 'legendary' : 'normal'}`}>
              <h2>Resultado de la Predicción</h2>
              
              <div className="prediction-badge">
                <span className="prediction-icon">
                  {prediction.is_legendary ? '⭐' : '🎯'}
                </span>
                <span className="prediction-text">
                  {prediction.prediction}
                </span>
              </div>

              <div className="probability-section">
                <h3>Probabilidad</h3>
                <div className="probability-bar-container">
                  <div 
                    className="probability-bar"
                    style={{ width: `${prediction.probability * 100}%` }}
                  ></div>
                </div>
                <p className="probability-text">
                  {(prediction.probability * 100).toFixed(2)}%
                </p>
              </div>

              <div className="confidence-section">
                <span className={`confidence-badge ${prediction.confidence.toLowerCase()}`}>
                  Confianza: {prediction.confidence}
                </span>
              </div>

              <div className="details-section">
                <h3>Detalles</h3>
                <table>
                  <tbody>
                    <tr>
                      <td>No Legendario:</td>
                      <td>{(prediction.probabilities.not_legendary * 100).toFixed(2)}%</td>
                    </tr>
                    <tr>
                      <td>Legendario:</td>
                      <td>{(prediction.probabilities.legendary * 100).toFixed(2)}%</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Mensaje informativo */}
          {!prediction && !error && !loading && (
            <div className="info-message">
              <h3>ℹ️ Información</h3>
              <p>
                Complete el formulario con las estadísticas del Pokémon
                y haga clic en "Predecir" para obtener el resultado.
              </p>
              <div className="algorithm-info">
                <h4>Algoritmo: XGBoost</h4>
                <p>
                  XGBoost (Extreme Gradient Boosting) es un algoritmo de
                  aprendizaje supervisado que usa árboles de decisión con
                  gradient boosting para hacer predicciones precisas.
                </p>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Footer */}
      <footer className="app-footer">
        <p>
          Proyecto de Machine Learning | Algoritmo: XGBoost | 
          Backend: Flask | Frontend: React
        </p>
      </footer>
    </div>
  );
}

export default App;