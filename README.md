# 📊 Forecasting de Ventas con Machine Learning

> Sistema de predicción de ventas utilizando HistGradientBoostingRegressor para optimizar estrategias de pricing y competencia en el sector retail deportivo.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.6+-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)
<!-- ![License](https://img.shields.io/badge/License-MIT-green.svg) -->

## 🎯 Descripción del Proyecto

Este proyecto implementa un sistema completo de **forecasting de ventas** que permite predecir las unidades vendidas de productos deportivos para el mes de noviembre de 2025. El sistema utiliza técnicas avanzadas de Machine Learning con predicción recursiva, considerando variables de precio, competencia, estacionalidad y eventos especiales como Black Friday.
Este proyecto forma parte del programa **tuprimeraexperiencia** creado por Isaac Gónzalez.
Este proyecto tuvo como objetivo poner en práctica todo el pipeline que se requiere para un problema real de ciencia de datos aplicado, desde la configuración del entorno de desarrollo e importación de los datos hasta la modelización y finalmente el deployment del modelo.
Muchas etapas se realizaron de manera simplificada con el fin de concentrar el aprendizaje en el proceso fundamental de estos proyectos.
Los datos utilizados son sintéticos pero cumplen su cometido de lograr desarrollar una app en base al modelo entrenado de forma práctica.

### Características Principales

- ✅ **Predicción recursiva día a día** con actualización de lags
- ✅ **Simulador interactivo** para análisis de escenarios de pricing
- ✅ **Comparativa de competencia** (-5%, actual, +5%)
- ✅ **Visualización de KPIs** y métricas clave
- ✅ **Interfaz web moderna** con Streamlit
- ✅ **Soporte para 24 productos** en 4 categorías (Running, Fitness, Wellness, Outdoor)

## 🏗️ Estructura del Proyecto

```
ForecastingVentas/
│
├── data/
│   ├── raw/                          # Datos originales
│   │   ├── entrenamiento/
│   │   │   ├── ventas.csv           # Histórico de ventas
│   │   │   └── competencia.csv      # Precios de competidores
│   │   └── inferencia/
│   │       └── ventas_2025_inferencia.csv
│   │
│   └── processed/                    # Datos procesados
│       ├── df.csv                   # Dataset de entrenamiento transformado
│       └── inferencia_df_transformado.csv
│
├── notebooks/
│   ├── entrenamiento.ipynb          # EDA, feature engineering y entrenamiento
│   └── forecasting.ipynb            # Análisis de predicciones
│
├── models/
│   └── modelo_final.joblib          # Modelo HistGradientBoosting entrenado
│
├── app/
│   └── app.py                       # Aplicación Streamlit
│
├── requirements.txt                  # Dependencias del proyecto
└── README.md
```

## 🚀 Instalación y Configuración

### Requisitos Previos

- Python 3.8 o superior
- pip (gestor de paquetes de Python)

### Pasos de Instalación

1. **Clonar el repositorio**
```bash
git clone https://github.com/tu-usuario/ForecastingVentas.git
cd ForecastingVentas
```

2. **Crear un entorno virtual (recomendado)**
```bash
# Windows
python -m venv env
env\Scripts\activate

# Linux/Mac
python3 -m venv env
source env/bin/activate
```

3. **Instalar dependencias**
```bash
pip install -r requirements.txt
```

## 💻 Uso del Proyecto

### 1. Entrenamiento del Modelo

Ejecuta el notebook `notebooks/entrenamiento.ipynb` para:
- Realizar análisis exploratorio de datos (EDA)
- Aplicar feature engineering (lags, media móvil, variables temporales)
- Entrenar el modelo HistGradientBoostingRegressor
- Guardar el modelo en `models/modelo_final.joblib`

### 2. Ejecutar la Aplicación Web

```bash
cd app
streamlit run app.py
```

La aplicación se abrirá en tu navegador en `http://localhost:8501`

### 3. Usar el Simulador

1. **Seleccionar Producto**: Elige uno de los 24 productos disponibles
2. **Ajustar Descuento**: Modifica el precio (-50% a +50%)
3. **Escenario de Competencia**: Selecciona entre:
   - Actual (0%): Mantiene precios de competencia
   - Competencia -5%: Competidores bajan precios 5%
   - Competencia +5%: Competidores suben precios 5%
4. **Presionar "🚀 Simular Ventas"**: Genera predicciones y visualizaciones

## 📊 Características del Modelo

### Variables Utilizadas

**Variables Temporales:**
- Fecha, año, mes, día del mes, día de la semana
- Semana del año, trimestre
- Flags: fin de semana, principio/fin de mes, festivos
- Black Friday, Cyber Monday

**Variables de Producto:**
- Precio base, precio de venta, precio competencia
- Descuento porcentaje, ratio precio
- Categoría y subcategoría (one-hot encoded)
- Flag de producto estrella

**Variables de Serie Temporal:**
- Lags 1-7 días de unidades vendidas
- Media móvil de 7 días

### Algoritmo

- **Modelo**: HistGradientBoostingRegressor (Scikit-learn)
- **Estrategia**: Predicción recursiva día a día
- **Período**: Noviembre 2025 (30 días)
- **Actualización**: Los lags se recalculan con cada predicción

### Métricas del Modelo

```
MAE: 1.03 unidades
RMSE: 2.14 unidades
R²: ~0.884
```

## 🎨 Capturas de Pantalla

### Dashboard Principal
![Dashboard](docs/screenshots/dashboard.png)

### Comparativa de Escenarios
![Comparativa](docs/screenshots/comparativa.png)

### Predicción Diaria
![Gráfico](docs/screenshots/grafico.png)

## 📈 Casos de Uso

1. **Optimización de Pricing**: Simula diferentes niveles de descuento para maximizar ingresos
2. **Análisis de Competencia**: Evalúa el impacto de cambios en precios de competidores
3. **Planificación de Inventario**: Predice demanda para ajustar stock
4. **Estrategia de Black Friday**: Optimiza precios para el evento más importante del mes

## 🛠️ Tecnologías Utilizadas

| Tecnología | Uso |
|------------|-----|
| **Python 3.8+** | Lenguaje principal |
| **Pandas** | Manipulación de datos |
| **NumPy** | Operaciones numéricas |
| **Scikit-learn** | Machine Learning |
| **Streamlit** | Interfaz web interactiva |
| **Matplotlib & Seaborn** | Visualización de datos |
| **Jupyter Notebook** | Análisis y desarrollo |
| **Joblib** | Serialización de modelos |
| **GitHub Copilot** | Asistente de desarrollo con IA |

## 📋 Dependencias

```txt
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
streamlit
holidays
joblib
```

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Para cambios importantes:

1. Fork el proyecto
2. Crea una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## 📝 Roadmap

- [ ] Añadir más algoritmos de ML (XGBoost, LightGBM)
- [ ] Implementar validación cruzada temporal
- [ ] Añadir intervalos de confianza en predicciones
- [ ] Exportar resultados a Excel/CSV
- [ ] Añadir más visualizaciones interactivas
- [ ] Implementar API REST para integraciones
- [ ] Dashboard de comparación multi-producto

## 🐛 Problemas Conocidos

- Algunas métricas pueden no visualizarse correctamente en modo oscuro (resuelto en última versión)
- Los resultados obtenidos son puramente ilustrativos y fueron creados con fines puramente didácticos para desarrollar este proyecto. Puede que los resultados sean incoherentes.

## 👨‍💻 Autor

**Benjamín Corujo**
- GitHub: [@corujobenjamin30](https://github.com/corujobenjamin30)
- LinkedIn: [Benjamin Corujo](www.linkedin.com/in/benjamin-corujo-alanis)

<!-- ## 📄 Licencia

Este proyecto está bajo la Licencia MIT - ver el archivo [LICENSE](LICENSE) para más detalles. -->

## 🙏 Agradecimientos

- Dataset inspirado en casos de uso simulados con datos sintéticos del rubro retail deportivo
- A Isaac González quién se tomó el tiempo de crear el proyecto **tuprimeraexperiencia** por la cual pude completar mi primer proyecto de ciencias de datos aplicado, un trabajo que sin dudas es y será de ayuda para todos los que comenzamos en este mundo de ciencia de datos apoyado por herramientas de IA.

---

⭐ Si este proyecto te resulta útil, considera darle una estrella en GitHub!

**Última actualización**: Noviembre 2025