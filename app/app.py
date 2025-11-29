import streamlit as st
import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime

# Configuración de la página
st.set_page_config(
    page_title="Simulador de Ventas ML",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stMetric {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        border-radius: 10px;
        padding: 10px 30px;
        border: none;
        width: 100%;
    }
    .stButton>button:hover {
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.2);
    }
    h1, h2, h3 {
        color: white;
    }
    .stDataFrame {
        background-color: white;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# Función para cargar datos y modelo
@st.cache_resource
def cargar_modelo_y_datos():
    """
    Carga el modelo entrenado y el dataframe de inferencia transformado.
    Los datos de inferencia ya tienen todas las transformaciones aplicadas,
    incluyendo lags calculados desde octubre.
    """
    try:
        # Cargar modelo
        modelo = joblib.load('../models/modelo_final.joblib')
        
        # Cargar dataframe de inferencia (solo noviembre, pero lags ya calculados desde octubre)
        df_inferencia = pd.read_csv('../data/processed/inferencia_df_transformado.csv')
        df_inferencia['fecha'] = pd.to_datetime(df_inferencia['fecha'])
        
        return modelo, df_inferencia
    except Exception as e:
        st.error(f"❌ Error al cargar modelo o datos: {str(e)}")
        return None, None

# Función para actualizar variables de precio
def actualizar_variables_precio(df, ajuste_descuento, escenario_competencia):
    """
    Actualiza las variables de precio según los controles del usuario:
    - precio_venta basado en el ajuste de descuento
    - precio_competencia según el escenario seleccionado
    - Recalcula descuento_porcentaje y ratio_precio
    """
    df = df.copy()
    
    # Actualizar precio_venta según el ajuste de descuento
    # ajuste_descuento viene en porcentaje (-50 a +50)
    factor_descuento = 1 + (ajuste_descuento / 100)
    df['precio_venta'] = df['precio_base'] * factor_descuento
    
    # Actualizar precio_competencia según el escenario
    escenarios = {
        "Actual (0%)": 1.0,
        "Competencia -5%": 0.95,
        "Competencia +5%": 1.05
    }
    factor_competencia = escenarios[escenario_competencia]
    
    # Verificar si existen las columnas de competidores individuales
    if all(col in df.columns for col in ['Amazon', 'Decathlon', 'Deporvillage']):
        df['precio_competencia'] = (
            (df['Amazon'] * factor_competencia + 
             df['Decathlon'] * factor_competencia + 
             df['Deporvillage'] * factor_competencia) / 3
        )
    else:
        # Si no existen, ajustar la columna precio_competencia directamente
        df['precio_competencia'] = df['precio_competencia'] * factor_competencia
    
    # Recalcular descuento_porcentaje
    df['descuento_porcentaje'] = ((df['precio_venta'] - df['precio_base']) / df['precio_base']) * 100
    df['descuento_porcentaje'] = df['descuento_porcentaje'].round(2)
    
    # Recalcular ratio_precio
    df['ratio_precio'] = df['precio_venta'] / df['precio_competencia']
    
    return df

# Función para hacer predicciones recursivas
def predecir_recursivo(modelo, df_producto):
    """
    Realiza predicciones recursivas día por día para todo noviembre.
    
    IMPORTANTE: El día 1 de noviembre ya tiene lags correctos (calculados desde octubre).
    Para los días 2-30, actualiza los lags con las predicciones previas:
    - lag_1 = predicción del día anterior
    - lag_2 a lag_7 se desplazan
    - ma7 = promedio de las últimas 7 predicciones
    """
    df = df_producto.copy()
    df = df.sort_values('fecha').reset_index(drop=True)
    
    # Obtener las columnas que el modelo espera
    feature_names = modelo.feature_names_in_
    
    # Array para almacenar las predicciones
    predicciones = []
    
    # Nombres exactos de las columnas lag
    lag_cols = [f'unidades_vendidas_lag{i}' for i in range(1, 8)]
    ma_col = 'unidades_vendidas_ma7'
    
    # Predecir día por día
    for idx in range(len(df)):
        # Preparar los datos para predicción (solo las columnas que el modelo espera)
        X = df.loc[idx:idx, feature_names]
        
        # Hacer la predicción
        prediccion = modelo.predict(X)[0]
        prediccion = max(0, prediccion)  # Asegurar que no sea negativa
        predicciones.append(prediccion)
        
        # Si no es el último día, actualizar lags para el siguiente día
        if idx < len(df) - 1:
            # Actualizar lag_1 con la predicción actual
            df.loc[idx + 1, 'unidades_vendidas_lag1'] = prediccion
            
            # Desplazar lags 2-7 (lag_2 toma el valor anterior de lag_1, etc.)
            for i in range(7, 1, -1):
                lag_actual = f'unidades_vendidas_lag{i}'
                lag_anterior = f'unidades_vendidas_lag{i-1}'
                df.loc[idx + 1, lag_actual] = df.loc[idx, lag_anterior]
            
            # Actualizar media móvil con las últimas 7 predicciones disponibles
            inicio_ventana = max(0, idx - 6)
            predicciones_ventana = predicciones[inicio_ventana:idx + 1]
            df.loc[idx + 1, ma_col] = np.mean(predicciones_ventana)
    
    # Añadir las predicciones al dataframe
    df['unidades_predichas'] = predicciones
    df['ingresos_proyectados'] = df['unidades_predichas'] * df['precio_venta']
    
    return df

# Función para comparar escenarios
def comparar_escenarios(modelo, df_producto_base, ajuste_descuento):
    """
    Compara los 3 escenarios de competencia manteniendo el descuento del usuario.
    Retorna un diccionario con los resultados de cada escenario.
    """
    escenarios = ["Actual (0%)", "Competencia -5%", "Competencia +5%"]
    resultados = {}
    
    for escenario in escenarios:
        # Actualizar variables de precio para este escenario
        df_escenario = actualizar_variables_precio(
            df_producto_base.copy(),
            ajuste_descuento,
            escenario
        )
        
        # Predecir recursivamente
        df_predicho = predecir_recursivo(modelo, df_escenario)
        
        # Calcular totales
        resultados[escenario] = {
            'unidades_totales': df_predicho['unidades_predichas'].sum(),
            'ingresos_totales': df_predicho['ingresos_proyectados'].sum()
        }
    
    return resultados

# Cargar modelo y datos
modelo, df_inferencia = cargar_modelo_y_datos()

if modelo is None or df_inferencia is None:
    st.stop()

# SIDEBAR - Controles de simulación
st.sidebar.title("⚙️ Controles de Simulación")
st.sidebar.markdown("---")

# Selector de producto
productos_disponibles = sorted(df_inferencia['nombre'].unique())
producto_seleccionado = st.sidebar.selectbox(
    "🏷️ Seleccionar Producto",
    productos_disponibles,
    help="Elige el producto para simular las ventas de noviembre 2025"
)

# Slider de ajuste de descuento
ajuste_descuento = st.sidebar.slider(
    "💰 Ajuste de Descuento (%)",
    min_value=-50,
    max_value=50,
    value=0,
    step=5,
    help="Ajusta el descuento sobre el precio base. Negativo = descuento, Positivo = incremento"
)

# Selector de escenario de competencia
escenario_competencia = st.sidebar.radio(
    "🏪 Escenario de Competencia",
    ["Actual (0%)", "Competencia -5%", "Competencia +5%"],
    help="Simula cambios en los precios de la competencia"
)

st.sidebar.markdown("---")

# Botón de simulación
simular = st.sidebar.button("🚀 Simular Ventas", use_container_width=True)

# ZONA PRINCIPAL - Dashboard
st.title("📊 Dashboard de Simulación de Ventas")
st.markdown(f"### Predicciones para **{producto_seleccionado}** - Noviembre 2025")
st.markdown("---")

if simular:
    with st.spinner("🔄 Procesando predicciones recursivas..."):
        # Filtrar datos para el producto seleccionado
        df_producto = df_inferencia[df_inferencia['nombre'] == producto_seleccionado].copy()
        
        if len(df_producto) == 0:
            st.error("❌ No hay datos disponibles para el producto seleccionado")
            st.stop()
        
        # Actualizar variables de precio según controles
        df_producto = actualizar_variables_precio(
            df_producto,
            ajuste_descuento,
            escenario_competencia
        )
        
        # Realizar predicciones recursivas
        try:
            df_predicho = predecir_recursivo(modelo, df_producto)
            
            # Calcular KPIs
            unidades_totales = df_predicho['unidades_predichas'].sum()
            ingresos_totales = df_predicho['ingresos_proyectados'].sum()
            precio_promedio = df_predicho['precio_venta'].mean()
            descuento_promedio = df_predicho['descuento_porcentaje'].mean()
            
            # Mostrar KPIs en tarjetas
            st.markdown("### 📈 Indicadores Clave del Mes")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    label="🛒 Unidades Totales",
                    value=f"{int(unidades_totales):,}"
                )
            
            with col2:
                st.metric(
                    label="💶 Ingresos Proyectados",
                    value=f"${ingresos_totales:,.2f}"
                )
            
            with col3:
                st.metric(
                    label="💳 Precio Promedio",
                    value=f"${precio_promedio:.2f}"
                )
            
            with col4:
                st.metric(
                    label="🏷️ Descuento Promedio",
                    value=f"{descuento_promedio:.1f}%"
                )
        except Exception as e:
            st.error(f"❌ Error al calcular predicciones: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
            st.stop()
        
        st.markdown("---")
        
        # Gráfico de predicción diaria
        st.markdown("### 📅 Predicción de Ventas Diarias - Noviembre 2025")
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Configurar estilo de seaborn
        sns.set_style("whitegrid")
        
        # Crear el gráfico de línea
        dias = df_predicho['dia_mes'].values
        ventas = df_predicho['unidades_predichas'].values
        
        # Línea principal de predicción
        sns.lineplot(
            x=dias,
            y=ventas,
            marker='o',
            linewidth=2.5,
            color='#667eea',
            ax=ax
        )
        
        # Identificar Black Friday (día 28)
        black_friday_idx = df_predicho[df_predicho['dia_mes'] == 28].index[0]
        black_friday_ventas = ventas[black_friday_idx]
        
        # Marcar Black Friday con línea vertical
        ax.axvline(x=28, color='red', linestyle='--', linewidth=2, alpha=0.7)
        
        # Punto destacado en Black Friday
        ax.plot(28, black_friday_ventas, 'ro', markersize=12, zorder=5)
        
        # Anotación para Black Friday
        ax.annotate(
            '🛍️ BLACK FRIDAY',
            xy=(28, black_friday_ventas),
            xytext=(25, black_friday_ventas * 1.15),
            fontsize=12,
            fontweight='bold',
            color='red',
            arrowprops=dict(arrowstyle='->', color='red', lw=2)
        )
        
        # Configurar ejes y título
        ax.set_xlabel('Día del Mes', fontsize=12, fontweight='bold')
        ax.set_ylabel('Unidades Vendidas', fontsize=12, fontweight='bold')
        ax.set_title('Evolución Diaria de Ventas Predichas', fontsize=14, fontweight='bold', pad=20)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 31)
        
        # Mejorar el formato de los números en el eje Y
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x):,}'))
        
        st.pyplot(fig)
        plt.close()
        
        st.markdown("---")
        
        # Tabla detallada
        st.markdown("### 📋 Detalle Diario de Predicciones")
        
        # Preparar tabla para mostrar
        tabla_display = df_predicho[[
            'fecha', 'nombre_dia', 'precio_venta', 'precio_competencia',
            'descuento_porcentaje', 'unidades_predichas', 'ingresos_proyectados'
        ]].copy()
        
        # Formatear columnas
        tabla_display['fecha'] = tabla_display['fecha'].dt.strftime('%d/%m/%Y')
        tabla_display['precio_venta'] = tabla_display['precio_venta'].apply(lambda x: f"${x:.2f}")
        tabla_display['precio_competencia'] = tabla_display['precio_competencia'].apply(lambda x: f"${x:.2f}")
        tabla_display['descuento_porcentaje'] = tabla_display['descuento_porcentaje'].apply(lambda x: f"{x:.1f}%")
        tabla_display['unidades_predichas'] = tabla_display['unidades_predichas'].apply(lambda x: f"{int(x):,}")
        tabla_display['ingresos_proyectados'] = tabla_display['ingresos_proyectados'].apply(lambda x: f"${x:,.2f}")
        
        # Renombrar columnas para mejor presentación
        tabla_display.columns = [
            'Fecha', 'Día', 'Precio Venta', 'Precio Competencia',
            'Descuento %', 'Unidades', 'Ingresos'
        ]
        
        # Destacar Black Friday
        def highlight_black_friday(row):
            if '28/11/2025' in row['Fecha']:
                return ['background-color: #ffcccc; font-weight: bold'] * len(row)
            return [''] * len(row)
        
        tabla_styled = tabla_display.style.apply(highlight_black_friday, axis=1)
        
        st.dataframe(tabla_styled, use_container_width=True, height=400)
        
        # Añadir nota sobre Black Friday
        st.info("🛍️ **Black Friday** (28 de noviembre) está destacado en rojo en la tabla")
        
        st.markdown("---")
        
        # Comparativa de escenarios
        st.markdown("### 🔄 Comparativa de Escenarios de Competencia")
        st.markdown("*Manteniendo el ajuste de descuento seleccionado y variando solo la competencia*")
        
        try:
            with st.spinner("📊 Calculando escenarios alternativos..."):
                # Filtrar datos base del producto (sin modificar)
                df_producto_base = df_inferencia[df_inferencia['nombre'] == producto_seleccionado].copy()
                
                # Comparar los 3 escenarios
                resultados_escenarios = comparar_escenarios(modelo, df_producto_base, ajuste_descuento)
            
            # Mostrar resultados en tarjetas
            col1, col2, col3 = st.columns(3)
            
            escenarios_info = [
                ("Actual (0%)", "⚖️", col1),
                ("Competencia -5%", "📉", col2),
                ("Competencia +5%", "📈", col3)
            ]
            
            for escenario, emoji, col in escenarios_info:
                with col:
                    st.markdown(f"#### {emoji} {escenario}")
                    unidades = resultados_escenarios[escenario]['unidades_totales']
                    ingresos = resultados_escenarios[escenario]['ingresos_totales']
                    
                    st.metric(
                        label="Unidades Totales",
                        value=f"{int(unidades):,}"
                    )
                    st.metric(
                        label="Ingresos Totales",
                        value=f"${ingresos:,.2f}"
                    )
        except Exception as e:
            st.error(f"❌ Error al comparar escenarios: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
        
        st.markdown("---")
        st.success("✅ Simulación completada exitosamente")

else:
    # Mensaje inicial cuando no se ha simulado
    st.info("👈 Configura los parámetros en el panel lateral y presiona **'Simular Ventas'** para ver las predicciones")
    
    # Mostrar información del producto seleccionado
    df_info = df_inferencia[df_inferencia['nombre'] == producto_seleccionado].iloc[0]
    
    st.markdown("### 📦 Información del Producto Seleccionado")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Categoría", df_info['categoria'])
    with col2:
        st.metric("Subcategoría", df_info['subcategoria'])
    with col3:
        st.metric("Precio Base", f"${df_info['precio_base']:.2f}")
    
    if df_info['es_estrella']:
        st.markdown("⭐ **Este es un producto estrella**")