import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Configuración de la página
st.set_page_config(
    page_title="Predicción de Aprobación de Curso",
    page_icon="🎓",
    layout="centered"
)

# Título y descripción
st.title("🎓 Predicción de Aprobación de Curso (2019)")
st.markdown("""
Esta aplicación utiliza el modelo de Red Neuronal (MLP) optimizado para predecir si un estudiante 
aprobará el curso basándose en su estilo de aprendizaje (**Felder**) y su nota en el **Examen de Admisión**.
""")

# Cargar los componentes del pipeline de manera segura
@st.cache_resource
def load_assets():
    ohe = joblib.load('ohe_encoder.joblib')
    imputer = joblib.load('knn_imputer.joblib')
    scaler = joblib.load('standard_scaler.joblib')
    model = joblib.load('best_mlp_model.joblib')
    return ohe, imputer, scaler, model

try:
    ohe_raw, imputer, scaler, best_mlp = load_assets()
    st.success("¡Modelos y componentes cargados con éxito!")
except Exception as e:
    st.error(f"Error al cargar los archivos .joblib. Asegúrate de haber ejecutado todos los pasos previos de entrenamiento. Detalle: {e}")
    st.stop()

# Formulario de entrada de datos
st.header("Datos del Estudiante")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        # Opciones basadas en las clases de entrenamiento
        felder_option = st.selectbox(
            "Estilo de Aprendizaje (Felder):",
            options=['activo', 'equilibrio', 'intuitivo', 'secuencial', 'sensorial', 'verbal', 'visual']
        )
        
    with col2:
        # Examen de admisión (con opción de dejarlo vacío para simular dato faltante)
        know_score = st.checkbox("¿Conoce la nota del Examen de Admisión?", value=True)
        if know_score:
            examen_score = st.number_input(
                "Nota Examen de Admisión (3.0 - 5.0):",
                min_value=3.0,
                max_value=5.0,
                value=4.0,
                step=0.1
            )
        else:
            examen_score = np.nan
            st.info("Se utilizará el imputador KNN para estimar este valor.")
            
    submit_button = st.form_submit_button(label="Realizar Predicción")

if submit_button:
    # 1. Crear DataFrame con la estructura original
    input_df = pd.DataFrame({
        'Felder': [felder_option],
        'Examen_admisión': [examen_score]
    })
    
    # 2. Imputación si es necesario
    # El imputador KNN fue entrenado únicamente sobre la columna 'Examen_admisión'
    input_imputed = input_df.copy()
    input_imputed[['Examen_admisión']] = imputer.transform(input_df[['Examen_admisión']])
    
    # Guardamos el valor imputado por si queremos mostrarlo
    valor_final_examen = input_imputed.loc[0, 'Examen_admisión']
    
    # 3. Escalado
    input_imputed['Examen_admisión'] = scaler.transform(input_imputed[['Examen_admisión']])
    
    # 4. Codificación One-Hot para Felder
    encoded_features = ohe_raw.transform(input_df[['Felder']])
    felder_cols = ohe_raw.get_feature_names_out(['Felder'])
    encoded_df = pd.DataFrame(encoded_features, columns=felder_cols, index=input_df.index)
    
    # 5. Combinar características procesadas
    X_processed = pd.concat([input_imputed[['Examen_admisión']], encoded_df], axis=1)
    
    # 6. Predicción
    prediction = best_mlp.predict(X_processed)[0]
    probabilities = best_mlp.predict_proba(X_processed)[0]
    
    # Mostrar resultados
    st.subheader("Resultado del Análisis")
    
    if prediction == 1:
        st.balloons()
        st.success(f"### 🎉 ¡Predicción: EL ESTUDIANTE APROBARÁ! (Probabilidad: {probabilities[1]:.2%})")
    else:
        st.warning(f"### ⚠️ Predicción: EL ESTUDIANTE NO APROBARÁ (Probabilidad de no aprobación: {probabilities[0]:.2%})")
        
    # Detalles técnicos expansibles
    with st.expander("Ver detalles del procesamiento de datos"):
        st.write(f"**Valor real/imputado del Examen de Admisión:** {valor_final_examen:.2f}")
        st.write("**Vector de entrada procesado enviado al modelo MLP:**")
        st.dataframe(X_processed)
