# Clasificación de dibujos con modelos de aprendizaje supervisado

**Trabajo Práctico 02 · Laboratorio de Datos**  
Licenciatura en Ciencia de Datos · Facultad de Ciencias Exactas y Naturales  
Universidad de Buenos Aires · 2026

**Autora:** Sabrina Leonela López  

---

## Descripción del proyecto

Este proyecto aborda el análisis y la clasificación de imágenes del dataset [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset), compuesto por dibujos realizados por usuarios de un juego interactivo de Google.

Las imágenes utilizadas se representan en escala de grises mediante matrices de 28 × 28 píxeles. A partir de estos datos se desarrollan experimentos de análisis exploratorio y aprendizaje supervisado, con el objetivo de identificar patrones visuales y construir modelos capaces de reconocer diferentes categorías de dibujos.

## Objetivos

El proyecto se divide en tres etapas principales:

**1. Análisis exploratorio de datos (EDA)**

- Explorar la distribución y composición del dataset.
- Analizar las características de los píxeles y su relevancia para la clasificación.
- Estudiar las similitudes y diferencias entre las distintas clases.
- Desarrollar visualizaciones para interpretar los patrones presentes en las imágenes.

**2. Clasificación binaria: cuadrados vs. casas**

- Construir un subconjunto con las clases 2 (cuadrado) y 9 (casa).
- Analizar el balance entre ambas categorías.
- Experimentar con distintos criterios de selección de atributos.
- Entrenar clasificadores K-Nearest Neighbors (KNN).
- Comparar diferentes cantidades de atributos y valores del hiperparámetro k.
- Evaluar los modelos mediante validación cruzada, métricas de clasificación y matrices de confusión.

**3. Clasificación multiclase**

- Desarrollar modelos de árboles de decisión para reconocer diez categorías de dibujos.
- Experimentar con diferentes configuraciones de hiperparámetros, incluyendo la profundidad de los árboles.
- Utilizar validación cruzada para comparar modelos.
- Seleccionar y evaluar la configuración final mediante un conjunto independiente (*held-out*).
- Generar predicciones sobre el conjunto de evaluación proporcionado por la cátedra.

## Tecnologías y herramientas

| Tecnología | Aplicación |
|---|---|
| Python | Desarrollo y procesamiento de datos |
| Pandas | Manipulación y análisis de DataFrames |
| NumPy | Operaciones numéricas y matriciales |
| DuckDB | Consultas y transformaciones mediante SQL |
| Matplotlib | Visualización de datos e imágenes |
| Scikit-learn | Implementación, entrenamiento y evaluación de modelos de aprendizaje automático |

**Modelos y técnicas utilizados:**

- K-Nearest Neighbors (KNN).
- Árboles de decisión (*Decision Trees*).
- Validación cruzada estratificada.
- Selección de atributos (*Feature Selection*).
- Matrices de confusión.
- Evaluación de modelos mediante métricas de clasificación.

## Estructura del proyecto

```text
Aprendizaje-supervisado/
│
├── README.md
├── requirements.txt
├── codigo_principal.py
├── Informe.pdf
├── predicciones_accuracy_0.6903.csv
│
└── Archivos/
    ├── imagenes.csv
    ├── clases.csv
    └── evaluacion.csv
```

## Dataset

Se trabaja con tres archivos proporcionados por la cátedra:

- **imagenes.csv:** contiene las imágenes utilizadas para el análisis exploratorio y el entrenamiento de los modelos, representadas mediante atributos de píxeles.
- **clases.csv:** contiene el mapeo entre los identificadores numéricos y los nombres de las categorías.
- **evaluacion.csv:** contiene imágenes nuevas, sin etiquetas conocidas, utilizadas para generar las predicciones finales.

Las imágenes tienen una resolución de 28 × 28 píxeles, representadas mediante 784 atributos.

Dataset original: [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset).

## Instalación y ejecución

### 1. Clonar el repositorio

```bash
git clone https://gitlab.com/sabrinalopez/tp02-grupo_sjm.git
```

### 2. Instalar las dependencias

Se recomienda utilizar un entorno virtual de Python.

```bash
pip install -r requirements.txt
```

### 3. Verificar los datos

Verificar que los archivos CSV y la carpeta 'Archivos' se encuentren en las ubicaciones correspondientes dentro del proyecto.

### 4. Ejecutar el proyecto

Abrir el archivo principal `codigo_principal.py` desde Spyder o un entorno compatible con Python y ejecutar el código.

El script está organizado en secciones para facilitar su ejecución y exploración.

## Archivos generados

Al ejecutar el código principal, se entrena el modelo de clasificación multiclase seleccionado y se generan predicciones sobre el conjunto de evaluación proporcionado por la cátedra.

Como resultado, se crea automáticamente un archivo CSV con el nombre `predicciones_accuracy_0.6903.csv`, que contiene dos columnas:

- `id`: identificador de cada imagen del conjunto de evaluación.
- `label`: clase predicha por el modelo.

El archivo se guarda en el directorio de trabajo desde el cual se ejecuta el script.

## Resultados y evaluación

El proyecto permite obtener:

- Estadísticas descriptivas y visualizaciones exploratorias de las imágenes.
- Comparaciones entre distintos criterios de selección de atributos para la clasificación binaria.
- Evaluaciones de modelos KNN con diferentes valores de k.
- Matrices de confusión para analizar los aciertos y errores de clasificación.
- Comparaciones de árboles de decisión con distintas configuraciones de hiperparámetros.
- Evaluación del modelo multiclase seleccionado sobre el conjunto *held-out*.
- Un archivo CSV con las predicciones del conjunto de evaluación de la cátedra.

Las evaluaciones se realizan mediante métricas de clasificación y procedimientos de validación cruzada, con el objetivo de comparar modelos y estimar su capacidad de generalización.

## Reproducibilidad

Se utiliza una semilla fija (`SEMILLA = 7`) para controlar los procesos aleatorios y favorecer la reproducibilidad de los experimentos.

Las particiones de datos, los procedimientos de validación y las configuraciones experimentales se encuentran documentados en el código fuente.

## Bibliografía y referencias

1. Müller, A. C., y Guido, S. (2016). *Introduction to Machine Learning with Python: A Guide for Data Scientists*.

2. Ha, D., y Eck, D. (2017). "A Neural Representation of Sketch Drawings". *arXiv preprint arXiv:1704.03477*.

3. GitHub Docs. *Acerca de los archivos README*. [En línea]. Disponible en: [https://docs.github.com/es/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes](https://docs.github.com/es/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes).

4. Google Creative Lab. (2017). *The Quick, Draw! Dataset*. GitHub. [En línea]. Disponible en: [https://github.com/googlecreativelab/quickdraw-dataset](https://github.com/googlecreativelab/quickdraw-dataset).

---

**Universidad de Buenos Aires · Facultad de Ciencias Exactas y Naturales**  
Licenciatura en Ciencia de Datos · Laboratorio de Datos
