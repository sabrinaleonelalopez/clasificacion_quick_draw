# -*- coding: utf-8 -*-
"""
Laboratorio de Datos - UBA (2do Cuatrimestre 2026)
Trabajo Práctico 02: Clasificación de dibujos mediante aprendizaje automático

Autor: Sabrina Leonela Lopez

Descripción: Código principal para el análisis exploratorio, entrenamiento
de modelos de clasificación (KNN y Árboles de Decisión) y generación de 
predicciones.
"""
# Importación de bibliotecas

import duckdb as dd
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (StratifiedKFold, cross_val_predict)
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay)

#%%
# Fijamos una semilla para los modelos predictivos
SEMILLA = 7

# Importación de archivos
evaluacion = "Archivos/evaluacion.csv"
clases = "Archivos/clases.csv" 
imagenes = "Archivos/imagenes.csv"

# Armamos dataframes con los csv 'imagenes', 'clases' y 'evaluacion'.
# No es necesario limpiar nada. 

evaluacion = pd.read_csv(evaluacion)
clases = pd.read_csv(clases)
imagenes = pd.read_csv(imagenes)

#%%===========================================================================
# ANALISIS EXPLORATORIO DE LOS DATOS
#=============================================================================
# Separamos el dataframe "imagenes" en dos partes para que queden por un lado los atributos (pixeles)
# y por el otro las clases (qué dibujo representan).

X = imagenes.drop(columns=['label']) # 784 píxeles.
y = imagenes['label']                # Clases del 0 al 9.

# Cantidad de dibujos y atributos.
print("Cantidad de dibujos:", len(imagenes))
print("Cantidad de columnas:", imagenes.shape[1])
print("Cantidad de pixeles por dibujo:", X.shape[1])
print("Valor máximo que puede tomar un píxel:", X.max().max())
print("Valor mínimo que puede tomar un píxel:", X.min().min())

# Tipos de datos.
print("\nTipos de datos:")
print(imagenes.dtypes.value_counts())

# Cantidad de dibujos por clase.

print("\nCantidad de dibujos por clase:")
print(y.value_counts().sort_index())

# Porcentaje de dibujos por clase.
print("\nPorcentaje por clase:")
print((y.value_counts(normalize=True).sort_index() * 100).round(2))
print(imagenes["label"].value_counts().sort_index())

# Devuelve la cantidad que hay por cada clase, están todas las clases.
# label
# 0    3040
# 1    2915
# 2    3085
# 3    2960
# 4    3010
# 5    2870
# 6    3120
# 7    2990
# 8    3065
# 9    2945


#%% Gráfico del promedio de los píxeles.
# Queremos ver en qué pixeles se concentran los datos.

promedio_trazo_por_pixel = (X > 0).mean().values.reshape(28, 28)

plt.figure(figsize=(6, 5))
plt.imshow(promedio_trazo_por_pixel, cmap='hot')
plt.colorbar(label='Promedio de trazo')
plt.title('Promedio de trazo por píxel')
plt.axis('off')
plt.show()

#%% Gráfico de la varianza de los píxeles.

varianza = X.var(axis=0).to_numpy().reshape(28, 28)

plt.figure(figsize=(6, 5))
plt.imshow(varianza, cmap='hot')
plt.colorbar(label='Varianza de la intensidad del trazo')
plt.title('Varianza de la intensidad del trazo')
plt.axis('off')
plt.show()

#%% Algunos dibujos de cada clase.

dibujos_de_cada_clase = [13, 3, 6, 12, 8, 23, 2, 0, 16, 7]

fig, ejes = plt.subplots(2, 5, figsize=(12, 6))

for i, d in enumerate(dibujos_de_cada_clase):
    img = np.array(X.iloc[d]).reshape((28, 28))

    fila = i // 5
    columna = i % 5

    ejes[fila, columna].imshow(img, cmap='gray')
    ejes[fila, columna].set_title(clases.loc[y.iloc[d], "nombre"])
    ejes[fila, columna].axis('off')

plt.suptitle('Ejemplos de dibujos de cada clase')
plt.tight_layout()
plt.show()

#%% Gráfico del promedio de todos los dibujos por cada clase.

def dibujar(imagen, clase):
    plt.figure(figsize=(4, 4))
    imagen = np.array(imagen).reshape((28, 28)) 
    plt.imshow(imagen, cmap='gray')
    plt.title(f'Imagen promedio de la clase {clases.iloc[clase]["nombre"]}') #{clases.iloc[clase]["nombre"]} selecciona la clase en la que estoy desde el df 'clases' y me devuelve el nombre. 
    plt.axis('off')
    plt.show()
    
for clase in range(10): # Hay 10 clases.
    imagen_clase = X.loc[y == clase]
    promedio = imagen_clase.mean(axis=0) # axis=0 opera por cada columna, es decir, saca el promedio de cada pixel.
    
    df_promedio = pd.DataFrame(promedio)
    dibujar(df_promedio, clase)
    
#%% Genera todas las imagenes del modulo anterior pero las une en una sola imagen.

fig, ejes = plt.subplots(2, 5, figsize=(15, 7))

for clase in range(10):

    imagen_clase = X.loc[y == clase]

    promedio = imagen_clase.mean(axis=0)

    imagen = np.array(promedio).reshape((28, 28))

    fila = clase // 5
    columna = clase % 5

    ejes[fila, columna].imshow(imagen, cmap='gray')
    ejes[fila, columna].set_title(clases.iloc[clase]['nombre'])
    ejes[fila, columna].axis('off')

plt.suptitle('Imágenes promedio por clase', fontsize=16)
plt.tight_layout()

#%% Un dibujo de la clase "casa".

fig, eje = plt.subplots(figsize=(3, 3))

img = np.array(X.iloc[104]).reshape((28, 28))
eje.imshow(img, cmap='gray')
eje.axis('off')

plt.title('Ejemplo de dibujo de la clase casa')
plt.show()

#%% Un dibujo de la clase "cuadrado".

fig, eje = plt.subplots(figsize=(3, 3))

img = np.array(X.iloc[22]).reshape((28, 28))
eje.imshow(img, cmap='gray')
eje.axis('off')

plt.title('Ejemplo de dibujo de la clase cuadrado')
plt.show()
    
#%% Un dibujo de la clase "triángulo".

fig, eje = plt.subplots(figsize=(3, 3))

img = np.array(X.iloc[1]).reshape((28, 28))
eje.imshow(img, cmap='gray')
eje.axis('off')

plt.title('Ejemplo de dibujo de la clase triángulo')
plt.show()

#%% Un dibujo de la clase "estrella".

fig, eje = plt.subplots(figsize=(3, 3))

img = np.array(X.iloc[2]).reshape((28, 28))
eje.imshow(img, cmap='gray')
eje.axis('off')

plt.title('Ejemplo de dibujo de la clase estrella')
plt.show()

#%% Algunos dibujos de la clase "pez".

dibujos_de_peces = [5, 10, 12, 97, 109]

fig, ejes = plt.subplots(1, 5, figsize=(12, 3))

for i, d in enumerate(dibujos_de_peces):
    img = np.array(X.iloc[d]).reshape((28, 28))

    ejes[i].imshow(img, cmap='gray')
    ejes[i].axis('off')

plt.suptitle('Ejemplos de dibujos de la clase pez')
plt.tight_layout()
plt.show()

#%%===========================================================================
# CLASIFICACIÓN BINARIA
#=============================================================================
# Armamos un dataframe solo con las clases de casa y cuadrado, y obtenemos la cantidad de imágenes clasificadas 
# como cuadrados y la cantidad de imágenes clasificadas como casas.

casa_cuadrado = imagenes[(imagenes['label'] == 2) | (imagenes['label'] == 9)].copy()
    
print("Cantidad de cuadrados:", (imagenes['label']==2).sum()) # Devuelve 3085
print("Cantidad de casas:", (imagenes['label']==9).sum()) # Devuelve 2945

#%% Hacemos la separacion entre desarrollo/entrenamiento (dev) y held-out/test.
# Dejamos el 10% para el held-out, uso la semilla (=7) y mantengo el balance entre las clases con stratify.

df_dev_binario, df_heldout_binario = train_test_split(casa_cuadrado,
                                                      test_size=0.10,    
                                                      random_state=SEMILLA,              
                                                      stratify=casa_cuadrado['label'])    

# Separamos en X e Y el conjunto desarrollo.
X_casa_cuadrado_dev = df_dev_binario.drop(columns=['label'])
y_casa_cuadrado_dev = df_dev_binario['label']

# Separamos en X e Y el conjunto held-out.
X_casa_cuadrado_heldout = df_heldout_binario.drop(columns=['label'])
y_casa_cuadrado_heldout = df_heldout_binario['label']

# Verificacion opcional para chequear el balance en ambos conjuntos.
print(f"Muestras en Desarrollo (Dev): {len(df_dev_binario)}")
print(df_dev_binario['label'].value_counts())

print(f"\nMuestras en Held-out: {len(df_heldout_binario)}")
print(df_heldout_binario['label'].value_counts())

#%% Primer criterio: Teniendo en cuenta los promedios.
    
# Buscamos los conjuntos de atributos con mayor diferencia de promedio entre una clase y la otra en toda la imagen. 
# Calculamos el promedio de intensidad para cada píxel según la clase.

promedios = X_casa_cuadrado_dev.groupby(y_casa_cuadrado_dev).mean()

# Armamos un nuevo dataframe con los respectivos promedios y la diferencia absoluta.
df_promedios = pd.DataFrame({'Promedios_cuadrado': promedios.loc[2],
                             'Promedios_casa': promedios.loc[9],
                             'Diferencia': (promedios.loc[2] - promedios.loc[9]).abs()})

# Lo ordenamos de mayor a menor diferencia.
df_promedios = df_promedios.sort_values(by='Diferencia', ascending=False)

promedios_top3 = df_promedios.head(3).index.tolist()
promedios_top4 = df_promedios.head(4).index.tolist()
promedios_top5 = df_promedios.head(5).index.tolist()

print("Top 3 píxeles con mayor diferencia de promedio:", promedios_top3)
print("Top 4 píxeles con mayor diferencia de promedio:", promedios_top4)
print("Top 5 píxeles con mayor diferencia de promedio:", promedios_top5)

#%% Segundo criterio: Teniendo en cuenta las varianzas.

# Buscamos los conjuntos de atributos con mayor diferencia de varianza entre una clase y la otra en toda la imagen. 
# Calculamos la varianza de intensidad para cada píxel según la clase.
varianzas = X_casa_cuadrado_dev.groupby(y_casa_cuadrado_dev).var()

# Armamos un nuevo dataframe con las respectivas varianzas y la diferencia absoluta.
df_varianzas = pd.DataFrame({'Varianza_cuadrado': varianzas.loc[2],
                             'Varianza_casa': varianzas.loc[9],
                             'Diferencia': (varianzas.loc[2] - varianzas.loc[9]).abs()})

# Lo ordenamos de mayor a menor diferencia.
df_varianzas = df_varianzas.sort_values(by='Diferencia', ascending=False)

varianza_top3 = df_varianzas.head(3).index.tolist()
varianza_top4 = df_varianzas.head(4).index.tolist()
varianza_top5 = df_varianzas.head(5).index.tolist()

print("Top 3 píxeles con mayor diferencia de varianza:", varianza_top3)
print("Top 4 píxeles con mayor diferencia de varianza:", varianza_top4)
print("Top 5 píxeles con mayor diferencia de varianza:", varianza_top5)


#%% Tercer criterio: A ojo.

# Agarramos tres píxeles cerca del borde inferior (fila 26) porque notamos que los cuadrados suelen estar flotando mientras que 
# las casas suelen estar apoyadas sobre el borde inferior. 

# Tomamos pixeles 733,734,735. 

pixeles_inferiores= ['pixel733', 'pixel734', 'pixel735']

#%% Elección de atributos y experimentación

# Planteamos el cross-validation con 5 folds, así entrenamos con 4 folds(80%) y evaluamos con 1 fold(20%) en cada iteración.
cv_estratificado = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

# Probamos primero con k fijo = 5 y variando conjuntos de atributos.
# Usamos cross_validate y mean() para obtener los promedios de train y test.
# Probamos con 7 conjuntos de atributos distintos.
 
knn = KNeighborsClassifier(n_neighbors=5)

atributos_diccionario = {
    "Varianza Top 3": varianza_top3,
    "Varianza Top 4": varianza_top4,
    "Varianza Top 5": varianza_top5,
    "Promedios Top 3": promedios_top3,
    "Promedios Top 4": promedios_top4,
    "Promedios Top 5": promedios_top5,
    "Píxeles Inferiores": pixeles_inferiores}

resultados_atributos = []
 
for nombre, conjunto in atributos_diccionario.items():

    # Obtenemos las predicciones para la matriz de confusión.
    predicciones = cross_val_predict(knn,
                                     X_casa_cuadrado_dev[conjunto],
                                     y_casa_cuadrado_dev,
                                     cv=cv_estratificado)

    # Obtenemos los valores de Train y Test.
    respuesta = cross_validate(knn,
                               X_casa_cuadrado_dev[conjunto],
                               y_casa_cuadrado_dev,
                               cv=cv_estratificado,
                               scoring='accuracy',
                               return_train_score=True)

    train = respuesta['train_score'].mean()
    test = respuesta['test_score'].mean()

    resultados_atributos.append({
        'Conjunto de atributos': nombre,
        'Cantidad de atributos': len(conjunto),
        'Train': train,
        'Test': test,
        'Diferencia': train - test})

    # Matriz de confusión.
    matriz = confusion_matrix(y_casa_cuadrado_dev, predicciones)

    fig, ax = plt.subplots(figsize=(4, 4))

    grafico = ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=['Cuadrado', 'Casa'])

    grafico.plot(cmap='RdPu', ax=ax, colorbar=False)
    plt.xlabel('Predicciones')
    plt.ylabel('Clases reales')
    plt.title(f"Matriz de Confusión - {nombre}")
    plt.show()

df_tabla_train_test = pd.DataFrame(resultados_atributos)
    
#%% Probamos con distintos valores de k y con los tres conjuntos de atributos que mejor nos habian dado antes.

resultados_train_test = []

for k in [1, 3, 5, 7, 11, 15, 21]:
    knn = KNeighborsClassifier(n_neighbors=k)
    
    # Varianza Top 5
    res_var5 = cross_validate(knn, X_casa_cuadrado_dev[varianza_top5], y_casa_cuadrado_dev, cv=cv_estratificado, scoring='accuracy', return_train_score=True)
    
    # Promedios Top 5
    res_prom5 = cross_validate(knn, X_casa_cuadrado_dev[promedios_top5], y_casa_cuadrado_dev, cv=cv_estratificado, scoring='accuracy', return_train_score=True)
    
    # Varianza Top 4
    res_var4 = cross_validate(knn, X_casa_cuadrado_dev[varianza_top4], y_casa_cuadrado_dev, cv=cv_estratificado, scoring='accuracy', return_train_score=True)


    # Obtenemos las predicciones de cada uno de los conjuntos de atributos.
    # Predicción Varianza Top 5
    pred_var5 = cross_val_predict(knn, X_casa_cuadrado_dev[varianza_top5], y_casa_cuadrado_dev, cv=cv_estratificado)
    
    # Predicción Promedios Top 5
    pred_prom5 = cross_val_predict(knn, X_casa_cuadrado_dev[promedios_top5], y_casa_cuadrado_dev, cv=cv_estratificado)
    
    # Predicción Varianza Top 4
    pred_var4 = cross_val_predict(knn, X_casa_cuadrado_dev[varianza_top4], y_casa_cuadrado_dev, cv=cv_estratificado)
    
    predicciones = [('Varianza Top 5', pred_var5),
                    ('Promedios Top 5', pred_prom5),
                    ('Varianza Top 4', pred_var4)]
    
    for conjunto, prediccion in predicciones:
            matriz = confusion_matrix(y_casa_cuadrado_dev, prediccion)
            grafico = ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=['Cuadrado', 'Casa'])            
            fig, ax = plt.subplots(figsize=(11, 5))
            grafico.plot(cmap='RdPu', ax=ax)
            plt.xlabel('Predicciones')
            plt.ylabel('Clases reales')
            plt.title(f"KNN (k={k}) - {conjunto}")
            plt.tight_layout()
            plt.show()

# Guardamos cada resultado en la lista con un diccionario para poder armar el dataframe.

    resultados_train_test.append({
        'k': k,
        'Conjunto': 'Varianza Top 5',
        'Train': res_var5['train_score'].mean(),
        'Test': res_var5['test_score'].mean()})
    
    resultados_train_test.append({
        'k': k,
        'Conjunto': 'Promedios Top 5',
        'Train': res_prom5['train_score'].mean(),
        'Test': res_prom5['test_score'].mean()})
    
    resultados_train_test.append({
        'k': k,
        'Conjunto': 'Varianza Top 4',
        'Train': res_var4['train_score'].mean(),
        'Test': res_var4['test_score'].mean()})

# Creamos un dataframe con los resultados.
df_resultados_binarios = pd.DataFrame(resultados_train_test)
print(df_resultados_binarios)


#%% Entrenamos al modelo de knn con los hiperparámetros que mejor resultado nos dieron.

knn_final = KNeighborsClassifier(n_neighbors=15)

# Entrenamos nuestro modelo con el total del conjunto desarrollo. 
knn_final.fit(X_casa_cuadrado_dev[varianza_top5], y_casa_cuadrado_dev)

# Generamos las predicciones para los datos del held-out
predicciones = knn_final.predict(X_casa_cuadrado_heldout[varianza_top5])

# Calculamos el accuracy
accuracy_heldout = accuracy_score(y_casa_cuadrado_heldout, predicciones)

print("Accuracy final del conjunto held-out: {:.4f}".format(accuracy_heldout))

# Hacemos la matriz de confusión del held-out
matriz_confusion_heldout = confusion_matrix(y_casa_cuadrado_heldout, predicciones)

# Graficamos la matriz de confusión del held-out

grafico_matriz_confusion= ConfusionMatrixDisplay(confusion_matrix = matriz_confusion_heldout,
                                                 display_labels = ['Cuadrado','Casa'])
grafico_matriz_confusion.plot(cmap= 'Blues', colorbar = False)
plt.xlabel('Predicciones')
plt.ylabel('Clases reales')
plt.title("Matriz de confusión del held-out")
plt.show()

#%%===========================================================================
# CLASIFICACIÓN MULTICLASE
#=============================================================================
# Hacemos la separacion entre desarrollo/entrenamiento (dev) y held-out/test.
# Dejamos el 10% para el held-out, usamos nuestra semilla (=7) y mantenemos el balance entre las clases con stratify.

df_dev_multiclase, df_heldout_multiclase = train_test_split(imagenes,
                                                            test_size=0.10,    
                                                            random_state=SEMILLA,              
                                                            stratify=imagenes['label'])



# Separamos en X e Y el conjunto desarrollo.
X_imagenes_dev = df_dev_multiclase.drop(columns=['label'])
y_imagenes_dev = df_dev_multiclase['label']

# Separamos en X e Y al conjunto held-out.
X_imagenes_heldout = df_heldout_multiclase.drop(columns=['label'])
y_imagenes_heldout = df_heldout_multiclase['label']

# Verification opcional para chequear el balance en ambos lados
print(f"Muestras en Desarrollo (Dev): {len(df_dev_multiclase)}")
print(df_dev_multiclase['label'].value_counts())

print(f"\nMuestras en Held-out: {len(df_heldout_multiclase)}")
print(df_heldout_multiclase['label'].value_counts())

#%% Planteamos el cross-validation con 5 folds, así entrenamos con 4 folds(80%) y evaluamos con 1 fold(20%) en cada iteración.

cv_arbol = StratifiedKFold(n_splits=5,
                           shuffle=True,
                           random_state=SEMILLA)

#Armamos el cuadro de referencias con el dataframe "clases".
leyenda = []
for index, fila in clases.iterrows():
    leyenda.append(f"{fila['label']} = {fila['nombre']}")
referencias = "Referencias:\n\n" + "\n".join(leyenda)

# Armo nueva lista.
lista_resultados_gini = []

for profundidad in range(1, 11): # En este ciclo experimentamos con criterio "gini".
    
    # Creamos el árbol.
    arbol_gini = DecisionTreeClassifier(max_depth=profundidad, random_state = SEMILLA, criterion='gini')
    
    # Obtenemos las predicciones para la matriz de confusión.
    predicciones_gini = cross_val_predict(arbol_gini, X_imagenes_dev, y_imagenes_dev, cv=cv_arbol)
    
    # Hacemos validación cruzada.
    respuesta_gini = cross_validate(arbol_gini, X_imagenes_dev, y_imagenes_dev, cv=cv_arbol, scoring='accuracy', return_train_score=True)
    
    # Calculamos los promedios de cada uno.
    promedio_train = respuesta_gini['train_score'].mean()
    promedio_test = respuesta_gini['test_score'].mean()
    
    # Guardamos la información en un diccionario y lo agregamos a la lista.
    lista_resultados_gini.append({
        'profundidad': profundidad,
        'Train': promedio_train,
        'Test': promedio_test
    })
    
    # Graficamos la matriz de confusión de cada árbol.
    matriz = confusion_matrix(y_imagenes_dev, predicciones_gini)
    grafico = ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=clases['label'].values)
    fig, ax = plt.subplots(figsize=(11, 5))
    grafico.plot(cmap='RdPu', ax=ax)
    plt.xlabel('Predicciones')
    plt.ylabel('Clases reales')
    plt.title(f"Matriz de Confusión - Profundidad {profundidad}")
    plt.figtext(0.93, 0.5, referencias, fontsize=9, verticalalignment='center',
                  bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray'))
    plt.tight_layout()
    plt.show()
 
# Convertimos la lista en un dataframe.
df_resultados_gini = pd.DataFrame(lista_resultados_gini)
print(df_resultados_gini)

# Comentario: el dataframe tarda aproximadamente 6 minutos en cargarse.

#%% Armo nueva lista.
lista_resultados_entropy = []

for profundidad in range(1, 11): # En este ciclo experimentamos con criterio "entropy".
    
    # Creamos el árbol.
    arbol_entropy = DecisionTreeClassifier(max_depth=profundidad, random_state = SEMILLA, criterion='entropy')
    
    # Obtenemos las predicciones para la matriz de confusión.
    predicciones_entropy = cross_val_predict(arbol_entropy, X_imagenes_dev, y_imagenes_dev, cv=cv_arbol)
    
    # Hacemos validación cruzada.
    respuesta_entropy = cross_validate(arbol_entropy, X_imagenes_dev, y_imagenes_dev, cv=cv_arbol, scoring='accuracy', return_train_score=True)
    
    # Calculamos los promedios de cada uno.
    promedio_train = respuesta_entropy['train_score'].mean()
    promedio_test = respuesta_entropy['test_score'].mean()
    
    # Guardamos la información en un diccionario y lo agregamos a la lista.
    lista_resultados_entropy.append({
        'profundidad': profundidad,
        'Train': promedio_train,
        'Test': promedio_test
    })
    
    # Graficamos la matriz de confusión de cada árbol.
    matriz = confusion_matrix(y_imagenes_dev, predicciones_entropy)
    grafico = ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=clases['label'].values)
    fig, ax = plt.subplots(figsize=(11, 5))
    grafico.plot(cmap='RdPu', ax=ax)
    plt.xlabel('Predicciones')
    plt.ylabel('Clases reales')
    plt.title(f"Matriz de Confusión - Profundidad {profundidad}")
    plt.figtext(0.93, 0.5, referencias, fontsize=9, verticalalignment='center',
                  bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray'))
    plt.tight_layout()
    plt.show()
    
# Convertimos la lista en un dataframe.
df_resultados_entropy = pd.DataFrame(lista_resultados_entropy)
print(df_resultados_entropy)

# Comentario: el dataframe tarda aproximadamente 6 minutos en cargarse.

#%% Uno los dataframes que tienen los resultados de "gini" y "entropy" para comparar los valores por profundidad y
# también vemos las diferencias del train y test para saber si hay overfitting.

arboles = """
    SELECT 
        g.profundidad,
        g.Train AS Train_gini,
        g.Test AS Test_gini,
        e.Train AS Train_entropy,
        e.Test AS Test_entropy, 
    ABS(g.Train-g.Test) AS Diferencia_gini,
    ABS(e.Train-e.Test) AS Diferencia_entropy,
    FROM df_resultados_gini AS g
    INNER JOIN df_resultados_entropy AS e
    ON e.profundidad = g.profundidad
"""


df_arboles = dd.sql(arboles).df()
print(df_arboles)

#%%

arbol_final = DecisionTreeClassifier(max_depth= 6,  
                                     criterion='entropy', 
                                     random_state=SEMILLA )

arbol_final.fit(X_imagenes_dev, y_imagenes_dev)

# Generamos las predicciones sobre el conjunto held-out
predicciones_arbol = arbol_final.predict(X_imagenes_heldout)

# Calculamos el accuracy del held-out
accuracy_heldout_arbol = accuracy_score(y_imagenes_heldout, predicciones_arbol)
print("Accuracy del conjunto held-out: {:.4f}".format(accuracy_heldout_arbol))

# Graficamos la matriz de confusión.
matriz_confusion_arbol = confusion_matrix(y_imagenes_heldout, predicciones_arbol)
grafico_matriz_arbol = ConfusionMatrixDisplay( confusion_matrix=matriz_confusion_arbol, 
                                              display_labels=arbol_final.classes_)
grafico_matriz_arbol.plot(cmap='Blues')
plt.figure(figsize=(11, 5))
plt.title("Matriz de confusión del held-out")
plt.xlabel('Predicciones')
plt.ylabel('Clases reales')

# Armamos el cuadro de referencias con el dataframe "clases".
leyenda = []
for index, fila in clases.iterrows():
    leyenda.append(f"{fila['label']} = {fila['nombre']}")
referencias = "Referencias:\n\n" + "\n".join(leyenda)
plt.figtext(0.95, 0.5, referencias, fontsize=9, verticalalignment='center',
              bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray'))
plt.tight_layout()
plt.show()

#%% Gráfico del árbol

plt.figure(figsize=(25, 12))

plot_tree(
    arbol_final,
    feature_names=X_imagenes_dev.columns,
    class_names=clases['nombre'].tolist(),
    filled=True,
    rounded=True,
    fontsize=7
)

plt.title("Árbol de decisión - Clasificación multiclase")
plt.show()

#%% Otra forma de ver el árbol

r = export_text(
    arbol_final,
    feature_names=list(X_imagenes_dev.columns)
)

print(r)
#%% Hacemos las predicciones sobre el conjunto de evaluación con el modelo ya entrenado.

predicciones_eval = arbol_final.predict(evaluacion.drop(columns=['id']))

# Armamos un dataframe con los ID y las clases predichas.
df_predicciones = pd.DataFrame({
    'id': evaluacion['id'],
    'label': predicciones_eval
})

# Utilizamos el accuracy del held-out como estimación.
accuracy_estimada = accuracy_heldout_arbol

# Generamos el nombre del archivo con cuatro decimales.
nombre_archivo = f"predicciones_accuracy_{accuracy_estimada:.4f}.csv"

# Guardamos las predicciones.
df_predicciones.to_csv(nombre_archivo, index=False)
