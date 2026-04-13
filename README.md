# Análisis de Patrones de Criminalidad en Chicago
**Curso:** Machine Learning Avanzado — Universidad El Bosque  
**Autor:** David Santiago Rodriguez Prieto  
**Período:** 2026-1

---

## Descripción del proyecto

Este proyecto aplica técnicas de aprendizaje no supervisado
para identificar patrones y agrupaciones en los datos históricos
de criminalidad de la ciudad de Chicago. A partir de registros
del Chicago Crime Dataset (2001–presente),
se construye una matriz de características por distrito policial
y se aplican algoritmos de clustering (K-Means)
para descubrir zonas con comportamientos similares de criminalidad
sin definir previamente una variable objetivo.

---

## Estructura del repositorio

```
chicago-crime-clustering/
│
├── data/
│   ├── raw/                        # Datos originales sin modificar
│       └── chicago_crimes.csv      # Dataset descargado de Chicago Data Portal

├── notebooks/
│   ├── 01_eda_chicago_crimes.ipynb       # Exploración y limpieza de datos
│   ├── 02_features_pca_clustering_v2.ipynb      # Construcción de variables y escalado # K-Means, DBSCAN y evaluación
│                  
│ 
├── requirements.txt
└── README.md
```

> **Nota:** La carpeta `data/raw/` no se sube al repositorio por el tamaño del archivo. 

---

## Fuente de datos

**Chicago Crime Dataset (2001 to Present)**  
Portal de datos abiertos de la ciudad de Chicago.  
URL: [https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2](https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2)

---


## Pipeline del proyecto

```
Chicago Crime Dataset
        │
        ▼
01_eda_chicago_crimes.ipynb
  - Limpieza de datos
  - Análisis exploratorio
  - Variables temporales
        │
        ▼
02_features_pca_clustering_v2.ipynb
 - Seleccion de Variables y Esacaldo
 -PCA
 -Kmeans


```

---

## Resultados preliminares

Los notebooks generan automáticamente las figuras en `reports/figuras/`. Los resultados incluyen:

- Distribución espacial y temporal de la criminalidad en Chicago (2018–2026)
- Perfil característico de cada cluster

---

## Conexión con los temas del curso

| Tema | Integración |
|------|-------------|
| Selección de modelos | Elección de k via Silhouette Score y método del codo |
| Riesgo empírico | La inercia WCSS es el riesgo empírico del clustering |
| Complejidad del modelo | k mayor = modelo más complejo; el codo balancea ambos |
| Optimización / EM | K-Means es un caso especial del algoritmo EM |
| Reducción de dimensionalidad | PCA para visualización y análisis de estructura |

---

## Autor

**David Santiago Rodriguez Prieto**  
Universidad El Bosque — Ciencia de Datos  
Curso: Machine Learning Avanzado, 2026-1
