"""
main.py
Orquestador del pipeline completo del proyecto.

Uso:
    python main.py

El EDA exploratorio vive en notebooks/01_eda_chicago_crimes.ipynb.
Este script corre el pipeline de producción: carga → features → clustering → figuras.
"""

from src.data_loader import DataLoader
from src.feature_builder import FeatureBuilder
from src.clustering import CrimeClustering
from src.visualizer import Visualizer


# ======================================================================
# Configuración — ajusta estas rutas y parámetros según tu entorno
# ======================================================================

RAW_DATA_PATH  = 'src/notebooks/datosprocesados.csv'
PROCESSED_DIR  = 'data/processed'
FIGURES_DIR    = 'reports/figuras'

YEAR_START     = 2018
YEAR_END       = 2023
N_TOP_CRIMES   = 10       # features de tipo de delito
K_RANGE        = (2, 11)  # rango de búsqueda para k en K-Means
DBSCAN_EPS     = None     # None = estimación automática
DBSCAN_MIN_PTS = 2


# ======================================================================
# Pipeline
# ======================================================================

def main():
    print("=" * 60)
    print("  PROYECTO: Análisis de Patrones de Criminalidad — Chicago")
    print("  Autor   : David Santiago Rodriguez Prieto")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Carga y limpieza de datos
    # ------------------------------------------------------------------
    print("\n[1/4] CARGA Y LIMPIEZA DE DATOS")
    loader = DataLoader(
        raw_path   = RAW_DATA_PATH,
        year_start = YEAR_START,
        year_end   = YEAR_END
    )
    df = loader.load()
    loader.save("src/notebooks/datosprocesados.csv")

    # ------------------------------------------------------------------
    # 2. Construcción de features
    # ------------------------------------------------------------------
    print("\n[2/4] CONSTRUCCIÓN DE FEATURES")
    builder = FeatureBuilder(n_top_crimes=N_TOP_CRIMES)
    feature_matrix        = builder.build(df)
    feature_matrix_scaled = builder.scale()
    pca2_coords           = builder.compute_pca2()
    builder.save(PROCESSED_DIR)

    # ------------------------------------------------------------------
    # 3. Clustering
    # ------------------------------------------------------------------
    print("\n[3/4] CLUSTERING")
    clusterer = CrimeClustering(
        k_range            = K_RANGE,
        dbscan_min_samples = DBSCAN_MIN_PTS,
        random_state       = 42
    )

    # K-Means
    km_metrics = clusterer.fit_kmeans(feature_matrix_scaled)

    # DBSCAN
    clusterer.fit_dbscan(feature_matrix_scaled, eps=DBSCAN_EPS)

    # DataFrame de resultados
    results_df = clusterer.build_results(feature_matrix_scaled, pca2=pca2_coords)
    clusterer.save(PROCESSED_DIR)

    # Perfiles de clusters
    profiles = clusterer.get_cluster_profiles(feature_matrix)

    # ------------------------------------------------------------------
    # 4. Visualizaciones
    # ------------------------------------------------------------------
    print("\n[4/4] GENERANDO FIGURAS")
    viz = Visualizer(out_dir=FIGURES_DIR, dpi=120)

    # Figuras EDA básicas
    viz.plot_crime_types(df)
    viz.plot_heatmap_day_hour(df)
    viz.plot_annual_trend(df)

    # Selección de k
    viz.plot_k_selection(km_metrics, clusterer.k_optimal)

    # Silhouette plot
    viz.plot_silhouette(
        feature_matrix_scaled,
        clusterer.km_labels,
        clusterer.k_optimal
    )

    # PCA 2D — K-Means
    viz.plot_pca2d(
        results_df, 'cluster_kmeans',
        title=f'Clusters K-Means (k={clusterer.k_optimal}) — PCA 2D',
        fname='06_kmeans_pca2d.png'
    )

    # Perfiles de clusters
    viz.plot_cluster_profiles(profiles)

    # K-distancias DBSCAN
    viz.plot_kdist(clusterer.kdist_curve, clusterer.eps_optimal, DBSCAN_MIN_PTS)

    # PCA 2D — DBSCAN
    viz.plot_pca2d(
        results_df, 'cluster_dbscan',
        title=f'Clusters DBSCAN (eps={clusterer.eps_optimal:.3f}) — PCA 2D',
        fname='09b_dbscan_pca2d.png',
        mark_noise=True
    )

    # Comparación lado a lado
    viz.plot_comparison(results_df)

    # ------------------------------------------------------------------
    # Resumen final
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETADO")
    print(f"  Datos procesados en : {PROCESSED_DIR}/")
    print(f"  Figuras en          : {FIGURES_DIR}/")
    print(f"  K-Means k óptimo   : {clusterer.k_optimal}")
    print(f"  DBSCAN eps         : {clusterer.eps_optimal:.4f}")
    print("=" * 60)


if __name__ == '__main__':
    main()
