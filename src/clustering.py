"""
clustering.py
Clase responsable del modelado: K-Means y DBSCAN,
selección de k y evaluación de métricas.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score


class CrimeClustering:
    """
    Aplica K-Means y DBSCAN sobre la matriz escalada de features.

    Conexión con el curso
    ---------------------
    - Selección de modelos : la elección de k usa Silhouette Score y
      el método del codo (equivalente a balancear riesgo empírico y
      complejidad del modelo).
    - Riesgo empírico      : la inercia WCSS es el riesgo empírico del
      clustering; disminuye monotónicamente con k.
    - EM / modelos mezcla  : K-Means es un caso especial de EM sobre una
      mezcla de gaussianas con covarianzas esféricas iguales.

    Parámetros
    ----------
    k_range : tuple
        Rango (min_k, max_k) para la búsqueda del k óptimo.
    dbscan_min_samples : int
        Parámetro min_samples de DBSCAN.
    random_state : int
        Semilla de aleatoriedad para reproducibilidad.
    """

    def __init__(
        self,
        k_range: tuple = (2, 11),
        dbscan_min_samples: int = 2,
        random_state: int = 42
    ):
        self.k_range            = k_range
        self.dbscan_min_samples = dbscan_min_samples
        self.random_state       = random_state

        # Resultados K-Means
        self.km_metrics         = None   # DataFrame con métricas por k
        self.k_optimal          = None
        self.km_model           = None
        self.km_labels          = None
        self.km_silhouette_vals = None

        # Resultados DBSCAN
        self.eps_optimal        = None
        self.db_model           = None
        self.db_labels          = None
        self.kdist_curve        = None   # Para el gráfico de k-distancias

        # DataFrame final con etiquetas
        self.results            = None

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def fit_kmeans(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Evalúa K-Means para cada k en k_range, elige el óptimo
        y ajusta el modelo final.

        Devuelve un DataFrame con las métricas por k.
        """
        print(f"[CrimeClustering] Evaluando K-Means para k={self.k_range[0]}..{self.k_range[1]-1} ...")
        ks, inertias, silhouettes, db_scores = [], [], [], []

        for k in range(self.k_range[0], self.k_range[1]):
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init=20)
            labels = km.fit_predict(X)
            ks.append(k)
            inertias.append(km.inertia_)
            silhouettes.append(silhouette_score(X, labels))
            db_scores.append(davies_bouldin_score(X, labels))

        self.km_metrics = pd.DataFrame({
            'k': ks,
            'inertia': inertias,
            'silhouette': silhouettes,
            'davies_bouldin': db_scores
        })

        # Selección: máximo Silhouette Score
        self.k_optimal = int(
            self.km_metrics.loc[self.km_metrics['silhouette'].idxmax(), 'k']
        )
        print(f"[CrimeClustering] k óptimo (Silhouette): {self.k_optimal}")

        # Ajuste final con más inicializaciones para mayor estabilidad
        self.km_model = KMeans(
            n_clusters=self.k_optimal,
            random_state=self.random_state,
            n_init=50
        )
        self.km_labels = self.km_model.fit_predict(X)
        self.km_silhouette_vals = silhouette_samples(X, self.km_labels)

        self._report_kmeans(X)
        return self.km_metrics

    def fit_dbscan(self, X: pd.DataFrame, eps: float = None) -> np.ndarray:
        """
        Ajusta DBSCAN. Si eps=None, estima el valor óptimo
        usando la curva de k-distancias.

        Devuelve el array de etiquetas (-1 = ruido/outlier).
        """
        X_arr = X.values

        # Calcular curva de k-distancias para estimar eps
        nbrs = NearestNeighbors(n_neighbors=self.dbscan_min_samples).fit(X_arr)
        distances, _ = nbrs.kneighbors(X_arr)
        self.kdist_curve = np.sort(distances[:, -1])[::-1]

        if eps is None:
            # Heurística: percentil 85 de la distribución de k-distancias
            eps = float(np.percentile(self.kdist_curve, 85))
            print(f"[CrimeClustering] eps estimado automáticamente: {eps:.4f}")

        self.eps_optimal = eps
        self.db_model = DBSCAN(
            eps=self.eps_optimal,
            min_samples=self.dbscan_min_samples
        )
        self.db_labels = self.db_model.fit_predict(X_arr)

        self._report_dbscan(X_arr)
        return self.db_labels

    def build_results(self, X: pd.DataFrame, pca2: pd.DataFrame = None) -> pd.DataFrame:
        """
        Construye el DataFrame final con las etiquetas de ambos métodos.
        Opcionalmente incluye las coordenadas PCA 2D.
        """
        if self.km_labels is None or self.db_labels is None:
            raise RuntimeError("Ejecuta fit_kmeans() y fit_dbscan() primero.")

        self.results = X.copy()
        self.results['cluster_kmeans'] = self.km_labels
        self.results['cluster_dbscan'] = self.db_labels

        if pca2 is not None:
            self.results = self.results.join(pca2)

        return self.results

    def get_cluster_profiles(self, feature_matrix_raw: pd.DataFrame) -> pd.DataFrame:
        """
        Calcula el perfil promedio (sobre features sin escalar) de cada cluster K-Means.
        Útil para interpretar qué caracteriza a cada grupo.
        """
        if self.km_labels is None:
            raise RuntimeError("Ejecuta fit_kmeans() primero.")

        df = feature_matrix_raw.copy()
        df['cluster_kmeans'] = self.km_labels
        feat_cols = [c for c in df.columns if c != 'cluster_kmeans']
        return df.groupby('cluster_kmeans')[feat_cols].mean()

    def save(self, out_dir: str) -> None:
        """Guarda resultados y métricas en CSV."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        if self.results is not None:
            p = out / 'distritos_con_clusters.csv'
            self.results.to_csv(p)
            print(f"[CrimeClustering] Guardado: {p}")

        if self.km_metrics is not None:
            p = out / 'kmeans_metrics.csv'
            self.km_metrics.to_csv(p, index=False)
            print(f"[CrimeClustering] Guardado: {p}")

    # ------------------------------------------------------------------
    # Métodos internos
    # ------------------------------------------------------------------

    def _report_kmeans(self, X: pd.DataFrame) -> None:
        sil = silhouette_score(X, self.km_labels)
        dbi = davies_bouldin_score(X, self.km_labels)
        dist = pd.Series(self.km_labels).value_counts().sort_index()

        print(f"\n[CrimeClustering] === K-Means (k={self.k_optimal}) ===")
        print(f"  Silhouette Score  : {sil:.4f}")
        print(f"  Davies-Bouldin    : {dbi:.4f}")
        print(f"  Distribución      :\n{dist.to_string()}")

    def _report_dbscan(self, X_arr: np.ndarray) -> None:
        n_clusters = len(set(self.db_labels)) - (1 if -1 in self.db_labels else 0)
        n_outliers  = (self.db_labels == -1).sum()

        print(f"\n[CrimeClustering] === DBSCAN (eps={self.eps_optimal:.4f}) ===")
        print(f"  Clusters encontrados : {n_clusters}")
        print(f"  Outliers (ruido)     : {n_outliers}")

        mask = self.db_labels != -1
        if n_clusters > 1 and mask.sum() > 1:
            sil = silhouette_score(X_arr[mask], self.db_labels[mask])
            print(f"  Silhouette Score     : {sil:.4f}")
        else:
            print("  Silhouette Score     : N/A (clusters insuficientes)")
