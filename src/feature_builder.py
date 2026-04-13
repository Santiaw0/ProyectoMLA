"""
feature_builder.py
Clase responsable de construir la matriz distrito × features
que alimenta al algoritmo de clustering.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


class FeatureBuilder:
    """
    Construye y escala la matriz de features por distrito policial.

    Parámetros
    ----------
    n_top_crimes : int
        Número de tipos de delito más frecuentes a incluir como features.
    """

    def __init__(self, n_top_crimes: int = 10):
        self.n_top_crimes  = n_top_crimes
        self.scaler        = StandardScaler()
        self.feature_matrix     = None
        self.feature_matrix_scaled = None
        self.pca2_coords   = None
        self._top_tipos    = None

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Construye la matriz de features a partir del DataFrame limpio.
        Devuelve la matriz sin escalar y la almacena en self.feature_matrix.
        """
        print("[FeatureBuilder] Construyendo features de volumen ...")
        vol = self._build_volume(df)

        print("[FeatureBuilder] Construyendo features de tipo de delito ...")
        crime_prop = self._build_crime_proportions(df)

        print("[FeatureBuilder] Construyendo features temporales ...")
        temporal = self._build_temporal(df)

        print("[FeatureBuilder] Construyendo features de contexto ...")
        context = self._build_context(df)

        print("[FeatureBuilder] Ensamblando matriz final ...")
        self.feature_matrix = pd.concat(
            [vol, crime_prop, temporal, context], axis=1
        ).dropna()

        self._validate()
        self._report()
        return self.feature_matrix

    def scale(self) -> pd.DataFrame:
        """
        Escala la matriz con StandardScaler.
        Devuelve la matriz escalada y la almacena en self.feature_matrix_scaled.

        Justificación técnica: K-Means minimiza distancias euclídeas.
        Sin escalar, variables en rangos distintos dominan el cálculo.
        StandardScaler lleva cada feature a media=0, std=1.
        """
        if self.feature_matrix is None:
            raise RuntimeError("Llama a build() antes de scale().")

        X = self.scaler.fit_transform(self.feature_matrix)
        self.feature_matrix_scaled = pd.DataFrame(
            X,
            index=self.feature_matrix.index,
            columns=self.feature_matrix.columns
        )
        print("[FeatureBuilder] Escalado completado (StandardScaler).")
        return self.feature_matrix_scaled

    def compute_pca2(self) -> pd.DataFrame:
        """
        Aplica PCA a 2 componentes sobre la matriz escalada.
        Útil para visualización — NO se usa como entrada al clustering.
        """
        if self.feature_matrix_scaled is None:
            raise RuntimeError("Llama a scale() antes de compute_pca2().")

        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(self.feature_matrix_scaled)
        self.pca2_coords = pd.DataFrame(
            coords,
            index=self.feature_matrix_scaled.index,
            columns=['PC1', 'PC2']
        )
        var = pca.explained_variance_ratio_
        print(f"[FeatureBuilder] PCA 2D: PC1={var[0]*100:.1f}% | PC2={var[1]*100:.1f}% | Total={sum(var)*100:.1f}%")
        return self.pca2_coords

    def save(self, out_dir: str) -> None:
        """Guarda las tres matrices en la carpeta indicada."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        if self.feature_matrix is not None:
            p = out / 'feature_matrix.csv'
            self.feature_matrix.to_csv(p)
            print(f"[FeatureBuilder] Guardado: {p}")

        if self.feature_matrix_scaled is not None:
            p = out / 'feature_matrix_scaled.csv'
            self.feature_matrix_scaled.to_csv(p)
            print(f"[FeatureBuilder] Guardado: {p}")

        if self.pca2_coords is not None:
            p = out / 'pca2_coords.csv'
            self.pca2_coords.to_csv(p)
            print(f"[FeatureBuilder] Guardado: {p}")

    # ------------------------------------------------------------------
    # Métodos internos
    # ------------------------------------------------------------------

    def _build_volume(self, df: pd.DataFrame) -> pd.DataFrame:
        """Conteo total y log-conteo por distrito."""
        vol = df.groupby('District').size().rename('total_crimes')
        result = vol.to_frame()
        result['log_total_crimes'] = np.log1p(result['total_crimes'])
        return result[['log_total_crimes']]

    def _build_crime_proportions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Proporción de cada tipo de delito (top N) dentro del distrito."""
        self._top_tipos = (
            df['Primary Type'].value_counts()
            .head(self.n_top_crimes)
            .index.tolist()
        )
        pivot = (
            df[df['Primary Type'].isin(self._top_tipos)]
            .groupby(['District', 'Primary Type'])
            .size()
            .unstack(fill_value=0)
        )
        prop = pivot.div(pivot.sum(axis=1), axis=0)
        prop.columns = [
            f"prop_{c.lower().replace(' ', '_').replace('/', '_')}"
            for c in prop.columns
        ]
        return prop

    def _build_temporal(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features de distribución temporal por distrito."""
        # Proporciones por franja horaria
        franja_pivot = (
            df.groupby(['District', 'franja'])
            .size()
            .unstack(fill_value=0)
        )
        franja_prop = franja_pivot.div(franja_pivot.sum(axis=1), axis=0)
        franja_prop.columns = [f"prop_{c}" for c in franja_prop.columns]

        # Tasa de fin de semana y hora promedio
        weekend_rate = (
            df.groupby('District')['is_weekend']
            .mean()
            .rename('prop_weekend')
        )
        avg_hour = (
            df.groupby('District')['hour']
            .mean()
            .rename('avg_hour')
        )

        return pd.concat([franja_prop, weekend_rate, avg_hour], axis=1)

    def _build_context(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features de contexto: tasa de arrestos y delitos domésticos."""
        parts = []
        for col, name in [('Arrest', 'arrest_rate'), ('Domestic', 'domestic_rate')]:
            if col in df.columns:
                rate = df.groupby('District')[col].mean().rename(name)
                parts.append(rate)
        return pd.concat(parts, axis=1) if parts else pd.DataFrame(
            index=df['District'].unique()
        )

    def _validate(self) -> None:
        """Verifica que la matriz no tenga nulos ni infinitos."""
        assert not self.feature_matrix.isnull().any().any(), \
            "La matriz tiene valores nulos — revisar pipeline."
        assert not np.isinf(self.feature_matrix.values).any(), \
            "La matriz tiene infinitos — revisar pipeline."

    def _report(self) -> None:
        print(f"\n[FeatureBuilder] === Resumen ===")
        print(f"  Distritos  : {self.feature_matrix.shape[0]}")
        print(f"  Features   : {self.feature_matrix.shape[1]}")
        print(f"  Columnas   : {self.feature_matrix.columns.tolist()}")
