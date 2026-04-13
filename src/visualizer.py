"""
visualizer.py
Clase responsable de generar y guardar todas las figuras del proyecto.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
from sklearn.metrics import silhouette_samples


class Visualizer:
    """
    Genera las figuras del proyecto a partir de los resultados
    de DataLoader, FeatureBuilder y CrimeClustering.

    Parámetros
    ----------
    out_dir : str
        Carpeta donde se guardarán las figuras.
    dpi : int
        Resolución de las imágenes guardadas.
    """

    def __init__(self, out_dir: str = 'reports/figuras', dpi: int = 120):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi
        sns.set_theme(style='whitegrid', palette='muted')
        plt.rcParams['figure.dpi'] = dpi

    # ------------------------------------------------------------------
    # Figuras EDA (opcionales desde main.py si el EDA ya está en notebook)
    # ------------------------------------------------------------------

    def plot_crime_types(self, df: pd.DataFrame, top_n: int = 15) -> None:
        """Top N tipos de delito por frecuencia."""
        counts = df['Primary Type'].value_counts().head(top_n)
        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.barh(counts.index[::-1], counts.values[::-1], color='#4A7FB5')
        ax.set_xlabel('Incidentes')
        ax.set_title(f'Top {top_n} tipos de delito')
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
        ax.bar_label(bars, fmt=lambda x: f'{int(x):,}', padding=3, fontsize=8)
        self._save(fig, '01_tipos_delito.png')

    def plot_heatmap_day_hour(self, df: pd.DataFrame) -> None:
        """Heatmap de delitos por día de semana y hora."""
        pivot = df.groupby(['day_of_week', 'hour']).size().unstack(fill_value=0)
        dias  = ['Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb', 'Dom']
        pivot.index = dias

        fig, ax = plt.subplots(figsize=(14, 4))
        sns.heatmap(pivot, ax=ax, cmap='YlOrRd', linewidths=0.3,
                    linecolor='white', cbar_kws={'label': 'Incidentes'})
        ax.set_title('Heatmap de criminalidad: día × hora')
        ax.set_xlabel('Hora del día')
        self._save(fig, '02_heatmap_dia_hora.png')

    def plot_annual_trend(self, df: pd.DataFrame) -> None:
        """Evolución anual del número de incidentes."""
        annual = df.groupby('year').size()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(annual.index, annual.values, marker='o', linewidth=2, color='#4A7FB5')
        ax.fill_between(annual.index, annual.values, alpha=0.15, color='#4A7FB5')
        ax.set_title('Evolución anual de incidentes')
        ax.set_xlabel('Año')
        ax.set_ylabel('Incidentes')
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
        self._save(fig, '03_evolucion_anual.png')

    # ------------------------------------------------------------------
    # Figuras de selección de k
    # ------------------------------------------------------------------

    def plot_k_selection(self, km_metrics: pd.DataFrame, k_optimal: int) -> None:
        """Codo + Silhouette + Davies-Bouldin para elegir k."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        axes[0].plot(km_metrics['k'], km_metrics['inertia'], 'o-',
                     color='#4A7FB5', linewidth=2)
        axes[0].axvline(k_optimal, linestyle='--', color='#C0392B', linewidth=1)
        axes[0].set_title('Método del codo (inercia)')
        axes[0].set_xlabel('k')
        axes[0].set_ylabel('Inercia (WCSS)')
        axes[0].set_xticks(km_metrics['k'])

        colors = ['#C0392B' if k == k_optimal else '#4A7FB5' for k in km_metrics['k']]
        axes[1].bar(km_metrics['k'], km_metrics['silhouette'], color=colors)
        axes[1].set_title(f'Silhouette Score (óptimo k={k_optimal})')
        axes[1].set_xlabel('k')
        axes[1].set_xticks(km_metrics['k'])

        best_db = km_metrics.loc[km_metrics['davies_bouldin'].idxmin(), 'k']
        colors_db = ['#C0392B' if k == best_db else '#4A7FB5' for k in km_metrics['k']]
        axes[2].bar(km_metrics['k'], km_metrics['davies_bouldin'], color=colors_db)
        axes[2].set_title(f'Davies-Bouldin (menor=mejor, k={best_db})')
        axes[2].set_xlabel('k')
        axes[2].set_xticks(km_metrics['k'])

        plt.suptitle('Criterios de selección de k — K-Means', fontsize=13)
        plt.tight_layout()
        self._save(fig, '04_seleccion_k.png')

    # ------------------------------------------------------------------
    # Figuras de clustering
    # ------------------------------------------------------------------

    def plot_silhouette(self, X_scaled: pd.DataFrame, labels: np.ndarray,
                        k_optimal: int) -> None:
        """Silhouette plot por muestra y cluster."""
        sil_vals = silhouette_samples(X_scaled, labels)
        avg_sil  = sil_vals.mean()
        palette  = plt.cm.tab10.colors

        fig, ax = plt.subplots(figsize=(7, 5))
        y_lower = 10
        for c in range(k_optimal):
            vals_c  = np.sort(sil_vals[labels == c])
            y_upper = y_lower + len(vals_c)
            ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals_c,
                             facecolor=palette[c % 10], alpha=0.75)
            ax.text(-0.03, y_lower + len(vals_c) / 2, str(c), fontsize=9)
            y_lower = y_upper + 5

        ax.axvline(avg_sil, color='red', linestyle='--', linewidth=1)
        ax.set_xlabel('Silhouette coefficient')
        ax.set_title(f'Silhouette plot — K-Means k={k_optimal}\nScore promedio={avg_sil:.3f}')
        ax.set_yticks([])
        self._save(fig, '05_silhouette_plot.png')

    def plot_pca2d(self, pca2: pd.DataFrame, label_col: str,
                   title: str, fname: str, mark_noise: bool = False) -> None:
        """Scatter de distritos en espacio PCA 2D coloreados por cluster."""
        palette = plt.cm.tab10.colors
        labels  = pca2[label_col]
        unique  = sorted(labels.unique())

        fig, ax = plt.subplots(figsize=(8, 6))
        for i, c in enumerate(unique):
            mask  = labels == c
            name  = 'Ruido (outlier)' if c == -1 else f'Cluster {c}'
            color = '#AAAAAA' if c == -1 else palette[i % 10]
            mkr   = 'x' if (mark_noise and c == -1) else 'o'
            ax.scatter(pca2.loc[mask, 'PC1'], pca2.loc[mask, 'PC2'],
                       s=120, color=color, marker=mkr,
                       edgecolors='white' if c != -1 else color,
                       linewidth=0.8, label=name, zorder=3)
            for idx in pca2[mask].index:
                ax.annotate(str(idx),
                            (pca2.loc[idx, 'PC1'], pca2.loc[idx, 'PC2']),
                            fontsize=8, xytext=(5, 4), textcoords='offset points')

        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
        ax.set_title(title)
        ax.legend(fontsize=8)
        self._save(fig, fname)

    def plot_cluster_profiles(self, profiles: pd.DataFrame) -> None:
        """Heatmap del perfil promedio normalizado de cada cluster."""
        norm = (profiles - profiles.min()) / (profiles.max() - profiles.min() + 1e-9)
        k    = len(profiles)

        fig, ax = plt.subplots(figsize=(14, max(3, k * 0.9 + 1.5)))
        sns.heatmap(norm, ax=ax, cmap='YlOrRd', linewidths=0.4, linecolor='white',
                    yticklabels=[f'Cluster {c}' for c in norm.index],
                    cbar_kws={'label': 'Valor normalizado [0–1]'})
        ax.set_title('Perfil promedio de cada cluster (features normalizadas)')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha='right', fontsize=9)
        self._save(fig, '07_cluster_profiles.png')

    def plot_comparison(self, pca2: pd.DataFrame) -> None:
        """K-Means vs DBSCAN lado a lado en PCA 2D."""
        palette = plt.cm.tab10.colors
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        for ax, col, label in zip(axes,
                                   ['cluster_kmeans', 'cluster_dbscan'],
                                   ['K-Means', 'DBSCAN']):
            for i, c in enumerate(sorted(pca2[col].unique())):
                mask  = pca2[col] == c
                name  = 'Ruido' if c == -1 else f'Cluster {c}'
                color = '#AAAAAA' if c == -1 else palette[i % 10]
                ax.scatter(pca2.loc[mask, 'PC1'], pca2.loc[mask, 'PC2'],
                           s=110, color=color, edgecolors='white',
                           linewidth=0.7, label=name, zorder=3)
                for idx in pca2[mask].index:
                    ax.annotate(str(idx),
                                (pca2.loc[idx, 'PC1'], pca2.loc[idx, 'PC2']),
                                fontsize=7, xytext=(4, 3), textcoords='offset points')
            ax.set_title(label)
            ax.set_xlabel('PC1')
            ax.set_ylabel('PC2')
            ax.legend(fontsize=8)

        plt.suptitle('Comparación de métodos de clustering (PCA 2D)', fontsize=13)
        plt.tight_layout()
        self._save(fig, '08_comparacion_metodos.png')

    def plot_kdist(self, kdist_curve: np.ndarray, eps_optimal: float,
                   min_samples: int) -> None:
        """Curva de k-distancias para DBSCAN con eps marcado."""
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(kdist_curve, color='#4A7FB5', linewidth=2)
        ax.axhline(eps_optimal, linestyle='--', color='#C0392B', linewidth=1,
                   label=f'eps = {eps_optimal:.4f}')
        ax.set_xlabel('Puntos ordenados')
        ax.set_ylabel(f'{min_samples}-distancia')
        ax.set_title(f'Curva de k-distancias (k={min_samples}) — estimación de eps')
        ax.legend()
        self._save(fig, '09_kdist_dbscan.png')

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    def _save(self, fig: plt.Figure, fname: str) -> None:
        path = self.out_dir / fname
        fig.savefig(path, bbox_inches='tight', dpi=self.dpi)
        plt.close(fig)
        print(f"[Visualizer] Guardado: {path}")
