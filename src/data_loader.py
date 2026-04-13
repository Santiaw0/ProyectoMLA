"""
data_loader.py
Clase responsable de cargar y limpiar el Chicago Crime Dataset.
Optimizada para datasets de 2M+ filas usando dtypes eficientes.
"""

import pandas as pd
import numpy as np
from pathlib import Path


class DataLoader:
    """
    Carga, limpia y prepara el Chicago Crime Dataset.

    Parámetros
    ----------
    raw_path : str
        Ruta al CSV original descargado del portal de Chicago.
    year_start : int
        Año de inicio del filtro temporal (inclusive).
    year_end : int
        Año de fin del filtro temporal (inclusive).
    """

    # Columnas necesarias y sus tipos óptimos para ahorrar memoria
    DTYPE_MAP = {
        'ID':           'int32',
        'Primary Type': 'category',
        'District':     'float32',
        'Arrest':       'bool',
        'Domestic':     'bool',
        'Latitude':     'float32',
        'Longitude':    'float32',
        'Location Description': 'category',
    }

    USECOLS = [
        'ID', 'Date', 'Primary Type', 'District',
        'Arrest', 'Domestic', 'Latitude', 'Longitude',
        'Location Description'
    ]

    def __init__(self, raw_path: str, year_start: int = 2018, year_end: int = 2023):
        self.raw_path   = Path(raw_path)
        self.year_start = year_start
        self.year_end   = year_end
        self.df         = None

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def load(self) -> pd.DataFrame:
        """
        Ejecuta el pipeline completo: leer → limpiar → filtrar → enriquecer.
        Devuelve el DataFrame limpio y lo guarda en self.df.
        """
        print(f"[DataLoader] Leyendo {self.raw_path} ...")
        self.df = self._read_csv()

        print("[DataLoader] Parseando fechas ...")
        self.df = self._parse_dates(self.df)

        print(f"[DataLoader] Filtrando {self.year_start}–{self.year_end} ...")
        self.df = self._filter_years(self.df)

        print("[DataLoader] Limpiando datos ...")
        self.df = self._clean(self.df)

        print("[DataLoader] Extrayendo variables temporales ...")
        self.df = self._add_temporal_features(self.df)

        self._report()
        return self.df

    def save(self, out_path: str) -> None:
        """Guarda el dataset limpio en CSV."""
        if self.df is None:
            raise RuntimeError("Llama a load() antes de save().")
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(out_path, index=False)
        print(f"[DataLoader] Guardado en {out_path}")

    # ------------------------------------------------------------------
    # Métodos internos
    # ------------------------------------------------------------------

    def _read_csv(self) -> pd.DataFrame:
        """Lee solo las columnas necesarias con tipos optimizados."""
        # Primero leemos sin dtypes para detectar columnas presentes
        sample = pd.read_csv(self.raw_path, nrows=1)
        cols_presentes = [c for c in self.USECOLS if c in sample.columns]
        dtypes = {k: v for k, v in self.DTYPE_MAP.items() if k in cols_presentes and k != 'Date'}

        df = pd.read_csv(
            self.raw_path,
            usecols=cols_presentes,
            dtype=dtypes,
            low_memory=False
        )
        print(f"  Filas leídas: {len(df):,}  |  Columnas: {df.shape[1]}")
        return df

    def _parse_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parsea la columna Date con el formato del dataset de Chicago."""
        df['Date'] = pd.to_datetime(
            df['Date'],
            format='%m/%d/%Y %I:%M:%S %p',
            errors='coerce'
        )
        n_bad = df['Date'].isna().sum()
        if n_bad > 0:
            print(f"  Fechas no parseadas: {n_bad:,} — se eliminarán")
            df = df.dropna(subset=['Date'])
        return df

    def _filter_years(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filtra el rango temporal definido en el constructor."""
        df = df[df['Date'].dt.year.between(self.year_start, self.year_end)].copy()
        print(f"  Filas tras filtro temporal: {len(df):,}")
        return df

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Elimina duplicados, nulos críticos y coordenadas fuera de Chicago."""
        # Duplicados por ID
        before = len(df)
        if 'ID' in df.columns:
            df = df.drop_duplicates(subset='ID')
        print(f"  Duplicados eliminados: {before - len(df):,}")

        # Nulos en District
        before = len(df)
        df = df.dropna(subset=['District'])
        df['District'] = df['District'].astype(int)
        print(f"  Filas sin District eliminadas: {before - len(df):,}")

        # Coordenadas: filtrar bounding box de Chicago
        if 'Latitude' in df.columns and 'Longitude' in df.columns:
            before = len(df)
            lat_ok = df['Latitude'].between(41.6, 42.1)
            lon_ok = df['Longitude'].between(-87.95, -87.5)
            df = df[lat_ok & lon_ok].copy()
            print(f"  Filas con coordenadas fuera de Chicago eliminadas: {before - len(df):,}")

        return df

    def _add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Añade variables temporales derivadas de la fecha."""
        df['year']        = df['Date'].dt.year.astype('int16')
        df['month']       = df['Date'].dt.month.astype('int8')
        df['day_of_week'] = df['Date'].dt.dayofweek.astype('int8')
        df['hour']        = df['Date'].dt.hour.astype('int8')
        df['is_weekend']  = df['day_of_week'].isin([5, 6]).astype('int8')

        def _franja(h):
            if 6 <= h < 12:  return 'manana'
            if 12 <= h < 18: return 'tarde'
            if 18 <= h < 24: return 'noche'
            return 'madrugada'

        df['franja'] = df['hour'].apply(_franja).astype('category')
        return df

    def _report(self) -> None:
        """Imprime un resumen del dataset final."""
        print("\n[DataLoader] === Resumen ===")
        print(f"  Filas finales         : {len(self.df):,}")
        print(f"  Período               : {self.df['year'].min()}–{self.df['year'].max()}")
        print(f"  Distritos únicos      : {self.df['District'].nunique()}")
        print(f"  Tipos de delito       : {self.df['Primary Type'].nunique()}")
        mem = self.df.memory_usage(deep=True).sum() / 1024**2
        print(f"  Memoria usada         : {mem:.1f} MB")
