"""
utils.py

Funciones auxiliares para el proyecto
Credit Default Prediction

Autor: Tu Nombre
"""

from pathlib import Path
from datetime import datetime
import random
import numpy as np


# ==========================================================
# DIRECTORIOS
# ==========================================================

def create_directory(path):
    """
    Crea un directorio si no existe.

    Parameters
    ----------
    path : str | Path
        Ruta del directorio.

    Returns
    -------
    Path
        Ruta creada.
    """

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    return path


# ==========================================================
# FECHA Y HORA
# ==========================================================

def current_timestamp():
    """
    Devuelve la fecha y hora actual.

    Returns
    -------
    str
    """

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ==========================================================
# SEMILLA ALEATORIA
# ==========================================================

def set_random_seed(seed=42):
    """
    Configura la semilla para reproducibilidad.

    Parameters
    ----------
    seed : int
        Valor de la semilla.
    """

    random.seed(seed)
    np.random.seed(seed)


# ==========================================================
# IMPRESIÓN
# ==========================================================

def print_title(title):
    """
    Imprime un título formateado.

    Parameters
    ----------
    title : str
    """

    line = "=" * 70

    print(f"\n{line}")
    print(title.upper())
    print(line)


def print_subtitle(title):
    """
    Imprime un subtítulo.
    """

    line = "-" * 70

    print(f"\n{title}")
    print(line)


# ==========================================================
# INFORMACIÓN DEL DATAFRAME
# ==========================================================

def dataframe_shape(df):
    """
    Imprime dimensiones del DataFrame.
    """

    print(f"Filas    : {df.shape[0]}")
    print(f"Columnas : {df.shape[1]}")


def memory_usage(df):
    """
    Calcula el uso de memoria del DataFrame.

    Returns
    -------
    float
        Memoria en MB.
    """

    memory = df.memory_usage(deep=True).sum() / (1024 ** 2)

    return round(memory, 2)


# ==========================================================
# GUARDADO
# ==========================================================

def save_dataframe(df, path):
    """
    Guarda un DataFrame en formato CSV.

    Parameters
    ----------
    df : pandas.DataFrame

    path : str | Path
    """

    path = Path(path)

    create_directory(path.parent)

    df.to_csv(path, index=False)

    print(f"Archivo guardado en:\n{path}")


# ==========================================================
# BARRA SEPARADORA
# ==========================================================

def separator():
    """
    Imprime una línea separadora.
    """

    print("-" * 70)