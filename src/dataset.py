import csv
import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class DataPoint:
    id: int
    coords: tuple[float, ...]
    label: str | None = None


def load_iris_4d(path):
    columnas = ("sepal_length", "sepal_width", "petal_length", "petal_width")
    with open(path, encoding="utf8", newline="") as archivo:
        datos = [DataPoint(i, tuple(float(f[c]) for c in columnas), f["species"])
                 for i, f in enumerate(csv.DictReader(archivo))]
    if (len(datos) != 150 or any(sum(p.label == e for p in datos) != 50
                                for e in ("setosa", "versicolor", "virginica"))
            or not all(math.isfinite(x) for p in datos for x in p.coords)):
        raise ValueError("Iris incompleto o inválido")
    return datos


def load_iris_2d(path):
    return [DataPoint(p.id, p.coords[2:], p.label) for p in load_iris_4d(path)]


def generate_uniform(n, d, seed=42):
    azar = random.Random(seed)
    return [DataPoint(i, tuple(azar.random() for _ in range(d))) for i in range(n)]


def generate_clustered(n, d, n_clusters=8, std=0.06, seed=42):
    azar = random.Random(seed)
    centros = generate_uniform(n_clusters, d, seed)
    return [DataPoint(i, tuple(azar.gauss(x, std) for x in azar.choice(centros).coords))
            for i in range(n)]
