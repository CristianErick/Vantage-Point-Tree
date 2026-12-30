import math
import random


def euclidean_distance(a, b):
    return math.sqrt(sum((x-y)*(x-y) for x, y in zip(a, b, strict=True)))


class DistanceCounter:
    def __init__(self, distance_fn=euclidean_distance):
        self.funcion = distance_fn
        self.count = 0

    def __call__(self, a, b):
        self.count += 1
        return self.funcion(a, b)


def verify_metric_axioms(points, distance_fn, tol=1e-9):
    muestra = random.Random(42).sample(list(points), min(32, len(points)))
    puntos = [tuple(getattr(p, "coords", p)) for p in muestra]
    matriz = [[distance_fn(a, b) for b in puntos] for a in puntos]
    for i, fila in enumerate(matriz):
        for j, valor in enumerate(fila):
            if (not math.isfinite(valor) or valor < 0
                    or (valor == 0) != (puntos[i] == puntos[j])
                    or abs(valor - matriz[j][i]) > tol
                    or any(valor > fila[k] + otra[j] + tol
                           for k, otra in enumerate(matriz))):
                return False
    return True


def squared_euclidean_counterexample():
    return (2-0)**2, (1-0)**2 + (2-1)**2
