from time import perf_counter
from .metrics import DistanceCounter, euclidean_distance


def _buscar(points, query, distance_fn, k=None, radio=None):
    inicio = perf_counter()
    medir = DistanceCounter(distance_fn)
    q = getattr(query, "coords", query)
    pares = []
    for p in points:
        distancia = medir(q, p.coords)
        if radio is None or distancia <= radio:
            pares.append((distancia, p))
    pares.sort(key=lambda par: (par[0], par[1].id))
    if k is not None:
        pares = pares[:k]
    return pares, dict(distance_evals=medir.count, elapsed_ms=1000*(perf_counter()-inicio))


def range_query(points, query, radius, distance_fn=euclidean_distance):
    if not radius >= 0:
        raise ValueError("Radio negativo o inválido")
    return _buscar(points, query, distance_fn, radio=radius)


def knn_query(points, query, k, distance_fn=euclidean_distance):
    if k < 1:
        raise ValueError("k debe ser positivo")
    return _buscar(points, query, distance_fn, k=k)
