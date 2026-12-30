from __future__ import annotations
import heapq
import random
from dataclasses import dataclass
from time import perf_counter
from .dataset import DataPoint
from .metrics import DistanceCounter, euclidean_distance


@dataclass
class VPNode:
    size: int
    depth: int
    vp: DataPoint | None = None
    mu: float = 0
    points: tuple[DataPoint, ...] = ()
    left: VPNode | None = None
    right: VPNode | None = None


class VPTree:
    def __init__(self, points, distance_fn=euclidean_distance, leaf_size=1,
                 pivot_strategy="max_variance", sample_size=16, seed=42):
        inicio = perf_counter()
        datos = list(points)
        if leaf_size < 1 or sample_size < 1 or pivot_strategy not in ("random", "max_variance"):
            raise ValueError("Parámetros de construcción inválidos")
        if len({p.id for p in datos}) != len(datos):
            raise ValueError("Cada registro debe tener un ID distinto")
        self.distance_fn = distance_fn
        self.leaf_size = leaf_size
        self.node_count = self.leaf_count = self.height = 0
        azar = random.Random(seed)
        medir = DistanceCounter(distance_fn)

        def elegir(grupo):
            if pivot_strategy == "random":
                return azar.choice(grupo)
            m = min(sample_size, len(grupo))
            candidatos = azar.sample(grupo, m)
            prueba = azar.sample(grupo, m)

            def varianza(p):
                valores = [medir(p.coords, x.coords) for x in prueba]
                media = sum(valores)/m
                return sum((v-media)**2 for v in valores)/m

            return max(candidatos, key=varianza)

        def construir(grupo, nivel):
            if not grupo:
                return None
            nodo = VPNode(len(grupo), nivel)
            self.node_count += 1
            self.height = max(self.height, nivel)
            if len(grupo) <= leaf_size:
                self.leaf_count += 1
                nodo.points = tuple(grupo)
                return nodo
            p = nodo.vp = elegir(grupo)
            orden = sorted((medir(p.coords, x.coords), x.id, x)
                           for x in grupo if x is not p)
            mitad = len(orden)//2
            nodo.mu = orden[mitad][0]
            nodo.left = construir([x for _, _, x in orden[:mitad]], nivel+1)
            nodo.right = construir([x for _, _, x in orden[mitad:]], nivel+1)
            return nodo

        self.root = construir(datos, 0)
        self.build_distance_evals = medir.count
        self.build_time_ms = 1000*(perf_counter()-inicio)

    def validate_invariants(self):
        def revisar(nodo, nivel):
            if not nodo:
                return []
            assert nodo.depth == nivel
            if nodo.vp is None:
                assert not nodo.left and not nodo.right
                assert 0 < len(nodo.points) == nodo.size <= self.leaf_size
                return list(nodo.points)
            dentro = revisar(nodo.left, nivel+1)
            fuera = revisar(nodo.right, nivel+1)
            assert len(dentro) + len(fuera) + 1 == nodo.size
            assert all(self.distance_fn(nodo.vp.coords, p.coords) <= nodo.mu for p in dentro)
            assert all(self.distance_fn(nodo.vp.coords, p.coords) >= nodo.mu for p in fuera)
            return [nodo.vp] + dentro + fuera

        return len(revisar(self.root, 0))

    def range_query(self, query, radius, trace=False):
        if not radius >= 0:
            raise ValueError("Radio negativo o inválido")
        return self._buscar(query, None, radius, trace)

    def knn_query(self, query, k, trace=False):
        if k < 1:
            raise ValueError("k debe ser positivo")
        return self._buscar(query, k, float("inf"), trace)

    def _buscar(self, query, k, radio, trazar):
        inicio = perf_counter()
        medir = DistanceCounter(self.distance_fn)
        q = getattr(query, "coords", query)
        visitados = podadas = 0
        pasos, ids, pares, heap = [], [], [], []

        def evaluar(p):
            nonlocal radio
            distancia = medir(q, p.coords)
            if trazar:
                ids.append(p.id)
            if distancia <= radio:
                if k is None:
                    pares.append((distancia, p))
                else:
                    item = (-distancia, -p.id, p)
                    if len(heap) < k:
                        heapq.heappush(heap, item)
                    else:
                        heapq.heappushpop(heap, item)
                    if len(heap) == k:
                        radio = -heap[0][0]
            return distancia

        def visitar(nodo):
            nonlocal visitados, podadas
            visitados += 1
            if nodo.vp is None:
                for punto in nodo.points:
                    evaluar(punto)
                return
            delta = evaluar(nodo.vp)
            mu = nodo.mu
            primero = k is None or delta < mu
            for interior in (primero, not primero):
                hijo = nodo.left if interior else nodo.right
                if hijo is None:
                    continue
                # Releer el radio después de explorar el primer hijo.
                margen = delta-radio-mu if interior else mu-(delta+radio)
                # Conservar fronteras afectadas por redondeo de coma flotante.
                entrar = margen <= 1e-12 * max(delta, mu, radio)
                if trazar:
                    condicion = "delta-tau <= mu" if interior else "delta+tau >= mu"
                    pasos.append(f"id={nodo.vp.id:3} delta={delta:.4f} mu={mu:.4f} "
                                 f"tau={radio:.4f} {condicion} "
                                 f"{'ENTRAR' if entrar else 'PODAR'}")
                if entrar:
                    visitar(hijo)
                else:
                    podadas += 1

        if self.root:
            visitar(self.root)
        if k is not None:
            pares = [(-d, p) for d, _, p in heap]
        pares.sort(key=lambda par: (par[0], par[1].id))
        datos = dict(distance_evals=medir.count, nodes_visited=visitados,
                     branches_pruned=podadas, elapsed_ms=1000*(perf_counter()-inicio))
        if trazar:
            datos.update(trace=pasos, evaluated_ids=ids)
        return pares, datos
