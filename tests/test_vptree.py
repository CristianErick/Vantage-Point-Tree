import math
import unittest
from pathlib import Path
from src import brute_force
from src.dataset import DataPoint, generate_uniform, generate_clustered, load_iris_2d, load_iris_4d
from src.metrics import euclidean_distance, verify_metric_axioms, squared_euclidean_counterexample
from src.vptree import VPTree

IRIS = Path(__file__).resolve().parents[1] / "data/iris.csv"


class PruebasVPT(unittest.TestCase):
    def test_axiomas(self):
        self.assertTrue(verify_metric_axioms(load_iris_4d(IRIS), euclidean_distance))
        self.assertEqual(squared_euclidean_counterexample(), (4, 2))
        for funcion in (lambda a, b: -abs(a[0]-b[0]), lambda a, b: 0,
                        lambda a, b: abs(a[0]-b[0])*(1+a[0]),
                        lambda a, b: (a[0]-b[0])**2):
            self.assertFalse(verify_metric_axioms([(0,), (1,), (2,)], funcion))

    def comparar(self, puntos, consultas):
        n = len(puntos)
        for estrategia in ("random", "max_variance"):
            for hoja in (1, 8):
                with self.subTest(n=n, estrategia=estrategia, hoja=hoja):
                    arbol = VPTree(puntos, leaf_size=hoja, pivot_strategy=estrategia)
                    self.assertEqual(arbol.validate_invariants(), n)
                    if n and hoja == 1:
                        self.assertEqual(arbol.node_count, n)
                        self.assertLessEqual(arbol.height, math.floor(math.log2(n))+1)
                    for q in consultas:
                        for metodo, valores in [("knn_query", (1, 5, n+1)),
                                                ("range_query", (0, .6, 1, 1e9))]:
                            for valor in valores:
                                esperado, base = getattr(brute_force, metodo)(puntos, q, valor)
                                real, info = getattr(arbol, metodo)(q, valor, True)
                                self.assertEqual(base["distance_evals"], n)
                                self.assertEqual(info["distance_evals"], len(set(info["evaluated_ids"])))
                                self.assertEqual([p.id for _, p in real], [p.id for _, p in esperado])
                                for (a, _), (b, _) in zip(real, esperado):
                                    self.assertAlmostEqual(a, b, delta=1e-9)

    def test_vacio_unico_duplicados(self):
        for n in (0, 1, 40):
            self.comparar([DataPoint(i, (0.,)) for i in reversed(range(n))], [(0.,), (1.,)])

    def test_empates_en_mediana(self):
        self.comparar([DataPoint(i, (float(i % 3),)) for i in range(45)], [(1.,), (0.,)])

    def test_iris(self):
        for cargar in (load_iris_2d, load_iris_4d):
            datos = cargar(IRIS)
            self.comparar(datos, datos[::7])

    def test_sinteticos(self):
        for d in (2, 4, 8, 24, 32):
            for generar in (generate_uniform, generate_clustered):
                self.comparar(generar(120, d), generate_uniform(6, d, 43))

    def test_poda(self):
        arbol = VPTree(generate_uniform(500, 2))
        for q in generate_uniform(10, 2, 43):
            for _, datos in (arbol.knn_query(q, 5), arbol.range_query(q, .1)):
                self.assertLess(datos["distance_evals"], 500)
                self.assertGreater(datos["branches_pruned"], 0)
