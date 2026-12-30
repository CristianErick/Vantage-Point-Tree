"""Demostración para la defensa presencial."""
import argparse
import math
from pathlib import Path
from src import brute_force
from src.dataset import generate_uniform, load_iris_4d
from src.metrics import euclidean_distance, verify_metric_axioms, squared_euclidean_counterexample
from src.vptree import VPTree


def elegir(datos):
    while True:
        try:
            valores = (input("ID 0-149 [143] o cuatro medidas en cm separadas por espacios: ")
                       or "143").split()
            if len(valores) == 1 and 0 <= int(valores[0]) < len(datos):
                q = datos[int(valores[0])].coords
            else:
                q = tuple(map(float, valores))
            k = int(input("Vecinos [5]: ") or 5)
            r = float(input("Radio [0.6]: ") or .6)
            if len(q) == 4 and all(math.isfinite(x) and x >= 0 for x in (*q, r)) and k > 0:
                return q, k, r
        except ValueError:
            pass
        print("Entrada inválida. Usa punto decimal, k positivo y medidas no negativas.")


def comparar(datos, arbol, q, metodo, valor):
    vecinos = metodo == "knn_query"
    print(f"\n{'Vecinos k' if vecinos else 'Rango r'} = {valor}")
    base, b = getattr(brute_force, metodo)(datos, q, valor)
    real, a = getattr(arbol, metodo)(q, valor, trace=vecinos)
    if base != real:
        raise AssertionError("Diferencia frente a la búsqueda lineal")
    print("    Fuerza bruta                 VPT")
    print(" ID Especie      Distancia    ID Especie      Distancia")

    def fila(par):
        distancia, p = par
        return f"{p.id:3} {p.label:12} {distancia:9.6f}"

    for x, y in zip(base, real):
        print(f"{fila(x)}   {fila(y)}")
    print(f"EXACTO | {len(real)} resultados | Evaluaciones: {b['distance_evals']} frente a "
          f"{a['distance_evals']} | Ahorro: {100*(1-a['distance_evals']/len(datos)):.2f}% "
          f"| Ramas podadas: {a['branches_pruned']}")
    return a


def ensayo():
    print("\n5. Uniforme, n = 5000, k = 5, promedios de 10 consultas")
    print(" Dim.    Eval. lineal / VPT     ms lineal / VPT     Ahorro")
    for d in (2, 24):
        puntos = generate_uniform(5000, d)
        arbol = VPTree(puntos)
        ev = tiempo = base = 0
        for q in generate_uniform(10, d, 43):
            pares, a = arbol.knn_query(q, 5)
            referencia, b = brute_force.knn_query(puntos, q, 5)
            if pares != referencia:
                raise AssertionError("Resultados distintos")
            ev += a["distance_evals"]
            tiempo += a["elapsed_ms"]
            base += b["elapsed_ms"]
        print(f"{d:4}          5000 / {ev/10:6.1f}       {base/10:7.3f} / {tiempo/10:7.3f}   "
              f"{100*(1-ev/50000):6.2f}%")


def main():
    opciones = argparse.ArgumentParser(description=__doc__)
    opciones.add_argument("--auto", action="store_true", help="Sin pausas")
    opciones.add_argument("--quick-bench", action="store_true", help="Comparar 2D y 24D")
    args = opciones.parse_args()

    def pausa():
        if not args.auto:
            input("\nPulsa Intro para continuar...")

    datos = load_iris_4d(Path(__file__).resolve().parent / "data/iris.csv")
    print("1. Iris | 150 registros | 4 medidas en cm | L2")
    if not verify_metric_axioms(datos, euclidean_distance):
        raise ValueError("Fallo métrico")
    print("Muestra válida: no negatividad, identidad, simetría y desigualdad triangular.")
    largo, suma = squared_euclidean_counterexample()
    print(f"Con d² en 0, 1 y 2 falla la desigualdad triangular: {largo} > 1 + 1 = {suma}")
    pausa()
    arbol = VPTree(datos)
    print(f"2. Máxima varianza | {arbol.node_count} nodos | {arbol.leaf_count} hojas | "
          f"altura {arbol.height} | {arbol.build_distance_evals} evaluaciones | "
          f"{arbol.build_time_ms:.3f} ms")
    q, k, r = (datos[143].coords, 5, .6) if args.auto else elegir(datos)
    print(f"\n3. Consulta {q} cm | Se incluye el propio registro")
    info = comparar(datos, arbol, q, "knn_query", k)
    comparar(datos, arbol, q, "range_query", r)
    pausa()
    print("4. Traza k-NN | delta: distancia al pivote, mu: umbral, tau: radio actual")
    print("Interior con resta, exterior con suma. Valores mostrados redondeados.")
    for i, paso in enumerate(info["trace"], 1):
        print(f"{i:3}. {paso}")
    if args.quick_bench:
        pausa()
        ensayo()


if __name__ == "__main__":
    main()
