import csv
import json
import math
import random
from pathlib import Path
from . import brute_force as lineal
from .dataset import load_iris_2d, load_iris_4d, generate_uniform
from .metrics import euclidean_distance
from .vptree import VPTree

BASE = Path(__file__).resolve().parents[1]
IRIS = BASE / "data/iris.csv"
SALIDA = BASE / "results"
DIM = [2, 4, 8, 12, 16, 24, 32]


def medir():
    tablas = {nombre: [] for nombre in ("iris", "escala", "dimension", "construccion", "concentracion")}

    def serie(nombre, puntos, consultas, casos):
        n, d = len(puntos), len(puntos[0].coords)
        print(nombre, n, d, flush=True)
        metodos = {"Lineal": None}
        for estrategia, hoja in [("random", 1), ("max_variance", 1), ("max_variance", 8)]:
            clave = estrategia if hoja == 1 else "bloque"
            arbol = metodos[clave] = VPTree(puntos, pivot_strategy=estrategia, leaf_size=hoja)
            tablas["construccion"].append(dict(serie=nombre, n=n, d=d, metodo=clave,
                nodos=arbol.node_count, hojas=arbol.leaf_count, altura=arbol.height,
                referencia=math.floor(math.log2(n)), evaluaciones=arbol.build_distance_evals,
                ms=arbol.build_time_ms))
        for tipo, parametro in casos:
            referencia = []
            for clave, arbol in metodos.items():
                datos = []
                funcion = "knn_query" if tipo == "k" else "range_query"
                for i, q in enumerate(consultas):
                    if arbol:
                        pares, info = getattr(arbol, funcion)(q, parametro)
                        if pares != referencia[i]:
                            raise AssertionError((nombre, n, d, clave, tipo, parametro, i))
                    else:
                        pares, info = getattr(lineal, funcion)(puntos, q, parametro)
                        referencia.append(pares)
                    datos.append(info)

                def media(campo):
                    return sum(f.get(campo, 0) for f in datos)/len(datos)

                ev = media("distance_evals")
                tablas[nombre].append(dict(n=n, d=d, tipo=tipo, parametro=parametro,
                    metodo=clave, consultas=len(datos), evaluaciones=ev,
                    evaluado_pct=100*ev/n, ahorro_pct=100*(n-ev)/n,
                    nodos=media("nodes_visited"), podadas=media("branches_pruned"),
                    ms=media("elapsed_ms"), exactitud_pct=100))

    for carga, radios in [(load_iris_2d, (.2, .4, .6, 1.)), (load_iris_4d, (.4, .6, .8, 1.2))]:
        puntos = carga(IRIS)
        serie("iris", puntos, random.Random(42).sample(puntos, 50),
              [("k", k) for k in (1, 3, 5, 10)] + [("r", r) for r in radios])
    for d in (2, 4):
        for n in (500, 1000, 2500, 5000, 10000, 20000):
            serie("escala", generate_uniform(n, d), generate_uniform(50, d, 43),
                  [("k", 5), ("r", .1)])
    for d in DIM:
        puntos = generate_uniform(5000, d)
        serie("dimension", puntos, generate_uniform(50, d, 43), [("k", 5)])
        valores = distancias(puntos)
        media = sum(valores)/len(valores)
        sigma = math.sqrt(sum((v-media)**2 for v in valores)/len(valores))
        tablas["concentracion"].append(dict(d=d, media=media, sigma=sigma, razon=sigma/media))
    ruta = SALIDA / "tables"
    ruta.mkdir(exist_ok=True, parents=True)
    for nombre, filas in tablas.items():
        with (ruta / (nombre+".csv")).open("w", newline="", encoding="utf8") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=filas[0])
            escritor.writeheader()
            escritor.writerows(filas)
    (SALIDA / "metrics_summary.json").write_text(json.dumps(tablas, indent=2), encoding="utf8")
    return tablas


def distancias(puntos):
    return [euclidean_distance(puntos[0].coords, p.coords) for p in puntos[1:]]

def graficar(tablas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    ruta = SALIDA / "figures"
    ruta.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    azul, naranja, verde, gris = "#0072B2", "#D55E00", "#008461", "#495361"
    estilos = {"Lineal": (gris, "s--", "Fuerza bruta"), "random": (naranja, "^:", "Aleatorio"),
               "max_variance": (azul, "o-", "Máx. varianza"),
               "bloque": (verde, "x-.", "Máx. varianza · hoja 8")}

    def guardar(fig, nombre):
        for ext in ("png", "pdf"):
            fig.savefig(ruta / f"{nombre}.{ext}", dpi=300, bbox_inches="tight",
                        pad_inches=.16, facecolor="white")
        plt.close(fig)

    def curvas(nombre, paneles, eje, log=False):
        fig, ejes = plt.subplots(1, 2, figsize=(11, 4.8))
        fig.subplots_adjust(bottom=.26, wspace=.32)
        for ax, (titulo, filas, campo, unidad) in zip(ejes, paneles):
            for metodo, (color, estilo, etiqueta) in estilos.items():
                serie = [f for f in filas if f["metodo"] == metodo]
                if serie:
                    ax.plot([f[eje] for f in serie], [f[campo] for f in serie],
                            estilo, color=color, label=etiqueta, markersize=5)
            if campo == "altura":
                ax.plot([f[eje] for f in serie], [f["referencia"] for f in serie],
                        "--", color=gris, label="⌊log₂ n⌋")
            if eje == "n":
                ax.set_xscale("log")
                ax.set_xticks([500, 1000, 2500, 5000, 10000, 20000],
                              ["500", "1 mil", "2,5 mil", "5 mil", "10 mil", "20 mil"])
                ax.minorticks_off()
            else:
                ax.set_xticks([d for d in DIM if d <= serie[-1][eje]])
            if log:
                ax.set_yscale("log")
            ax.set(title=titulo, ylabel=unidad, xlabel="Registros (n)" if eje == "n" else "Dimensiones")
            ax.grid(alpha=.2)
        fig.legend(*ejes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
        guardar(fig, nombre)

    for tipo, titulo in [("k", "5 vecinos"), ("r", "Rango · r = 0,1")]:
        for campo, unidad in [("evaluaciones", "Distancias por consulta"), ("ms", "Tiempo por consulta (ms)")]:
            curvas(f"escala_{tipo}_{campo}", [(f"{titulo} · {d}D",
                   [f for f in tablas["escala"] if f["tipo"] == tipo and f["d"] == d],
                   campo, unidad) for d in (2, 4)], "n", True)
    for campo, unidad in [("ms", "Tiempo (ms)"), ("evaluaciones", "Distancias calculadas"),
                          ("altura", "Altura en aristas")]:
        curvas("construccion_"+campo, [(f"Construcción · {d}D",
               [f for f in tablas["construccion"] if f["serie"] == "escala" and f["d"] == d],
               campo, unidad) for d in (2, 4)], "n", campo != "altura")
    filas = tablas["dimension"]
    curvas("dimension_poda", [("Puntos evaluados", filas, "evaluado_pct", "% del total"),
                              ("Puntos descartados por poda", filas, "ahorro_pct", "% del total")], "d")
    curvas("dimension_tiempo", [(titulo, [f for f in filas if f["d"] <= limite], "ms", "Tiempo por consulta (ms)")
                                for titulo, limite in [("5 vecinos · n = 5000", 32), ("Detalle hasta 12D", 12)]], "d")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for d, color in [(2, azul), (32, naranja)]:
        valores = distancias(generate_uniform(5000, d))
        media = sum(valores)/len(valores)
        a.hist([x/media for x in valores], bins=40, density=True, alpha=.7, color=color, label=f"{d}D")
    a.set(xlabel="Distancia / media", ylabel="Densidad", title="Distancias al registro 0")
    a.legend()
    b.plot(DIM, [f["razon"] for f in tablas["concentracion"]], "o-", color=azul)
    b.set(xticks=DIM, xlabel="Dimensiones", ylabel="σ / media", title="Dispersión relativa")
    guardar(fig, "concentracion")

    puntos = load_iris_2d(IRIS)
    arbol = VPTree(puntos)
    raiz = arbol.root

    def plano():
        fig, ax = plt.subplots(figsize=(10, 5.6))
        ax.set(aspect="equal", xlabel="Longitud del pétalo (cm)", ylabel="Ancho del pétalo (cm)")
        ax.grid(alpha=.15)
        return fig, ax

    def marcar(grupo, color, etiqueta, marca="o", tam=32):
        ax.scatter(*zip(*(p.coords for p in grupo)), c=color, label=etiqueta,
                   marker=marca, s=tam, alpha=.85, zorder=3)

    fig, ax = plano()
    for especie, color, marca in zip(("setosa", "versicolor", "virginica"), (azul, naranja, verde), "o^s"):
        marcar([p for p in puntos if p.label == especie], color, especie, marca)
    for nodo, estilo in zip((raiz, raiz.left, raiz.right), ("-", "--", ":")):
        ax.add_patch(Circle(nodo.vp.coords, nodo.mu, fill=False, ls=estilo, lw=2,
                            label=f"Pivote {nodo.vp.id}"))
        marcar([nodo.vp], "black", None, "*", 140)
    ax.autoscale_view()
    ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    guardar(fig, "iris_partitions_2d")

    fig, ax = plano()
    q, r = (4.6, 1.5), .4
    pares, info = arbol.range_query(q, r, True)
    ids = info["evaluated_ids"]
    marcar([p for p in puntos if p.id not in ids], "#999999", f"Podados ({150-len(ids)})", "x")
    marcar([p for p in puntos if p.id in ids], azul, f"Evaluados ({len(ids)})")
    marcar([p for _, p in pares], naranja, f"En rango ({len(pares)})", "D")
    ax.add_patch(Circle(q, r, fill=False, color=naranja, lw=2, label="Radio 0,4 cm"))
    ax.scatter(*q, marker="*", s=140, color="black", zorder=5, label="Consulta")
    ax.legend(loc="upper left", ncol=2, frameon=False)
    guardar(fig, "iris_pruning_example")

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(-.5, 2.5))

    def dibujar(nodo, x, y, salto):
        ax.text(x, y, f"ID {nodo.vp.id}\nμ = {nodo.mu:.3f} cm\nn = {nodo.size}",
                ha="center", va="center", bbox=dict(boxstyle="round,pad=.45", fc="#EDF6FC", ec=azul))
        if y:
            for hijo, signo in [(nodo.left, -1), (nodo.right, 1)]:
                destino = x + signo*salto
                ax.plot([x, destino], [y, y-1], color=gris, zorder=0)
                dibujar(hijo, destino, y-1, salto/2)

    dibujar(raiz, .5, 2, .25)
    guardar(fig, "iris_tree_structure")


if __name__ == "__main__":
    graficar(medir())
