# VPT para búsqueda por similitud en espacios métricos

Cristian Erick Cauna Anquise · Estructura de Datos Avanzadas

Universidad Nacional del Altiplano · Escuela Profesional de Ingeniería de Sistemas

## Material para la defensa

- [Diapositivas en PDF](slides/vpt_presentacion.pdf) y [fuente LaTeX Beamer](slides/vpt_presentacion.tex).
- [Presentación interactiva](slides/vpt_presentacion.html). Descarga el HTML y ábrelo en el navegador. Funciona sin conexión.
- [Código para imprimir en A4](impresion/codigo_vpt.pdf) y [fuente LaTeX](impresion/codigo_vpt.tex).
- [Ejemplo visual de poda](slides/vpt_visual.png), [gráficos](results/figures/) y [tablas experimentales](results/tables/).

Para recompilar las diapositivas, ejecuta `pdflatex vpt_presentacion.tex` dos veces desde `slides/`. Conserva la carpeta `results/figures/` con los gráficos vectoriales.

## Ejecución desde la raíz

Python 3.10 o superior. Solo los gráficos requieren Matplotlib. Una vez instalada la dependencia, todo funciona sin conexión.

```powershell
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.experiments
python demo.py --auto --quick-bench
python demo.py --quick-bench
```

En Windows, si la terminal muestra acentos incorrectos, usa `python -X utf8 demo.py --auto --quick-bench`.

## Organización y datos

- `data/iris.csv` contiene [Iris de Fisher, copia del repositorio de Seaborn](https://github.com/mwaskom/seaborn-data/blob/master/iris.csv). Se comprueban 150 filas, 50 por especie y cuatro medidas finitas en cm. Los IDs van de 0 a 149 en orden de archivo. En 2D se usa longitud y ancho del pétalo. En 4D se anteponen longitud y ancho del sépalo. La especie solo identifica los resultados y da color a la figura.
- `src/` contiene datos, métrica L2, fuerza bruta, árbol y experimentos. Las consultas reciben un punto o sus coordenadas y devuelven pares (distancia, punto) ordenados por distancia e ID, junto con un diccionario de métricas.
- `tests/` comprueba axiomas, estructura, casos límite, poda y coincidencia con búsqueda exhaustiva.
- `results/tables/` contiene cinco CSV. `results/metrics_summary.json` reúne las mismas tablas. `results/figures/` contiene PNG a 300 dpi y PDF vectoriales.

## Protocolo

Cada fila de búsqueda promedia 50 consultas. En Iris se muestrean sin reemplazo con semilla 42 y se incluye el registro consultado. Los datos uniformes usan semilla 42 y las consultas independientes usan 43. En escalabilidad se fija k = 5 o radio 0,1. En dimensión se fija k = 5. La concentración se calcula desde el registro 0 hacia los demás, con desviación poblacional.

La altura cuenta aristas desde la raíz. Los métodos random y max_variance usan hojas de un punto, y bloque usa máxima varianza con hasta ocho puntos por hoja. La selección usa semilla 42 y hasta 16 candidatos y 16 puntos de prueba. La construcción incluye esas distancias. Se conserva una rama ante dudas de redondeo en el umbral, sin ampliar el radio de aceptación.

El ahorro mide el porcentaje de puntos sin evaluar. Las ramas podadas cuentan subárboles descartados. En fuerza bruta los contadores del árbol se registran como cero. Para k vecinos la búsqueda lineal ordena todas las distancias. Los tiempos incluyen la ordenación de resultados y excluyen la construcción y la verificación. Varían con la carga del equipo. La ejecución se interrumpe si difiere algún par de la referencia.

## Defensa de 15 minutos

Dedica 2 minutos a L2 y el contraejemplo, 3 al pivote y la mediana, 3 a comparar ambas consultas, 4 a la traza y 3 al contraste 2D y 24D. En modo interactivo pulsa Intro para aceptar el ID 143, k = 5 y radio 0,6. Para una consulta externa escribe las cuatro medidas en orden de archivo con punto decimal. La traza muestra cada decisión sobre una rama existente. El ensayo rápido promedia 10 consultas.
