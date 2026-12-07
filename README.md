# Ruteo de reparto con horarios (CVRPTW) con un algoritmo genético

ICC390 Cómputo Evolutivo, CETYS Universidad. Proyecto final de Angel Amaya y Raúl Solís.

Cada solución es una lista de clientes (una permutación). Un decodificador la corta en camiones sin pasarse de la capacidad ni de los horarios, y se califica con

```
f = distancia total + 1000 × (camiones por encima de K)      (menor es mejor)
```

Se compara el algoritmo genético contra una búsqueda aleatoria con el mismo número de evaluaciones y contra la heurística I1 de Solomon (1987).

## Requisitos

Python 3.10 o más nuevo.

```
pip install -r requirements.txt
```

## Cómo ejecutarlo

Todos los comandos se corren desde la carpeta del proyecto.

| Qué | Comando |
|---|---|
| Ver el GA generación por generación | `python ejecutar_ga.py` (R101_25, 1000 generaciones, semilla 1) |
| Otra instancia, generaciones y semilla | `python ejecutar_ga.py C1_2_1 1000 7` |
| Los 4 métodos en una instancia | `python demo.py R101_25 1` |
| El GA con más generaciones | `python mas_tiempo.py C1_2_1 10000 1` |
| Pruebas (hoja a mano y soluciones de SINTEF) | `python -m unittest -v` |
| Experimento completo (30 semillas × 6 instancias) | `python -m src.experiments run` |
| Tablas, pruebas estadísticas y gráficas | `python -m src.experiments summary` |
| Barrido de parámetros | `python -m src.experiments sweep --instances C101_25 R101_25 RC101_25` |

Instancias disponibles: `C101_25`, `R101_25`, `RC101_25` (25 clientes, Solomon) y `C1_2_1`, `R1_2_1`, `RC1_2_1` (200 clientes, Gehring y Homberger). También está `cvrptw_ga_colab.ipynb` para correrlo en Google Colab.

## Estructura

| Archivo | Qué hace |
|---|---|
| `src/instance.py` | Lee las instancias y calcula la matriz de distancias |
| `src/decoder.py` | Decodificador: lista de clientes → rutas |
| `src/objective.py` | Distancia total y f |
| `src/operators.py` | Torneo, cruce OX, inversión y swap |
| `src/ga.py` | El algoritmo genético |
| `src/baselines.py` | Búsqueda aleatoria e I1 de Solomon |
| `src/experiments.py` | Corridas en paralelo, estadística y gráficas |
| `tests/` | La hoja a mano como pruebas y la reproducción de las soluciones de SINTEF |
| `data/` | Instancias de SINTEF y mejores soluciones conocidas (`bks.csv`) |
| `results/` | Resultados del experimento (CSV y gráficas) |

## Parámetros del GA

Población 100, 1000 generaciones, torneo k = 3, cruce OX con probabilidad 0.9, inversión 0.2, swap 0.2 y 2 élites: 98,100 evaluaciones por corrida. La variante GA+I1 mete la solución de I1 como uno de los 100 individuos iniciales.

## Resultados (mediana de f en 30 semillas)

| Instancia | Aleatoria | GA | I1 | GA+I1 |
|---|---|---|---|---|
| C101 (25) | 5,561 | 1,295 | 211.6 | 211.6 |
| R101 (25) | 4,939 | 650 | 701.8 | 640.3 |
| RC101 (25) | 7,016 | 2,540 | 484.3 | 475.5 |
| C1_2_1 (200) | 101,342 | 35,777 | 2,973.7 | 2,973.7 |
| R1_2_1 (200) | 105,698 | 35,490 | 9,099.0 | 8,868.0 |
| RC1_2_1 (200) | 107,311 | 34,894 | 7,674.1 | 7,637.2 |

El GA le gana a la búsqueda aleatoria en las 6 instancias. Desde el azar no alcanza a I1, pero sembrado con I1 la mejora en 4 de 6 y empata en las otras 2.

## Datos

Instancias y mejores soluciones conocidas de SINTEF: https://www.sintef.no/projectweb/top/vrptw/
