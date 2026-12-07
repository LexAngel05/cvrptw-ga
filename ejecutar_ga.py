"""Corre el algoritmo genetico y muestra cada generacion en vivo (para el video).

    python ejecutar_ga.py                  # R101_25, 1000 generaciones, semilla 1
    python ejecutar_ga.py C1_2_1 1000 7    # instancia, generaciones, semilla
"""
import sys

from src.experiments import get_instance, load_bks
from src.ga import run_ga
from src.objective import evaluate

name = sys.argv[1] if len(sys.argv) > 1 else "R101_25"
gens = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
inst = get_instance(name)
bks = float(load_bks()[name]["distance"])

print(f"Algoritmo genetico - CVRPTW - instancia {name} ({inst.n} clientes)")
print(f"Poblacion 100, {gens} generaciones, torneo k=3, OX 0.9, inversion 0.2, swap 0.2, 2 elites")
print(f"K={inst.K} camiones, capacidad {inst.Q:.0f}, semilla {seed}, mejor conocida {bks}\n")
print(f"{'generacion':>10}{'evaluaciones':>14}{'mejor f':>12}{'camiones':>10}")


def show(gen, evals, best_f, best_perm):
    trucks = len(evaluate(inst, best_perm)[1])
    print(f"{gen:>10}{evals:>14}{best_f:>12.2f}{trucks:>10}", flush=True)


r = run_ga(inst, generations=gens, seed=seed, on_generation=show)

print("\nMejor individuo (lista):", " ".join(map(str, r.best_perm)))
print("Rutas:")
for i, route in enumerate(r.routes, 1):
    print(f"  camion {i}: " + "-".join(map(str, [0, *route, 0])))
print(f"\nUltima generacion: {gens} | mejor f = {r.best_f:.2f} | distancia {r.distance:.2f} | "
      f"camiones {r.vehicles} (K={inst.K}) | gap {100 * (r.distance - bks) / bks:.1f}%")
print(f"Evaluaciones {r.evals} | tiempo {r.seconds:.1f}s")
