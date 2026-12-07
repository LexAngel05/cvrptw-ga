"""Corre los 4 métodos en una instancia y muestra resultados y rutas.

    python demo.py                 # C101_25, semilla 1
    python demo.py R101_25 5       # otra instancia / semilla
    python demo.py C1_2_1          # 200 clientes (~25 s)
"""
import random
import sys

from src.baselines import i1_best, random_search
from src.experiments import get_instance, load_bks
from src.ga import run_ga

name = sys.argv[1] if len(sys.argv) > 1 else "C101_25"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
inst = get_instance(name)
bks = float(load_bks()[name]["distance"])
print(f"\nInstancia {name}: {inst.n} clientes, capacidad Q={inst.Q:g}, K={inst.K} camiones, "
      f"mejor conocida = {bks}\n")

print("Corriendo I1 ...", flush=True)
i1 = i1_best(inst)
print("Corriendo GA (desde el azar) ...", flush=True)
ga = run_ga(inst, seed=seed)
print("Corriendo GA+I1 ...", flush=True)
rng = random.Random(seed)
initial = [i1.best_perm] + [rng.sample(inst.customers, inst.n) for _ in range(99)]
ga_i1 = run_ga(inst, seed=seed, initial=initial)
print("Corriendo busqueda aleatoria ...", flush=True)
rs = random_search(inst, ga.evals, seed=seed)

print(f"\n{'Metodo':<12}{'f':>12}{'distancia':>12}{'camiones':>10}{'gap %':>9}{'segundos':>10}")
for label, r in [("Aleatoria", rs), ("GA", ga), ("I1", i1), ("GA+I1", ga_i1)]:
    print(f"{label:<12}{r.best_f:>12.2f}{r.distance:>12.2f}{r.vehicles:>10}"
          f"{100 * (r.distance - bks) / bks:>9.1f}{r.seconds:>10.1f}")

print(f"\nRutas de GA+I1 (el mejor):")
for k, route in enumerate(ga_i1.routes, 1):
    print(f"  R{k:<3}= " + "-".join(map(str, [0, *route, 0])))

print("\nComo bajo el mejor f del GA (cada 100 generaciones):")
for gen in range(0, len(ga.history), 100):
    evals, f = ga.history[gen]
    print(f"  generacion {gen:>4}  evaluaciones {evals:>6}  mejor f = {f:.2f}")
