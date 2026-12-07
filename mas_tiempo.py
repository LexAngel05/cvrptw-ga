"""Corre solo el GA (desde el azar) con mas generaciones para ver cuanto sigue bajando.

    python mas_tiempo.py                    # C1_2_1, 10000 generaciones, semilla 1
    python mas_tiempo.py R101_25 20000 3    # instancia, generaciones, semilla
"""
import sys

from src.experiments import get_instance, load_bks
from src.ga import run_ga

name = sys.argv[1] if len(sys.argv) > 1 else "C1_2_1"
gens = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
inst = get_instance(name)
bks = float(load_bks()[name]["distance"])

print(f"\nGA en {name} con {gens} generaciones (K={inst.K}, mejor conocida={bks}). Espera...", flush=True)
r = run_ga(inst, generations=gens, seed=seed)

print(f"\n{'generacion':>10}{'evaluaciones':>14}{'mejor f':>14}")
for g in range(0, gens + 1, max(1, gens // 20)):
    evals, f = r.history[g]
    print(f"{g:>10}{evals:>14}{f:>14.2f}")

print(f"\nFinal: f={r.best_f:.2f}  distancia={r.distance:.2f}  camiones={r.vehicles}  "
      f"gap={100 * (r.distance - bks) / bks:.1f}%  tiempo={r.seconds:.0f}s")
