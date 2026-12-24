"""Paired simulations. Does transfer improve a new substrate with identical initial trials?"""
import json
from pathlib import Path
import numpy as np
from benchmark_bo_vs_grid import physical_lig_resistance_ohm_sq as measure
from bo_engine import LIGOptimizer

rules = [{"power_threshold":38, "min_speed":2200}]

def run(seed, carbon, prior=None):
    np.random.seed(seed)
    noise = np.random.default_rng(seed + 1000)
    model = LIGOptimizer(base_noise=.05)
    points = model.lhs_sample(n=15, seed=seed, constraints=rules)
    log = []
    for batch in range(4):
        if batch:
            model.fit(log, transfer_data=prior)
            points = model.suggest_batch(n=15, constraints=rules)
        assert len(points)==15
        for p,s in points:
            assert not model._violates(p,s,rules)
            log.append((float(p),float(s),measure(p,s,carbon,noise)))
    return log

if __name__ == '__main__':
    pairs=[]
    for seed in range(100,112):
        source=run(seed,69)
        prior=[(*x,float(np.exp(-8/20))) for x in source]
        cold=run(seed+500,61)
        transfer=run(seed+500,61,prior)
        assert cold[:15]==transfer[:15]
        pairs.append(dict(seed=seed,cold=cold,transfer=transfer))
        print(seed,flush=True)
    Path('data/paired_simulation.json').write_text(json.dumps(pairs))
