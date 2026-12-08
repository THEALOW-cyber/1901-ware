"""Ablation experiment: fixed step size vs adaptive step size.

Run from the repository root:
    PYTHONPATH=. python experiments/ablation_adaptive_step.py

Result is recorded in experiments/ablation_result.json and discussed in
report/B_attack_method.md section 6.0. The adaptive variant was NOT merged
because it produced no meaningful improvement.
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
from model.model_wrapper import predict_fn
from src.data_utils import load_test_set

imgs, labels, ids = load_test_set(ROOT / 'data/test', (128, 128))

preds = predict_fn(np.stack(imgs))
eval_idx = [i for i in range(len(imgs)) if int(preds[i]) == int(labels[i])]
print('evaluable:', [ids[i] for i in eval_idx])


def attack(original, true_label, adaptive=False, seed=0, max_queries=1000,
           step_size=0.2, bisection_steps=8, ortho_step=0.02, ortho_trials=5,
           patience=60, target_l2_norm=0.05):
    rng = np.random.default_rng(seed)
    q = 0
    last_label = true_label

    def lab(im):
        nonlocal q, last_label
        q += 1
        last_label = int(predict_fn(im[None, ...].astype(np.float32))[0])
        return last_label

    scale = 1.0
    adv = None
    for _ in range(15):
        if q >= max_queries: break
        noise = rng.uniform(-1, 1, size=original.shape).astype(np.float32)
        cand = np.clip(original + scale * noise, 0, 1)
        if lab(cand) != true_label:
            adv = cand; break
        scale *= 1.2
    if adv is None:
        for _ in range(15):
            if q >= max_queries: break
            cand = rng.uniform(0, 1, size=original.shape).astype(np.float32)
            if lab(cand) != true_label:
                adv = cand; break
    if adv is None:
        return None

    best = adv.copy()
    best_l2 = float(np.linalg.norm(adv - original))
    step = step_size
    no_imp = 0
    norm_const = np.sqrt(np.prod(original.shape))
    while q < max_queries:
        delta = adv - original
        dn = float(np.linalg.norm(delta))
        if dn < 1e-12: break
        toward = np.clip(adv - step * delta, 0, 1)
        lt = lab(toward)
        if lt != true_label:
            adv = toward
            if adaptive:
                step = min(step * 1.1, 0.5)
        else:
            low, high = adv.copy(), toward.copy()
            low_l = last_label
            for _ in range(bisection_steps):
                if q >= max_queries: break
                mid = np.clip((low + high) / 2.0, 0, 1)
                ml = lab(mid)
                if ml != true_label:
                    low = mid; low_l = ml
                else:
                    high = mid
            adv = low
            if adaptive:
                step = max(step * 0.5, 0.01)
            accepted = False
            for _ in range(ortho_trials):
                if q >= max_queries: break
                dnow = adv - original
                dnn = float(np.linalg.norm(dnow))
                if dnn < 1e-12: break
                rd = rng.standard_normal(original.shape).astype(np.float32)
                par = (np.sum(rd * dnow) / dnn ** 2) * dnow
                orth = rd - par
                on = float(np.linalg.norm(orth))
                if on < 1e-12: continue
                side = np.clip(adv + ortho_step * dnn * (orth / on), 0, 1)
                if lab(side) != true_label:
                    adv = side; accepted = True; break
            if not accepted:
                no_imp += 1
        cl2 = float(np.linalg.norm(adv - original))
        if cl2 < best_l2 - 1e-8:
            best_l2 = cl2; best = adv.copy(); no_imp = 0
        if best_l2 / norm_const <= target_l2_norm: break
        if no_imp >= patience: break
    return q, best_l2 / norm_const


for adaptive in (False, True):
    print(f'=== adaptive={adaptive} ===')
    qs, ls = [], []
    t0 = time.time()
    for i in eval_idx:
        r = attack(imgs[i], int(labels[i]), adaptive=adaptive, seed=i)
        qs.append(r[0]); ls.append(r[1])
        print(f'  {ids[i]}: queries={r[0]} l2_norm={r[1]:.4f}')
    print(f'  MEAN queries={np.mean(qs):.0f} l2_norm={np.mean(ls):.4f}  ({time.time()-t0:.1f}s)')
