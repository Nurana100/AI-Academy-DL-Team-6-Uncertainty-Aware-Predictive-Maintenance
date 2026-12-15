"""Summarize frozen predictions and baseline validation logs from a Git revision.
No model training or test-set tuning. Run from the repository root.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
import numpy as np


def git(*args):
    return subprocess.check_output(['git', *args])


def scores(y, pred):
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    if y.shape != pred.shape or not y.size or not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError('Invalid prediction/target arrays')
    e = pred - y
    rmse = float(np.sqrt(np.mean(e**2)))
    nasa = float(np.expm1(np.where(e < 0, -e/13, e/10)).sum())
    if not np.isfinite([rmse, nasa]).all():
        raise ValueError('Nonfinite metrics')
    return rmse, nasa, y.size


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ref', default='origin/main')
    ap.add_argument('--out', default='runs/models_summary')
    a = ap.parse_args()
    rev = git('rev-parse', a.ref).decode().strip()
    files = set(git('ls-tree', '-r', '--name-only', rev, '--', 'runs').decode().splitlines())
    rows = []
    for model in ['point_tcn', 'lstm', 'gradient_boosting']:
        for fd in ['FD001', 'FD002', 'FD003', 'FD004']:
            reference_test_y = None
            for seed in range(42, 47):
                stem = f'{fd}_seed{seed}'
                for split in ['test', 'validation']:
                    path = f'runs/{model}/{stem}{"_val" if split == "validation" else ""}.npz'
                    if path in files:
                        with np.load(io.BytesIO(git('show', f'{rev}:{path}')), allow_pickle=False) as d:
                            rmse, nasa, n = scores(d['y_true'], d['mean'])
                            if split == 'test':
                                y = np.asarray(d['y_true']).reshape(-1)
                                if reference_test_y is not None and not np.array_equal(y, reference_test_y):
                                    raise ValueError(f'Test targets differ between seeds: {path}')
                                reference_test_y = y.copy()
                    elif split == 'validation' and model != 'point_tcn':
                        path = f'runs/{model}_validation/{stem}_metrics.json'
                        if path not in files:
                            continue
                        d = json.loads(git('show', f'{rev}:{path}'))
                        rmse = float(d['best_val_rmse'] if model == 'lstm' else d['val_rmse'])
                        nasa = float(d['val_nasa_score'])
                        n = ''
                        if not np.isfinite([rmse, nasa]).all():
                            raise ValueError(f'Nonfinite metrics: {path}')
                    else:
                        continue
                    rows.append(dict(model=model, subset=fd, split=split, seed=seed, rmse=rmse, nasa_score=nasa, n_samples=n, source=path, revision=rev))
    summary = []
    for model in ['point_tcn', 'lstm', 'gradient_boosting']:
        for fd in ['FD001', 'FD002', 'FD003', 'FD004']:
            for split in ['test', 'validation']:
                r = [x for x in rows if (x['model'], x['subset'], x['split']) == (model, fd, split)]
                n = len(r)
                def stat(key, std=False):
                    if not n or (std and n < 2):
                        return ''
                    vals = [x[key] for x in r]
                    return float(np.std(vals, ddof=1) if std else np.mean(vals))
                summary.append(dict(model=model, subset=fd, split=split, n_seeds=n, seeds=' '.join(str(x['seed']) for x in r), rmse_mean=stat('rmse'), rmse_std=stat('rmse', True), nasa_mean=stat('nasa_score'), nasa_std=stat('nasa_score', True), revision=rev))
    if not rows:
        raise ValueError('No matching files found')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [('per_seed.csv', rows), ('summary.csv', summary)]:
        with (out / name).open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader(); w.writerows(data)
    print(f'Revision: {rev}; std uses ddof=1; blank = unavailable')
    for r in summary:
        if r['n_seeds']:
            print(f"{r['model']:18} {r['subset']} {r['split']:10} n={r['n_seeds']} RMSE={r['rmse_mean']:.4f} NASA={r['nasa_mean']:.4f}")
        else:
            print(f"{r['model']:18} {r['subset']} {r['split']:10} MISSING")
    print('Saved:', out / 'per_seed.csv', out / 'summary.csv')

if __name__ == '__main__':
    main()
