"""Run the benchmark and export a portable dashboard with no external services."""
from pathlib import Path
from math import ceil, comb
import argparse
import json
import numpy as np
from .models import generate, fit_models, geometry, ols, LO, HI
from .search import mrr, optimize

ROOT = Path(__file__).resolve().parents[1]


def metrics(y, pred):
    e = pred-y
    return dict(r2=float(1-e@e/np.sum((y-y.mean())**2)),
                rmse=float(np.sqrt(np.mean(e**2))), mae=float(abs(e).mean()),
                bias=float(e.mean()))


def shapley(fn, rows, background):
    """Exact interventional SHAP over all 16 coalitions on an empirical background."""
    d = rows.shape[1]
    masks = np.arange(1 << d)[:, None] & (1 << np.arange(d))
    mixed = np.where(masks[:, None, None, :], rows[:, None, :], background)
    value = fn(mixed.reshape(-1, d)).reshape(mixed.shape[:-1]).mean(2)
    phi = np.zeros_like(rows, dtype=float)
    for j in range(d):
        for s in range(1 << d):
            if not (s & (1 << j)):
                phi[:, j] += (value[s | (1 << j)]-value[s])/(d*comb(d-1, s.bit_count()))
    return value[0], phi


def experimental(out):
    data = np.loadtxt(ROOT/'data/grey_iron.csv', delimiter=',', skiprows=1)
    x, y = data[:, :3], data[:, 3]
    pred = np.zeros_like(y)
    # Hold out both speeds for one feed/radius combination together.
    for pair in np.unique(x[:, 1:], axis=0):
        test = (x[:, 1:] == pair).all(1)
        pred[test] = ols(x[~test], y[~test])(x[test])
    np.savetxt(out/'iron_predictions.csv', np.c_[data, pred, geometry(x)], delimiter=',',
               header='speed,feed,radius,measured,linear_oof,geometry', comments='', fmt='%.9g')
    return {'Grouped linear': metrics(y, pred), 'Geometry': metrics(y, geometry(x))}


def run(official=False):
    out = ROOT/'results'
    out.mkdir(exist_ok=True)
    features, target = generate()
    train, val, cal, test = np.split(np.random.default_rng(9).permutation(len(target)), [720, 900, 1020])
    models, weights = fit_models(features[train], target[train], official=official)
    validation = {k: metrics(target[val], fn(features[val])) for k, fn in models.items()}
    # Fixed before seeing test scores: the analytic hybrid powers the browser.
    fn = models['Hybrid']
    scores = abs(fn(features[cal])-target[cal])
    radius = float(np.sort(scores)[ceil(.90*(len(cal)+1))-1])
    x, y = features[test], target[test]
    preds = {k: fn_i(x) for k, fn_i in models.items()}
    bench = {k: metrics(y, pred) for k, pred in preds.items()}
    np.savetxt(out/'test_predictions.csv', np.column_stack([test, x, y, *preds.values()]),
               delimiter=',', header='index,speed,feed,depth,radius,actual,'+','.join(models),
               comments='', fmt='%.10g')
    base, phi = shapley(fn, x, features[train[:64]])
    np.testing.assert_allclose(base+phi.sum(1), fn(x), atol=1e-10)
    np.savetxt(out/'shap.csv', np.c_[test, base, phi], delimiter=',', fmt='%.10g',
               header='index,baseline,speed,feed,depth,radius', comments='')
    gradient = []
    for j, delta in enumerate((HI-LO)*.01):
        xp, xm = x.copy(), x.copy()
        xp[:, j] = np.minimum(HI[j], x[:, j]+delta)
        xm[:, j] = np.maximum(LO[j], x[:, j]-delta)
        gradient.append(float(np.mean(abs((fn(xp)-fn(xm))/(xp[:, j]-xm[:, j])))*delta))
    pop = optimize(fn)
    front = np.c_[pop, fn(pop), mrr(pop)]
    np.savetxt(out/'pareto.csv', front, delimiter=',', fmt='%.12g', comments='',
               header='speed,feed,depth,radius,ra_um,mrr_cm3_min')
    result = dict(validation=validation, test=bench, weights=weights.tolist(), interval=radius,
                  coverage=float(np.mean(abs(fn(x)-y) <= radius)), sensitivity=gradient,
                  importance=abs(phi).mean(0).tolist(), iron=experimental(out), front=front.tolist())
    payload = json.dumps(result, indent=2, allow_nan=False)
    (out/'metrics.json').write_text(payload+'\n', encoding='utf8')
    source = (ROOT/'dashboard/template.html').read_text(encoding='utf8')
    (ROOT/'index.html').write_text(source.replace('__RESULTS__', payload), encoding='utf8')
    for k, v in bench.items():
        print(k, *(round(z, 5) for z in v.values()))
    print('Grey iron:', result['iron'])
    print('90% half-width and coverage:', radius, result['coverage'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--xgboost', action='store_true', help='Include the official optional package')
    run(parser.parse_args().xgboost)
