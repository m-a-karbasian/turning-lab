"""Small NumPy estimators. Each fit returns a vectorized prediction function."""
from itertools import combinations_with_replacement
import numpy as np

LO = np.array([60., .05, .2, .4])
HI = np.array([300., .30, 2., 1.2])


def generate(n=1200, seed=17):
    """Independent teaching simulation with geometric, speed and depth effects."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(LO, HI, (n, 4))
    v, f, a, r = x.T
    nominal = geometry(x) * (1 + .65 * np.exp(-(v - 60) / 64))
    nominal += .08 + .095 * a ** 1.45 * (v / 160) ** .4
    return x, nominal * np.exp(rng.normal(0, .07, n))


def geometry(x):
    return 1000 * x[:, 1] ** 2 / (32 * x[:, -1])


def basis(x):
    v, f, a, r = x.T
    g = geometry(x)
    s = (v - 180) / 120
    return np.column_stack([np.ones(len(x)), g, g*s, g*s**2, g*s**3, a, a*a, a*s])


def ols(x, y, quadratic=False):
    def features(z):
        cols = [np.ones(len(z)), *z.T]
        if quadratic:
            cols.extend(a*b for a, b in combinations_with_replacement(z.T, 2))
        return np.column_stack(cols)
    weights = np.linalg.lstsq(features(x), y, rcond=None)[0]
    return lambda z: features(z) @ weights


def neural(x, y, seed):
    """Two tanh layers, linear readout, full-batch Adam on standardized data."""
    rng = np.random.default_rng(seed)
    mean, std = x.mean(0), x.std(0)
    z = (x-mean)/std
    target = ((y-y.mean())/y.std())[:, None]
    params = []
    for i, j in [(4, 12), (12, 8), (8, 1)]:
        params.extend([rng.normal(size=(i, j)) / np.sqrt(i), np.zeros(j)])
    w, b, u, c, t, d = params
    m, v = [0.]*6, [0.]*6
    for k in range(1, 1601):
        h = np.tanh(z@w+b)
        q = np.tanh(h@u+c)
        e = (q@t+d-target)/len(z)
        g = (e@t.T)*(1-q*q)
        a = (g@u.T)*(1-h*h)
        grads = [z.T@a, a.sum(0), h.T@g, g.sum(0), q.T@e, e.sum(0)]
        for j, grad in enumerate(grads):
            m[j] = .9*m[j]+.1*grad
            v[j] = .999*v[j]+.001*grad**2
            params[j] -= .01*(m[j]/(1-.9**k))/(np.sqrt(v[j]/(1-.999**k))+1e-8)
    def predict(data):
        h = np.tanh(((data-mean)/std)@w+b)
        return (np.tanh(h@u+c)@t+d).ravel()*y.std()+y.mean()
    return predict


def svr(x, y):
    """Approximate epsilon-SVR via accelerated proximal steps on the signed dual."""
    z = (x-LO)/(HI-LO)
    def kernel(a):
        return np.exp(-1.6*np.maximum(0, (a*a).sum(1)[:, None]+(z*z).sum(1)-2*a@z.T))
    gram = kernel(z)
    step = 1/gram.sum(1).max()
    alpha = momentum = np.zeros(len(x))
    eps, cap = .08, 12.
    for k in range(1, 501):
        raw = momentum - step*(np.einsum('ij,j->i', gram, momentum)-y)
        # Dual feasibility: box constraint plus sum(alpha) = 0.
        low, high = raw.min()-eps*step, raw.max()+eps*step
        for _ in range(36):
            mid = (low+high)/2
            u = raw-mid
            new = np.clip(np.sign(u)*np.maximum(abs(u)-step*eps, 0), -cap, cap)
            if new.sum() > 0:
                low = mid
            else:
                high = mid
        momentum = new + (k-1)/(k+2)*(new-alpha)
        alpha = new
    free = (abs(alpha) > 1e-5) & (abs(alpha) < cap-1e-5)
    bias = np.median((y-gram@alpha-eps*np.sign(alpha))[free])
    return lambda a: kernel((a-LO)/(HI-LO))@alpha+bias


def tree(x, y, rng, depth, features, reg):
    """Exact squared-loss split gain with optional L2 leaf penalty."""
    n = len(x)
    leaf = y.sum()/(n+reg)
    if depth == 0 or n < 8:
        return leaf
    best = y.sum()**2/(n+reg)
    split = None
    for j in rng.choice(x.shape[1], features, replace=False):
        order = x[:, j].argsort()
        col = x[order, j]
        k = np.flatnonzero(col[:-1] < col[1:])+1
        k = k[(k >= 3) & (k <= n-3)]
        if not len(k):
            continue
        sums = y[order].cumsum()[k-1]
        scores = sums**2/(k+reg)+(y.sum()-sums)**2/(n-k+reg)
        idx = scores.argmax()
        if scores[idx] > best:
            best = scores[idx]
            split = j, (col[k[idx]-1]+col[k[idx]])/2
    if split is None:
        return leaf
    j, cut = split
    mask = x[:, j] <= cut
    return j, cut, *(tree(x[m], y[m], rng, depth-1, features, reg) for m in (mask, ~mask))


def apply(node, x):
    if not isinstance(node, tuple) or not len(x):
        return np.full(len(x), node if len(x) else 0.)
    j, cut, left, right = node
    mask = x[:, j] <= cut
    out = np.empty(len(x))
    out[mask] = apply(left, x[mask])
    out[~mask] = apply(right, x[~mask])
    return out


def ensemble(x, y, seed, boost=False):
    rng = np.random.default_rng(seed)
    trees = []
    start = y.mean() if boost else 0.
    rate = .12 if boost else 1/48
    residual = y-start
    for _ in range(100 if boost else 48):
        if boost:
            node = tree(x, residual, rng, 4, 4, 1.)
            residual -= rate*apply(node, x)
        else:
            ids = rng.integers(len(x), size=len(x))
            node = tree(x[ids], y[ids], rng, 12, 3, 0.)
        trees.append(node)
    return lambda z: start+rate*sum(apply(t, z) for t in trees)


def fit_models(x, y, seed=42, official=False):
    weights = np.linalg.lstsq(basis(x), y, rcond=None)[0]
    models = {'Geometry': geometry, 'Linear': ols(x, y), 'Quadratic': ols(x, y, True),
              'Random forest': ensemble(x, y, seed), 'RBF SVR': svr(x, y),
              'L2 boosted trees': ensemble(x, y, seed, True), 'MLP 12-8': neural(x, y, seed),
              'Hybrid': lambda z: basis(z)@weights}
    if official:
        from xgboost import XGBRegressor
        models['XGBoost'] = XGBRegressor(n_estimators=160, max_depth=4, learning_rate=.08,
                                          random_state=seed, n_jobs=1).fit(x, y).predict
    return models, weights
