"""
SpOC 2 - Quantum Communications Constellations
Zgjidhës multi-objektiv (SMS-EMOA me batch paralel) me evaluator të shpejtë të vektorizuar.
Maksimizon direkt hipervolumin e frontit (max. 100 zgjidhje), me pikën referente fikse [1.2, 1.4].

Përgatitja (në dosjen ku ekzekutohet):
    ./data/spoc2/constellations/rovers.txt        (skedari me 100 rover-at)
    udp.py                                         (kodi "Evaluation code" nga optimize.esa.int)
    pip install numpy scipy pykep sgp4 networkx seaborn matplotlib

Verifikimi i evaluatorit të shpejtë kundrejt origjinalit (BËJE FILLIMISHT):
    python solver.py --udp udp.py --verify 5

Ekzekutimi:
    python solver.py --udp udp.py --minutes 120 --out submission.json
Vazhdim nga një dërgesë e mëparshme:
    python solver.py --udp udp.py --minutes 120 --seed-file submission.json --out submission2.json
"""
import argparse, importlib.util, json, time, builtins, shutil, os

_LOG = None
_SNAP = {"t": 0.0, "n": 0}


def print(*args, **kw):
    """Si print, por e shkruan edhe në skedarin e logut (me kohë), që scores të mos humbin."""
    builtins.print(*args, **kw)
    if _LOG:
        try:
            with open(_LOG, "a") as f:
                f.write(time.strftime("%H:%M:%S ") + " ".join(str(x) for x in args) + "\n")
        except Exception:
            pass
import numpy as np
from multiprocessing import Pool
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

MAX_SOL = 100
SIG = [-3.5, -0.6]                  # log10 i hapit të mutacionit (ngushtohet në fazën e rafinimit)
REF = np.array([1.2, 1.4])          # pika referente e UDP-së (combine_scores)
_udp = None


# ============================================================ evaluator i shpejtë
def epoch_eval(P, n1, eta1, eta2, LOS, eps_z, n_rov, n_mot):
    """Ekuivalent i vektorizuar i build_graph + average_shortest_path për një epokë.
    P: (N,3) pozicione [walker1, walker2, motherships, rovers]. Kthen (avg_path, d_min)."""
    np.seterr(divide='ignore', invalid='ignore')
    N = P.shape[0]
    diff = P[None, :, :] - P[:, None, :]                  # [i,j] = r_j - r_i
    d = np.sqrt(np.einsum('ijk,ijk->ij', diff, diff))
    safe = d >= 1e-6
    ds = np.where(safe, d, 1.0)
    nsq = np.einsum('ik,ik->i', P, P)[:, None]
    dp = np.einsum('ijk,ik->ij', diff, P)
    h1 = dp / ds
    arg = nsq - h1 * h1
    los = np.where(safe, np.where(arg > 1e-6, np.sqrt(np.maximum(arg, 0.0)), 0.0), np.sqrt(nsq))
    cosz = np.where(safe, dp / (ds * np.sqrt(nsq)), 0.0)

    link = np.tri(N, k=-1, dtype=bool) & ((los >= LOS) | (cosz > 0))
    if not link.any():
        return 1e4, np.inf
    d_min = float(d[link].min())

    etaj = np.where(np.arange(N) < n1, eta1, eta2)[None, :]
    w = -np.log(etaj) + 2.0 * np.log(np.where(link, ds, 1.0))
    w = np.where(w < 0, 1e3, w)
    add = 1.0 / np.sin(np.pi / 2 - np.arccos(np.clip(cosz, -1.0, 1.0)))
    wr = np.where(cosz >= eps_z, w + add, 0.0)
    rows = (np.arange(N) >= N - n_rov)[:, None]
    w = np.where(rows, wr, w)
    low = np.where(link, w, 0.0)
    adj = low + low.T

    src = np.arange(N - n_rov - n_mot, N - n_rov)
    dist = dijkstra(csr_matrix(adj), directed=True, indices=src)[:, N - n_rov:]
    dist = np.where(np.isfinite(dist), dist, 1e4)
    return float(dist.sum() / (n_mot * n_rov)), d_min


def fast_fitness(udp, x, early=True):
    """Ekuivalent me udp.fitness(x) por shumë më i shpejtë. Kthen [f1, f2, c1, c2]."""
    x = list(x)
    rid = np.array(x[-4:]).astype(int)
    lam, phi = udp.lambdas[rid], udp.phis[rid]
    c1, _ = udp.get_rover_constraint(lam, phi)
    if early and c1 > 0:                       # kufizim i lirë për t'u kontrolluar
        return [10.0, 10.0, c1, 1e3]
    walker1, walker2 = udp.construct_walkers(x)
    eta1, eta2 = x[4], x[9]
    N1, N2 = int(x[10]) * int(x[11]), int(x[13]) * int(x[14])
    cum_pos = udp.construct_pos(walker1, walker2, udp.construct_rover_pos(lam, phi))
    f1, dmin_all = 0.0, np.inf
    for ep in range(1, udp.n_epochs):
        a, dm = epoch_eval(cum_pos[:, ep, :], N1, eta1, eta2, udp.LOS, udp.eps_z,
                           udp.n_rovers, udp.n_motherships)
        f1 += a
        dmin_all = min(dmin_all, dm)
    f1 /= (udp.n_epochs - 1)
    f2 = eta1 * N1 + eta2 * N2
    return [f1 / 34, f2 / 100000, c1, udp.get_sat_constraint(dmin_all)]


# ================================================================ UDP / workers
def load_udp_class(path):
    spec = importlib.util.spec_from_file_location("spoc2_udp", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for _, obj in vars(mod).items():
        if isinstance(obj, type) and hasattr(obj, "fitness") and obj.__module__ == mod.__name__:
            return obj
    raise RuntimeError("Nuk u gjet klasa UDP.")


def _init_worker(path):
    global _udp
    _udp = load_udp_class(path)()


def _eval(x):
    """(f1, f2, shkelja e kufizimeve e normalizuar). Shkelja = 0 nëse e lejueshme."""
    try:
        f1, f2, c1, c2 = fast_fitness(_udp, x)
    except Exception:
        return 10.0, 10.0, 1e3
    viol = max(0.0, c1) / 3000.0 + max(0.0, c2) / 50.0
    if not (np.isfinite(f1) and np.isfinite(f2) and np.isfinite(viol)):
        return 10.0, 10.0, 1e3
    return float(f1), float(f2), float(viol)


def total_viol(R):
    """Shkelja totale: kufizimet + mospërfshirja në kutinë e pikës referente."""
    return R[:, 2] + np.maximum(0, R[:, 0] - REF[0]) + np.maximum(0, R[:, 1] - REF[1])


# ============================================================== Pareto / HV (2D)
def hv2d(F, ref=REF):
    if len(F) == 0:
        return 0.0
    p = F[np.argsort(F[:, 0])]
    hv, best = 0.0, ref[1]
    for f1, f2 in p:
        if f1 >= ref[0]:
            break
        if f2 < best:
            hv += (ref[0] - f1) * (best - f2)
            best = f2
    return hv


def nondominated(F):
    keep = np.ones(len(F), dtype=bool)
    for i in range(len(F)):
        if keep[i]:
            dom = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
            if dom.any():
                keep[i] = False
    return keep


def prune_by_hv(X, F, k=MAX_SOL):
    """F supozohet jo-dominuar. Heq kontributin më të vogël në HV (formulë e saktë 2D)."""
    while len(X) > k:
        o = np.argsort(F[:, 0]); X, F = X[o], F[o]
        right = np.append(F[1:, 0], REF[0])
        up = np.insert(F[:-1, 1], 0, REF[1])
        c = (right - F[:, 0]) * (up - F[:, 1])
        j = int(np.argmin(c))
        X, F = np.delete(X, j, axis=0), np.delete(F, j, axis=0)
    return X, F


def prune_by_crowding(X, F, k=MAX_SOL):
    """Prerja e NSGA-II: heq pikën me distancën më të vogël të grumbullimit (crowding distance)."""
    while len(X) > k:
        o = np.argsort(F[:, 0]); X, F = X[o], F[o]
        rng1 = max(F[:, 0].max() - F[:, 0].min(), 1e-12); rng2 = max(F[:, 1].max() - F[:, 1].min(), 1e-12)
        cd = np.full(len(F), np.inf)
        cd[1:-1] = (F[2:, 0] - F[:-2, 0]) / rng1 + (F[:-2, 1] - F[2:, 1]) / rng2
        j = int(np.argmin(cd))
        X, F = np.delete(X, j, axis=0), np.delete(F, j, axis=0)
    return X, F


# ================================================================== operatorët
def repair(x, lb, ub, is_int):
    y = np.clip(x, lb, ub)
    y[is_int] = np.round(y[is_int])
    return y


def mutate(x, lb, ub, is_int, log_dim, rng):
    y = x.copy()
    d = len(x)
    sigma = 10 ** rng.uniform(SIG[0], SIG[1])
    k = max(1, rng.binomial(d, 2.0 / d))
    for j in rng.choice(d, size=k, replace=False):
        span = ub[j] - lb[j]
        if is_int[j]:
            if rng.random() < (0.15 if SIG[0] < -4 else 0.15) and SIG[1] > -2:
                y[j] = rng.integers(int(lb[j]), int(ub[j]) + 1)
            else:
                y[j] += rng.choice([-1, 1]) * rng.integers(1, max(2, int(0.05 * span)) + 1)
        elif log_dim[j]:                       # eta: shkallë logaritmike
            y[j] = y[j] * np.exp(rng.normal() * sigma * 8)
        else:
            y[j] += rng.normal() * sigma * span
    return repair(y, lb, ub, is_int)


def de_child(front, parent, lb, ub, is_int, log_dim, rng):
    if len(front) < 4:
        return mutate(parent, lb, ub, is_int, log_dim, rng)
    a, b, c = front[rng.choice(len(front), 3, replace=False)]
    Fm, CR = rng.uniform(0.3, 0.9), rng.uniform(0.2, 0.9)
    mask = rng.random(len(parent)) < CR
    mask[rng.integers(len(parent))] = True
    return repair(np.where(mask, a + Fm * (b - c), parent), lb, ub, is_int)


# ============================================ CMA-ES i vogël + rafinim i bazuar në HV
class MiniCMA:
    """CMA-ES standard (rank-one + rank-mu) në kutinë [0,1]^n, pa varësi të jashtme."""
    def __init__(self, x0, sigma, popsize, rng):
        n = len(x0); self.n, self.rng = n, rng
        self.mean, self.sigma, self.lam = x0.astype(float).copy(), sigma, popsize
        mu = popsize // 2; self.mu = mu
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.pc, self.ps = np.zeros(n), np.zeros(n)
        self.C, self.B, self.D = np.eye(n), np.eye(n), np.ones(n)
        self.chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.gen = 0

    def ask(self):
        Y = (self.rng.standard_normal((self.lam, self.n)) * self.D) @ self.B.T
        X = np.clip(self.mean + self.sigma * Y, 0.0, 1.0)
        self.X = X
        return X

    def tell(self, vals):
        n = self.n
        idx = np.argsort(vals)[: self.mu]
        Ysel = (self.X[idx] - self.mean) / self.sigma
        ym = self.w @ Ysel
        self.mean = self.mean + self.sigma * ym
        invsq = self.B @ np.diag(1.0 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * (invsq @ ym)
        self.gen += 1
        hsig = (np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chiN
                < 1.4 + 2 / (n + 1))
        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * ym
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * (Ysel.T * self.w) @ Ysel)
        self.C = (self.C + self.C.T) / 2
        self.sigma = min(0.3, self.sigma * np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1)))
        D2, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(D2, 1e-20))


def int_sweep(pool, X, F, lb, ub, is_int, t_end):
    """Kërkim i plotë: për çdo pikë të frontit provon ÇDO vlerë të çdo variable të plotë (S,P,F, 4 rover-at),
    një nga një (~450 vlerësime për pikë). Gjithë të lejueshmet futen në front."""
    ints = np.where(is_int)[0]
    for base in [x.copy() for x in X[np.argsort(F[:, 0])]]:
        if time.time() >= t_end:
            break
        cands = []
        for j in ints:
            for v in range(int(lb[j]), int(ub[j]) + 1):
                if v != int(round(base[j])):
                    y = base.copy(); y[j] = v; cands.append(y)
        R = np.array(pool.map(_eval, cands, chunksize=8))
        ok = total_viol(R) <= 0
        if ok.any():
            Xn = np.vstack([X, np.array(cands)[ok]]); Fn = np.vstack([F, R[ok][:, :2]])
            nd = nondominated(Fn); Xn, Fn = Xn[nd], Fn[nd]
            _, idx = np.unique(np.round(Fn, 10), axis=0, return_index=True)
            X, F = prune_by_hv(Xn[idx], Fn[idx])
    return X, F


def transplant(pool, X, F, lb, ub, is_int, t_end, rng, n_samples=6000):
    """Kryqëzim blloqesh midis pikave të frontit: rover-at (16:20), konstelacioni 1 (0:5 + 10:13)
    ose konstelacioni 2 (5:10 + 13:16) i një pike kopjohet te një pikë tjetër. Çifte të zgjedhura rastësisht."""
    if X.shape[1] != 20 or len(X) < 2:
        return X, F
    blocks = [np.arange(16, 20), np.r_[0:5, 10:13], np.r_[5:10, 13:16]]
    cands = []
    for _ in range(n_samples):
        i, j = rng.choice(len(X), 2, replace=False)
        y = X[i].copy(); b = blocks[rng.integers(3)]
        y[b] = X[j][b]
        cands.append(y)
    done = 0
    while done < len(cands) and time.time() < t_end:
        chunk = cands[done:done + 800]; done += 800
        R = np.array(pool.map(_eval, chunk, chunksize=8))
        ok = total_viol(R) <= 0
        if ok.any():
            Xn = np.vstack([X, np.array(chunk)[ok]]); Fn = np.vstack([F, R[ok][:, :2]])
            nd = nondominated(Fn); Xn, Fn = Xn[nd], Fn[nd]
            _, idx = np.unique(np.round(Fn, 10), axis=0, return_index=True)
            X, F = prune_by_hv(Xn[idx], Fn[idx])
    return X, F



def triple_moves(pool, X, F, lb, ub, is_int, t_end, rng, per_point=120):
    """Ndërron (S,P,F) të një konstelacioni me kombinim të rastësishëm; në gjysmën e rasteve rishkallëzon
    eta që kostoja eta*S*P të mbetet e njëjtë (gjeometri tjetër, kosto e njëjtë)."""
    if X.shape[1] != 20:
        return X, F
    cands = []
    for base in X:
        for _ in range(per_point):
            y = base.copy()
            c = int(rng.integers(2)); o = 10 + 3 * c; e = 4 + 5 * c
            old = y[o] * y[o + 1]
            for k in range(3):
                y[o + k] = rng.integers(int(lb[o + k]), int(ub[o + k]) + 1)
            if rng.random() < 0.5:
                y[e] = np.clip(y[e] * old / (y[o] * y[o + 1]), lb[e], ub[e])
            cands.append(y)
    done = 0
    while done < len(cands) and time.time() < t_end:
        chunk = cands[done:done + 1000]; done += 1000
        R = np.array(pool.map(_eval, chunk, chunksize=8))
        ok = total_viol(R) <= 0
        if ok.any():
            Xn = np.vstack([X, np.array(chunk)[ok]]); Fn = np.vstack([F, R[ok][:, :2]])
            nd = nondominated(Fn); Xn, Fn = Xn[nd], Fn[nd]
            _, idx = np.unique(np.round(Fn, 10), axis=0, return_index=True)
            X, F = prune_by_hv(Xn[idx], Fn[idx])
    return X, F



import itertools
_ROV = {}


def epoch_dist_matrix(P, n1, eta1, eta2, LOS, eps_z, n_rov, n_mot):
    # si epoch_eval, por kthen matricën (n_mot x n_rov) të kostove të shtegut (1e4 nëse nuk arrihet)
    np.seterr(divide='ignore', invalid='ignore')
    N = P.shape[0]
    diff = P[None, :, :] - P[:, None, :]
    d = np.sqrt(np.einsum('ijk,ijk->ij', diff, diff))
    safe = d >= 1e-6
    ds = np.where(safe, d, 1.0)
    nsq = np.einsum('ik,ik->i', P, P)[:, None]
    dp = np.einsum('ijk,ik->ij', diff, P)
    h1 = dp / ds
    arg = nsq - h1 * h1
    los = np.where(safe, np.where(arg > 1e-6, np.sqrt(np.maximum(arg, 0.0)), 0.0), np.sqrt(nsq))
    cosz = np.where(safe, dp / (ds * np.sqrt(nsq)), 0.0)
    link = np.tri(N, k=-1, dtype=bool) & ((los >= LOS) | (cosz > 0))
    if not link.any():
        return np.full((n_mot, n_rov), 1e4)
    etaj = np.where(np.arange(N) < n1, eta1, eta2)[None, :]
    w = -np.log(etaj) + 2.0 * np.log(np.where(link, ds, 1.0))
    w = np.where(w < 0, 1e3, w)
    add = 1.0 / np.sin(np.pi / 2 - np.arccos(np.clip(cosz, -1.0, 1.0)))
    wr = np.where(cosz >= eps_z, w + add, 0.0)
    rows = (np.arange(N) >= N - n_rov)[:, None]
    w = np.where(rows, wr, w)
    low = np.where(link, w, 0.0)
    adj = low + low.T
    src = np.arange(N - n_rov - n_mot, N - n_rov)
    dist = dijkstra(csr_matrix(adj), directed=True, indices=src)[:, N - n_rov:]
    return np.where(np.isfinite(dist), dist, 1e4)


def _rover_data(udp):
    if 'D' not in _ROV:
        lam, phi = np.asarray(udp.lambdas), np.asarray(udp.phis)
        pos = np.stack([np.sin(lam) * np.cos(phi), np.cos(lam) * np.cos(phi), np.sin(phi)], 1)
        D = udp.R_p * np.arccos(np.clip(pos @ pos.T, -1.0, 1.0))
        np.fill_diagonal(D, np.inf)
        t = (udp.jds - udp.jds[0]) * 24 * 3600
        P3 = np.empty((len(lam), len(t), 3))
        for i, tt in enumerate(t):
            P3[:, i, 0] = udp.R_p * np.cos(lam) * np.cos(phi + udp.w_p * tt)
            P3[:, i, 1] = udp.R_p * np.cos(lam) * np.sin(phi + udp.w_p * tt)
            P3[:, i, 2] = udp.R_p * np.sin(lam)
        _ROV['D'], _ROV['P'] = D, P3
    return _ROV['D'], _ROV['P']


def rover_costs(udp, x):
    # kostoja mesatare e shtegut (mothership -> rover) për secilin nga 100 rover-at, për konstelacionin x
    D, P3 = _rover_data(udp)
    nr = P3.shape[0]
    w1, w2 = udp.construct_walkers(list(x))
    cum = udp.construct_pos(w1, w2, np.zeros((0, len(udp.jds), 3)))
    base = np.concatenate([cum, P3])
    n1 = int(x[10]) * int(x[11])
    C = np.zeros((udp.n_motherships, nr))
    for ep in range(1, udp.n_epochs):
        C += epoch_dist_matrix(base[:, ep, :], n1, x[4], x[9], udp.LOS, udp.eps_z, nr, udp.n_motherships)
    return C.mean(axis=0) / (udp.n_epochs - 1)


def oracle_candidates(udp, x, top_sets=4, K=45):
    x = np.array(x, float)
    D, _ = _rover_data(udp)
    c = rover_costs(udp, x)
    order = np.argsort(c)[:K]
    combos = np.array(list(itertools.combinations(order, 4)))
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    mind = np.min([D[combos[:, a], combos[:, b]] for a, b in pairs], axis=0)
    ok = mind >= udp._min_rover_dist + 1.0
    if not ok.any():
        return []
    good = combos[ok]
    sel = good[np.argsort(c[good].sum(axis=1))[:top_sets]]
    out = []
    for s_ in sel:
        y = x.copy(); y[16:20] = s_; out.append(y)
    return out


def _oracle_worker(x):
    try:
        return oracle_candidates(_udp, x)
    except Exception:
        return []


def rover_oracle_move(pool, X, F, t_end):
    # për çdo pikë të frontit: 4 rover-at më të mirë së bashku (respekton distancën >= 3000 km)
    outs = pool.map(_oracle_worker, list(X), chunksize=2)
    cands = [c for o in outs for c in o]
    done = 0
    while done < len(cands) and time.time() < t_end:
        chunk = cands[done:done + 1000]; done += 1000
        R = np.array(pool.map(_eval, chunk, chunksize=8))
        ok = total_viol(R) <= 0
        if ok.any():
            Xn = np.vstack([X, np.array(chunk)[ok]]); Fn = np.vstack([F, R[ok][:, :2]])
            nd = nondominated(Fn); Xn, Fn = Xn[nd], Fn[nd]
            _, idx = np.unique(np.round(Fn, 10), axis=0, return_index=True)
            X, F = prune_by_hv(Xn[idx], Fn[idx])
    return X, F


def oracle_check(udp_path):
    # kontroll: kostoja e parashikuar nga orakulli vs f1 e vërtetë për rover-at e një zgjidhjeje
    udp = load_udp_class(udp_path)()
    lb, ub = (np.array(b, float) for b in udp.get_bounds())
    is_int = np.zeros(len(lb), bool); is_int[-udp.get_nix():] = True
    rng = np.random.default_rng(0)
    xs = [np.array(udp.example(), float)]
    while len(xs) < 6:
        y = repair(rng.uniform(lb, ub), lb, ub, is_int)
        if fast_fitness(udp, y)[2] <= 0:
            xs.append(y)
    for x in xs:
        c = rover_costs(udp, x)
        pred = float(np.mean(c[x[16:20].astype(int)])) / 34
        true = fast_fitness(udp, x, early=False)[0]
        print(f"parashikuar f1={pred:.5f} | e vërtetë f1={true:.5f} | diff={abs(pred - true):.2e}")
        cand = oracle_candidates(udp, x)
        if cand:
            print("   orakulli sugjeron f1 =", round(fast_fitness(udp, cand[0], early=False)[0], 5))


def _keep(best, X, F):
    """Ruan versionin me hipervolumin më të madh (best-so-far): rafinimi nuk lejohet ta ulë rezultatin."""
    h = hv2d(F)
    if h > best[0] + 1e-15:
        return (h, X.copy(), F.copy())
    return best


def cma_polish(pool, X, F, lb, ub, is_int, log_dim, t_end, rng, out):
    """Për çdo pikë të frontit: CMA-ES mbi parametrat realë (numrat e plotë fiksë) që maksimizon
    përmirësimin e hipervolumit të frontit. Të gjitha pikat e lejueshme të vlerësuara futen në front."""
    cont = np.where(~is_int)[0]
    span_log = np.log(np.where(log_dim, ub / np.maximum(lb, 1e-12), 2.0))

    def to_x(z, base):
        x = base.copy()
        for k, j in enumerate(cont):
            x[j] = lb[j] * np.exp(z[k] * span_log[j]) if log_dim[j] else lb[j] + z[k] * (ub[j] - lb[j])
        return x

    def to_z(x):
        z = np.empty(len(cont))
        for k, j in enumerate(cont):
            z[k] = np.log(x[j] / lb[j]) / span_log[j] if log_dim[j] else (x[j] - lb[j]) / (ub[j] - lb[j])
        return np.clip(z, 0, 1)

    rnd, last = 0, time.time()
    best = (hv2d(F), X.copy(), F.copy())
    print(f">>> CMA-ES polish: {len(X)} pika, {len(cont)} dimensione reale")
    while time.time() < t_end:
        X, F = best[1].copy(), best[2].copy()      # çdo raund nis nga versioni më i mirë
        X, F = int_sweep(pool, X, F, lb, ub, is_int, t_end)
        best = _keep(best, X, F)
        print(f"sweep numrash | |front|={len(X):3d} | score={-hv2d(F) * 1e4:.4f}")
        X, F = transplant(pool, X, F, lb, ub, is_int, t_end, rng)
        best = _keep(best, X, F)
        print(f"transplant    | |front|={len(X):3d} | score={-hv2d(F) * 1e4:.4f}")
        X, F = triple_moves(pool, X, F, lb, ub, is_int, t_end, rng)
        best = _keep(best, X, F)
        print(f"triple (S,P,F)| |front|={len(X):3d} | score={-hv2d(F) * 1e4:.4f}")
        X, F = rover_oracle_move(pool, X, F, t_end)
        best = _keep(best, X, F)
        print(f"orakull rover | |front|={len(X):3d} | score={-hv2d(F) * 1e4:.4f}")
        save(best[1], out)
        sigma0 = max(0.003, 0.05 * 0.7 ** (rnd % 8))
        pts = [x.copy() for x in X[np.argsort(F[:, 0])]] if rnd % 4 == 3 else []   # CMA-ES vetëm 1 raund nga 4
        for base in pts:
            if time.time() >= t_end:
                break
            hit = np.where(np.all(X == base, axis=1))[0]
            if len(hit) == 0:
                continue                         # pika u dominua ose u hoq
            i = int(hit[0])
            Xo, Fo = np.delete(X, i, axis=0), np.delete(F, i, axis=0)
            base_hv = hv2d(Fo)
            es = MiniCMA(to_z(base), sigma0, 16, rng)
            fx, ff = [], []
            for _ in range(18):
                if time.time() >= t_end:
                    break
                Z = es.ask()
                cand = [to_x(z, base) for z in Z]
                R = np.array(pool.map(_eval, cand))
                V = total_viol(R)
                vals = np.empty(len(cand))
                for k in range(len(cand)):
                    if V[k] <= 0:
                        f = R[k, :2]; fx.append(cand[k]); ff.append(f)
                        gain = hv2d(np.vstack([Fo, f])) - base_hv
                        vals[k] = -gain * 1e4 if gain > 0 else \
                            float(max(0.0, np.min(np.maximum(f[0] - Fo[:, 0], f[1] - Fo[:, 1]))))
                    else:
                        vals[k] = 1.0 + V[k]
                es.tell(vals)
            if fx:
                Xn = np.vstack([X, np.array(fx)]); Fn = np.vstack([F, np.array(ff)])
                nd = nondominated(Fn); Xn, Fn = Xn[nd], Fn[nd]
                _, idx = np.unique(np.round(Fn, 10), axis=0, return_index=True)
                X, F = prune_by_hv(Xn[idx], Fn[idx])
                best = _keep(best, X, F)
            if time.time() - last > 30:
                print(f"polish rr {rnd:3d} | |front|={len(X):3d} | score={-hv2d(F) * 1e4:.4f}")
                last = time.time(); save(best[1], out)
        rnd += 1
    print(f"best-so-far: score={-best[0] * 1e4:.6f}")
    return best[1], best[2]



# ============================================================ scalarization (algoritmi E)
def scalar_phase(pool, X, F, lb, ub, is_int, log_dim, t_end, rng, out, iters=22, pop=16):
    """Për çdo peshë w mbi frontin: CMA-ES (numrat e plotë fiksë) minimizon një objektiv të vetëm
    max(w*f1n,(1-w)*f2n)+0.01*(f1n+f2n), duke nisur nga pika më e mirë ekzistuese për atë peshë.
    Të gjitha pikat e lejueshme të vlerësuara futen në front; mbahet versioni më i mirë (best-so-far)."""
    cont = np.where(~is_int)[0]
    span_log = np.log(np.where(log_dim, ub / np.maximum(lb, 1e-12), 2.0))

    def to_x(z, base):
        x = base.copy()
        for k, j in enumerate(cont):
            x[j] = lb[j] * np.exp(z[k] * span_log[j]) if log_dim[j] else lb[j] + z[k] * (ub[j] - lb[j])
        return x

    def to_z(x):
        z = np.empty(len(cont))
        for k, j in enumerate(cont):
            z[k] = np.log(x[j] / lb[j]) / span_log[j] if log_dim[j] else (x[j] - lb[j]) / (ub[j] - lb[j])
        return np.clip(z, 0, 1)

    best = (hv2d(F), X.copy(), F.copy())
    print(f">>> SCALAR phase: {len(X)} pika, {len(cont)} dimensione reale")
    sweep, last = 0, time.time()
    while time.time() < t_end:
        X, F = best[1].copy(), best[2].copy()
        lo, hi = F.min(axis=0), F.max(axis=0)
        span = np.maximum(hi - lo, 1e-9)
        K = 40
        ws = np.clip((np.arange(K) + rng.random()) / K, 0.02, 0.98)
        rng.shuffle(ws)
        sigma0 = max(0.004, 0.06 * 0.7 ** (sweep % 6))
        for w in ws:
            if time.time() >= t_end:
                break
            def sc(f):
                a1, a2 = (f[0] - lo[0]) / span[0], (f[1] - lo[1]) / span[1]
                return max(w * a1, (1 - w) * a2) + 0.01 * (a1 + a2)
            start = int(np.argmin([sc(f) for f in F]))
            base = X[start]
            es = MiniCMA(to_z(base), sigma0, pop, rng)
            fx, ff = [], []
            for _ in range(iters):
                if time.time() >= t_end:
                    break
                Z = es.ask()
                cand = [to_x(z, base) for z in Z]
                R = np.array(pool.map(_eval, cand))
                V = total_viol(R)
                vals = np.empty(len(cand))
                for k in range(len(cand)):
                    if V[k] <= 0:
                        fx.append(cand[k]); ff.append(R[k, :2]); vals[k] = sc(R[k, :2])
                    else:
                        vals[k] = 10.0 + V[k]
                es.tell(vals)
            if fx:
                Xn = np.vstack([X, np.array(fx)]); Fn = np.vstack([F, np.array(ff)])
                nd = nondominated(Fn); Xn, Fn = Xn[nd], Fn[nd]
                _, idx = np.unique(np.round(Fn, 10), axis=0, return_index=True)
                X, F = prune_by_hv(Xn[idx], Fn[idx])
                best = _keep(best, X, F)
            if time.time() - last > 30:
                print(f"scalar sw {sweep:3d} | |front|={len(X):3d} | score={-hv2d(F) * 1e4:.4f}")
                last = time.time(); save(best[1], out)
        sweep += 1
        print(f"scalar sweep {sweep} gata | best-so-far score={-best[0] * 1e4:.4f}")
        save(best[1], out)
    return best[1], best[2]



# ============================================================ fetat f2 (algoritmi L)
def slice_phase(pool, X, F, lb, ub, is_int, log_dim, t_end, rng, out, n_slices=24, pop=48):
    """Për secilën 'fetë' të f2 (vlerë objektivi T) ekzekuton një DE global (mbi të 20 variablat, numrat e plotë me rrumbullakim)
    që minimizon f1 + 20*max(0, f2 - T). Popullata nis nga pikat e frontit më afër f2 = T. Të gjitha pikat e lejueshme
    të vlerësuara futen në front; mbahet versioni më i mirë (best-so-far)."""
    best = (hv2d(F), X.copy(), F.copy())
    print(f">>> SLICE phase: {len(X)} pika, {n_slices} feta f2")
    rnd, last = 0, time.time()
    while time.time() < t_end:
        X, F = best[1].copy(), best[2].copy()
        order = np.argsort(F[:, 1])
        Ts = F[order[np.linspace(0, len(F) - 1, n_slices).astype(int)], 1]
        rng.shuffle(Ts)
        slice_t = max(10.0, (t_end - time.time()) / max(1, n_slices) / (1 if rnd == 0 else 1))
        slice_t = min(slice_t, 900.0)
        for T in Ts:
            if time.time() >= t_end:
                break
            t_stop = min(t_end, time.time() + slice_t)
            near = np.argsort(np.abs(F[:, 1] - T))[:min(len(F), pop // 2)]
            P = [X[i].copy() for i in near]
            while len(P) < pop:
                P.append(mutate(X[near[rng.integers(len(near))]], lb, ub, is_int, log_dim, rng))
            P = np.array(P)
            R = np.array(pool.map(_eval, list(P)))
            V = total_viol(R)
            g = np.where(V <= 0, R[:, 0] + 20.0 * np.maximum(0.0, R[:, 1] - T), 10.0 + V)
            new_x, new_f = [], []
            for k in range(len(P)):
                if V[k] <= 0:
                    new_x.append(P[k]); new_f.append(R[k, :2])
            while time.time() < t_stop:
                bi = int(np.argmin(g))
                kids = []
                for k in range(len(P)):
                    if rng.random() < 0.25:
                        kids.append(mutate(P[k], lb, ub, is_int, log_dim, rng))
                    else:
                        a_, b_, c_ = P[rng.choice(len(P), 3, replace=False)]
                        Fm, CR = rng.uniform(0.3, 0.9), rng.uniform(0.2, 0.9)
                        mask = rng.random(len(P[k])) < CR
                        mask[rng.integers(len(P[k]))] = True
                        base = P[bi] if rng.random() < 0.5 else a_
                        kids.append(repair(np.where(mask, base + Fm * (b_ - c_), P[k]), lb, ub, is_int))
                kids = np.array(kids)
                Rk = np.array(pool.map(_eval, list(kids)))
                Vk = total_viol(Rk)
                gk = np.where(Vk <= 0, Rk[:, 0] + 20.0 * np.maximum(0.0, Rk[:, 1] - T), 10.0 + Vk)
                better = gk < g
                P[better], g[better] = kids[better], gk[better]
                for k in range(len(kids)):
                    if Vk[k] <= 0:
                        new_x.append(kids[k]); new_f.append(Rk[k, :2])
                if len(new_x) > 4000:                       # kufizo kujtesën: mbaj vetëm jo-të-dominuarit
                    Xn = np.array(new_x); Fn = np.array(new_f); nd = nondominated(Fn)
                    new_x, new_f = list(Xn[nd]), list(Fn[nd])
            if new_x:
                Xn = np.vstack([X, np.array(new_x)]); Fn = np.vstack([F, np.array(new_f)])
                nd = nondominated(Fn); Xn, Fn = Xn[nd], Fn[nd]
                _, idx = np.unique(np.round(Fn, 10), axis=0, return_index=True)
                X, F = prune_by_hv(Xn[idx], Fn[idx])
                best = _keep(best, X, F)
            print(f"slice T={T:.4f} | |front|={len(X):3d} | best-so-far score={-best[0] * 1e4:.4f}")
            save(best[1], out)
        rnd += 1
    return best[1], best[2]


# ===================================================================== verifikim
def verify(udp_path, n):
    udp = load_udp_class(udp_path)()
    lb, ub = (np.array(b, float) for b in udp.get_bounds())
    is_int = np.zeros(len(lb), bool); is_int[-udp.get_nix():] = True
    rng = np.random.default_rng(0)
    xs = [np.array(udp.example(), float)]
    while len(xs) < n:
        xs.append(repair(rng.uniform(lb, ub), lb, ub, is_int))
    worst = 0.0
    for x in xs:
        t = time.time(); a = np.array(udp.fitness(list(x))); t1 = time.time() - t
        t = time.time(); b = np.array(fast_fitness(udp, x, early=False)); t2 = time.time() - t
        diff = np.max(np.abs(a - b) / np.maximum(1.0, np.abs(a)))
        worst = max(worst, diff)
        print(f"orig {a.round(5)} | e shpejtë {b.round(5)} | diff rel {diff:.2e} | {t1:.2f}s vs {t2:.3f}s")
    print("DIFERENCA MAKSIMALE RELATIVE:", worst, "(duhet ~1e-9 ose më pak)")


# ========================================================================== main
def solve(a):
    rng = np.random.default_rng(a.seed)
    udp = load_udp_class(a.udp)()
    lb, ub = (np.array(b, float) for b in udp.get_bounds())
    is_int = np.zeros(len(lb), bool); is_int[-udp.get_nix():] = True
    log_dim = (~is_int) & (lb > 0) & (ub / np.maximum(lb, 1e-12) >= 100)
    print("dim:", len(lb), "| të plota:", np.where(is_int)[0].tolist(), "| log:", np.where(log_dim)[0].tolist())
    t_end = time.time() + 60 * a.minutes
    pruner = prune_by_crowding if a.algo == 'nsga2' else prune_by_hv
    if a.algo != 'memetic':
        a.polish = 0.0                          # krahasimi i drejtë: vetëm algoritmi i zgjedhur

    with Pool(a.workers, initializer=_init_worker, initargs=(a.udp,)) as pool:
        # ---- inicializim: shembulli i UDP-së + dërgesa e mëparshme + rastësore
        seeds = [repair(np.array(udp.example(), float), lb, ub, is_int)]
        if a.seed_file:
            seeds += [repair(np.array(v, float), lb, ub, is_int)
                      for v in json.load(open(a.seed_file))["decisionVector"]]
        X0 = np.vstack(seeds + [repair(rng.uniform(lb, ub), lb, ub, is_int) for _ in range(a.init)])
        R = np.array(pool.map(_eval, list(X0), chunksize=8))
        V = total_viol(R)
        print(f"Inicializim: {(V <= 0).sum()}/{len(X0)} zgjidhje brenda kufizimeve dhe kutisë REF")

        pool_X, pool_V = X0, V                 # grumbulli i pa-lejueshmeve (faza 1)
        while (V <= 0).sum() == 0 and time.time() < t_end:
            best = pool_X[np.argsort(pool_V)[:30]]
            C = np.array([mutate(best[rng.integers(len(best))], lb, ub, is_int, log_dim, rng)
                          for _ in range(a.batch)])
            RC = np.array(pool.map(_eval, list(C)))
            VC = total_viol(RC)
            pool_X, pool_V = np.vstack([pool_X, C]), np.concatenate([pool_V, VC])
            o = np.argsort(pool_V)[:300]; pool_X, pool_V = pool_X[o], pool_V[o]
            print(f"faza 1: shkelja më e mirë = {pool_V[0]:.4g}")
            if (VC <= 0).any():
                X0, R, V = C, RC, VC
        ok = V <= 0
        if not ok.any():
            print("Nuk u gjet zgjidhje e lejueshme në kohën e dhënë."); return
        X, F = X0[ok], R[ok][:, :2]
        nd = nondominated(F); X, F = X[nd], F[nd]
        _, idx = np.unique(np.round(F, 10), axis=0, return_index=True); X, F = X[idx], F[idx]
        X, F = pruner(X, F)
        print(f"Fillimi: |front|={len(X)} score={-hv2d(F) * 1e4:.3f}")

        # ---- cikli SMS-EMOA (faza e eksplorimit)
        gen, last = 0, time.time()
        t_polish = t_end - a.polish * 60 * a.minutes
        t_slice = t_polish - a.slice * 60 * a.minutes          # faza me feta f2 (0 = e fikur)
        t_scalar = t_slice - a.scalar * 60 * a.minutes         # faza me pesha (0 = e fikur)
        while time.time() < t_scalar:
            gen += 1
            kids = []
            for _ in range(a.batch):
                par = X[rng.integers(len(X))]
                if a.algo == 'random':
                    kids.append(repair(rng.uniform(lb, ub), lb, ub, is_int))
                elif a.algo == 'de':
                    kids.append(de_child(X, par, lb, ub, is_int, log_dim, rng))
                elif a.algo == 'ga':
                    kids.append(mutate(par, lb, ub, is_int, log_dim, rng))
                else:                       # nsga2, smsemoa, memetic: GA + DE
                    kids.append(de_child(X, par, lb, ub, is_int, log_dim, rng) if rng.random() < 0.3
                                else mutate(par, lb, ub, is_int, log_dim, rng))
            RC = np.array(pool.map(_eval, kids, chunksize=2))
            ok = total_viol(RC) <= 0
            if ok.any():
                Xn = np.vstack([X, np.array(kids)[ok]]); Fn = np.vstack([F, RC[ok][:, :2]])
                nd = nondominated(Fn); Xn, Fn = Xn[nd], Fn[nd]
                _, idx = np.unique(np.round(Fn, 10), axis=0, return_index=True)
                X, F = pruner(Xn[idx], Fn[idx])
            if time.time() - last > 30:
                print(f"gen {gen:6d} | |front|={len(X):3d} | score={-hv2d(F) * 1e4:.4f}")
                last = time.time()
                save(X, a.out)                 # ruaj periodikisht

        # ---- faza me pesha (algoritmi E)
        if a.scalar > 0 and time.time() < t_slice:
            save(X, a.out)
            X, F = scalar_phase(pool, X, F, lb, ub, is_int, log_dim, t_slice, rng, a.out)

        # ---- faza me feta f2 (algoritmi L)
        if a.slice > 0 and time.time() < t_polish:
            save(X, a.out)
            X, F = slice_phase(pool, X, F, lb, ub, is_int, log_dim, t_polish, rng, a.out)

        # ---- faza e rafinimit me CMA-ES mbi kontributin në hipervolum
        if time.time() < t_end:
            save(X, a.out)
            X, F = cma_polish(pool, X, F, lb, ub, is_int, log_dim, t_end, rng, a.out)

    print(f"FUNDI: |front|={len(X)} score={-hv2d(F) * 1e4:.6f}")
    save(X, a.out)


def merge(a):
    """Bashkon fronte nga disa ekzekutime (--merge f1.json f2.json ...): rivlerëson, filtron, mban 100 më të mirat."""
    udp = load_udp_class(a.udp)()
    Xs = []
    for fn in a.merge:
        Xs += [np.array(v, float) for v in json.load(open(fn))["decisionVector"]]
    lb, ub = (np.array(b, float) for b in udp.get_bounds())
    is_int = np.zeros(len(lb), bool); is_int[-udp.get_nix():] = True
    Xs = [repair(x, lb, ub, is_int) for x in Xs]
    X, F = [], []
    for x in Xs:
        f1, f2, c1, c2 = fast_fitness(udp, x, early=False)
        if c1 <= 0 and c2 <= 0 and f1 < REF[0] and f2 < REF[1]:
            X.append(x); F.append([f1, f2])
    X, F = np.array(X), np.array(F)
    nd = nondominated(F); X, F = X[nd], F[nd]
    _, idx = np.unique(np.round(F, 10), axis=0, return_index=True); X, F = X[idx], F[idx]
    X, F = prune_by_hv(X, F)
    print(f"Bashkuar nga {len(a.merge)} skedarë: |front|={len(X)} score={-hv2d(F) * 1e4:.6f}")
    save(X, a.out)


def save(X, out):
    sub = {"decisionVector": [x.tolist() for x in X],
           "problem": "quantum-communications-constellations",
           "challenge": "spoc-2-quantum-communications-constellations"}
    json.dump(sub, open(out, "w"))
    # kopje e ruajtur çdo 30 minuta (snapshot), asnjëherë e mbishkruar
    if time.time() - _SNAP["t"] > 1800:
        _SNAP["t"] = time.time(); _SNAP["n"] += 1
        try:
            shutil.copy(out, out.replace(".json", "") + f"_snap{_SNAP['n']:02d}.json")
        except Exception:
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--udp", required=True)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default="submission.json")
    ap.add_argument("--seed-file", default=None)
    ap.add_argument("--polish", type=float, default=0.5, help="pjesa e fundit e kohës për rafinim me CMA-ES (0-1)")
    ap.add_argument("--scalar", type=float, default=0.0, help="pjesa e kohës (0-1) për fazën me pesha, para rafinimit")
    ap.add_argument("--slice", type=float, default=0.0, help="pjesa e kohës (0-1) për fazën me feta f2 (DE global për çdo nivel f2), para rafinimit")
    ap.add_argument("--verify", type=int, default=0)
    ap.add_argument("--algo", default="memetic", choices=["random", "ga", "de", "nsga2", "smsemoa", "memetic"],
                    help="random | ga | de | nsga2 | smsemoa (pa rafinim) | memetic (SMS-EMOA + sweep + CMA-ES, parazgjedhja)")
    ap.add_argument("--merge", nargs="+", default=None, help="bashko fronte nga skedarë JSON")
    ap.add_argument("--ref", type=float, nargs=2, default=None, help="vetëm për testim; zyrtarja është 1.2 1.4")
    ap.add_argument("--oracle-check", action="store_true")
    a = ap.parse_args()
    globals()['_LOG'] = a.out.replace('.json', '') + '_scores.log'
    if a.ref:
        REF[:] = a.ref
    if a.oracle_check: oracle_check(a.udp)
    elif a.merge: merge(a)
    elif a.verify: verify(a.udp, a.verify)
    else: solve(a)
