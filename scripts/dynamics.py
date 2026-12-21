"""Coastal dynamics for Egypt's Mediterranean coast -> data/dynamics.json

1. Shoreline: DE Africa Coastlines v0.4.4 30 m rates-of-change points (2000-2025) chained into continuous,
   ordered sea-facing shorelines, resampled every 100 m and smoothed (Gaussian, sigma 300 m) for orientation.
2. Exposure: for each node and wave direction (-85..85 deg from the shore normal, 5 deg steps) a ray up to
   25 km seaward; blocked if it meets another shoreline point or an OSM breakwater/groyne/pier/port line.
3. Waves: ERA5-Ocean hourly Hs, mean wave direction, peak period 2000-2025 (Open-Meteo), nearest seaward cell.
4. Longshore transport: CERC (SPM 1984, K = 0.39, Hs, gamma_b = 0.78, porosity 0.4, rho_s 2650) written in
   deep-water form for straight parallel contours (as in Ashton & Murray 2006):
       Q = K2 * H0^2.4 * T^0.2 * cos^1.2(phi) * sin(phi),   K2 = 0.0909 * (sqrt(g*gamma)/(4*pi))^0.2 = 0.067
5. Shoreline change from sediment continuity: dy/dt = -(1/D) dQ/ds, D = Hallermeier closure depth + berm.
6. Validation against DE Africa observed rates on natural 1 km stretches; transport coefficient calibrated.
7. Structures (OSM) within 300 m of the shoreline: updrift / downdrift / control trends (1.5 km windows,
   control 3-6 km away) and a change point in the downdrift-minus-updrift series (hinge regression, F test,
   Bonferroni over 18 candidate years).

Inputs: data/segments.json, data/raw/{rates_series.npz, structures.json, era5/*.npz}.
"""
import glob, json, math, os, time
import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
import scipy.sparse as sp
import scipy.sparse.csgraph as cg

KX = 111320 * math.cos(math.radians(31.2)); KY = 110950.0
G = 9.81
K2_CERC = 0.0909 * (math.sqrt(G * 0.78) / (4 * math.pi)) ** 0.2
DIRS = np.arange(-85, 86, 5)
YRS = np.arange(2000, 2026)


def xy(lon, lat):
    return (np.asarray(lon) - 25) * KX, (np.asarray(lat) - 31.2) * KY


# ----------------------------------------------------------------- shoreline chains
def build_chains(RP, S):
    px, py = xy(RP.lon.values, RP.lat.values)
    T = cKDTree(np.c_[px, py]); pairs = T.query_pairs(75, output_type="ndarray")
    d = np.hypot(px[pairs[:, 0]] - px[pairs[:, 1]], py[pairs[:, 0]] - py[pairs[:, 1]])
    Gm = sp.coo_matrix((d + 1e-3, (pairs[:, 0], pairs[:, 1])), shape=(len(px),) * 2).tocsr(); Gm = Gm + Gm.T
    nc, lab = cg.connected_components(Gm, directed=False)
    sx, sy = xy(S.lon.values, S.lat.values); TS = cKDTree(np.c_[sx, sy])
    bS = np.radians(S.seaBearing.values); nseg = np.c_[np.sin(bS), np.cos(bS)]
    dseg, _ = TS.query(np.c_[px, py])
    chains = []
    for c in range(nc):
        idx = np.where(lab == c)[0]
        if len(idx) < 30 or (dseg[idx] < 400).mean() < 0.15:
            continue
        m2 = cg.minimum_spanning_tree(Gm[idx][:, idx]); m2 = m2 + m2.T
        d0 = cg.dijkstra(m2, indices=0); a = int(np.argmax(np.where(np.isinf(d0), -1, d0)))
        da, pred = cg.dijkstra(m2, indices=a, return_predecessors=True); b = int(np.argmax(np.where(np.isinf(da), -1, da)))
        path = [b]
        while path[-1] != a:
            path.append(pred[path[-1]])
        path = idx[np.array(path[::-1])]
        P = np.c_[px[path], py[path]]
        if P[-1, 0] < P[0, 0]:
            P = P[::-1]
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        if s[-1] < 1500:
            continue
        sn = np.arange(0, s[-1], 100.0)
        Q = np.c_[np.interp(sn, s, P[:, 0]), np.interp(sn, s, P[:, 1])]
        Qs = np.c_[gaussian_filter1d(Q[:, 0], 3, mode="nearest"), gaussian_filter1d(Q[:, 1], 3, mode="nearest")]
        tx, ty = np.gradient(Qs[:, 0]), np.gradient(Qs[:, 1]); nr = np.hypot(tx, ty) + 1e-9; tx /= nr; ty /= nr
        nl = np.c_[-ty, tx]
        dd, ii = TS.query(Q); w = dd < 600
        vote = np.sum((nl[w] * nseg[ii[w]]).sum(1)) if w.any() else 0
        n = (1 if vote >= 0 else -1) * nl
        chains.append(dict(comp=int(c), Q=Q, n=n, t=np.c_[tx, ty], s=sn,
                           nb=np.degrees(np.arctan2(n[:, 0], n[:, 1])) % 360,
                           tb=np.degrees(np.arctan2(tx, ty)) % 360))
    return chains


def exposure(chains, RP, st):
    px, py = xy(RP.lon.values, RP.lat.values); ob = [np.c_[px, py]]
    for s_ in st:
        if not s_["g"] or len(s_["g"]) < 2 or s_["k"] not in ("breakwater", "groyne", "pier", "seawall", "port"):
            continue
        g = np.array(s_["g"]); G2 = np.c_[xy(g[:, 0], g[:, 1])]
        for a_, b_ in zip(G2[:-1], G2[1:]):
            ob.append(np.linspace(a_, b_, max(2, int(np.hypot(*(b_ - a_)) / 20) + 1)))
    TO = cKDTree(np.vstack(ob))
    steps = np.r_[np.arange(150, 2000, 30), np.arange(2000, 25000, 150)].astype(float)
    for ch in chains:
        Q, nb = ch["Q"], ch["nb"]; E = np.zeros((len(Q), len(DIRS)), bool)
        for j, dr in enumerate(DIRS):
            th = np.radians(nb + dr); ux, uy = np.sin(th), np.cos(th)
            for k0 in range(0, len(Q), 400):
                sl = slice(k0, k0 + 400)
                X = Q[sl, 0, None] + ux[sl, None] * steps[None]; Y = Q[sl, 1, None] + uy[sl, None] * steps[None]
                d, _ = TO.query(np.c_[X.ravel(), Y.ravel()], distance_upper_bound=40)
                E[sl, j] = ~np.isfinite(d).reshape(X.shape).any(1)
        ch["E"] = E


# ----------------------------------------------------------------- waves
def load_cell(f):
    z = np.load(f)
    hs = z["hs"].astype(float) / 100; d = z["dir"].astype(float)
    tp = z["tp"].astype(float) / 10; tm = z["tm"].astype(float) / 10
    bad = (z["hs"] < 0) | (z["dir"] < 0)
    T = np.where(z["tp"] > 0, tp, 1.2 * tm); hs[bad] = 0; T[bad | (T <= 0)] = 1
    t = pd.to_datetime((int(z["t0"]) + np.arange(len(hs))) * 3600, unit="s")
    return dict(hs=hs, dir=d, T=T, yr=t.year.values, mon=t.month.values, bad=bad)


def cell_stats(c):
    w = (c["hs"] ** 2.4) * (c["T"] ** 0.2) * 3600.0
    db = (np.round(c["dir"]) % 360).astype(int)
    A = np.zeros((len(YRS), 360)); M = np.zeros((12, 360)); As = np.zeros((len(YRS), 360))
    for i, yy in enumerate(YRS):
        m = (c["yr"] == yy) & ~c["bad"]
        A[i] = np.bincount(db[m], weights=w[m], minlength=360)
        ms = m & (c["hs"] >= 2); As[i] = np.bincount(db[ms], weights=w[ms], minlength=360)
    for mo in range(1, 13):
        m = (c["mon"] == mo) & ~c["bad"]
        M[mo - 1] = np.bincount(db[m], weights=w[m], minlength=360) / len(YRS)
    he, te = [], []
    for yy in YRS:
        m = (c["yr"] == yy) & ~c["bad"]
        if m.sum() < 1000:
            continue
        h = c["hs"][m]; k = np.argsort(h)[-12:]; he.append(h[k].mean()); te.append(c["T"][m][k].mean())
    He, Te = float(np.mean(he)), float(np.mean(te))
    hsv = c["hs"][~c["bad"]]
    return dict(A=A, As=As, M=M, He=He, Te=Te, dc=2.28 * He - 68.5 * He ** 2 / (G * Te ** 2),
                hs_mean=float(hsv.mean()), hs99=float(np.percentile(hsv, 99)))


def direction_factor(nb, tb, E):
    """F[i, d]: cos^1.2|sin| * sign(alongshore propagation) for 1-deg wave-from directions d; 0 if blocked."""
    d = np.arange(360)[None, :]
    rel = (d - nb[:, None] + 540) % 360 - 180
    b = np.round((rel + 85) / 5).astype(int)
    ok = (np.abs(rel) <= 87.5) & (b >= 0) & (b <= 34)
    bb = np.clip(b, 0, 34)
    ok &= np.take_along_axis(E, bb, axis=1)
    r = np.radians(rel)
    sgn = np.sign(np.cos(np.radians(d + 180 - tb[:, None])))
    return np.where(ok, np.abs(np.cos(r)) ** 1.2 * np.abs(np.sin(r)) * sgn, 0.0)


def hinge(c, yr):
    m = np.isfinite(c)
    if m.sum() < 15:
        return None, np.nan, np.nan
    t, v = yr[m], c[m]
    X0 = np.c_[np.ones_like(t), t]; b0 = np.linalg.lstsq(X0, v, rcond=None)[0]; sse0 = ((v - X0 @ b0) ** 2).sum()
    best = (np.inf, None, None)
    for tau in range(2004, 2022):
        X = np.c_[X0, np.maximum(0, t - tau)]; b = np.linalg.lstsq(X, v, rcond=None)[0]; sse = ((v - X @ b) ** 2).sum()
        if sse < best[0]:
            best = (sse, tau, b)
    sse1, tau, b = best; n = len(v)
    F = (sse0 - sse1) / (sse1 / (n - 3) + 1e-12)
    return tau, float(b[2]), float(min(1, (1 - stats.f.cdf(F, 1, n - 3)) * 18))


def trend(s, yr, mask=None):
    m = np.isfinite(s) & (mask if mask is not None else True)
    return float(np.polyfit(yr[m], s[m], 1)[0]) if m.sum() >= 5 else None


CASES = [
    dict(name="المعمورة (الإسكندرية)", en="Maamoura (Alexandria)", lon=(30.022, 30.040), lat=(31.28, 31.300)),
    dict(name="مصرف كتشنر شرق بلطيم", en="Kitchener drain, east of Baltim", lon=(31.150, 31.200), lat=(31.55, 31.62)),
    dict(name="رأس دلتا رشيد", en="Rosetta promontory", lon=(30.330, 30.420), lat=(31.40, 31.52)),
]


def cases(nlon, nlat, NCH, Dn, obs, qc, pred, GO, yr, TB):
    out = []
    for c in CASES:
        m = (nlon >= c["lon"][0]) & (nlon <= c["lon"][1]) & (nlat >= c["lat"][0]) & (nlat <= c["lat"][1])
        if m.sum() < 3:
            continue
        with np.errstate(all="ignore"):
            ser = np.nanmedian(Dn[m], axis=0)
        t_all, t_a, t_b = trend(ser, yr), trend(ser, yr, yr <= 2014), trend(ser, yr, yr >= 2015)
        qm = float(np.nanmean(qc[m])); pm = float(np.nanmean(pred[m])); om = float(np.nanmedian(obs[m]))
        lon0, lat0 = float(nlon[m].mean()), float(nlat[m].mean())
        near = [g for g in GO if abs(g["lon"] - lon0) < 0.035 and abs(g["lat"] - lat0) < 0.03]
        nc = sum(g["v"] == 2 for g in near); npos = sum(g["v"] == 1 for g in near)
        tdir = (float(np.degrees(np.arctan2(np.sin(np.radians(TB[m])).mean(), np.cos(np.radians(TB[m])).mean()))) + (0 if qm >= 0 else 180)) % 360
        east = 0 < tdir < 180
        f = lambda v: ("+" if v > 0 else "") + f"{v:.1f}"
        dirar = "من الغرب إلى الشرق" if east else "من الشرق إلى الغرب"
        # direction relative to the local tangent sign is encoded in q's sign along the chain (chains run west->east)
        L = [f"طول المقطع {m.sum()*0.1:.1f} كم. تغير موقع خط الشاطئ {f(t_all)} م/سنة في 2000–2025 ({f(t_a)} في 2000–2014 و{f(t_b)} في 2015–2025)؛ الموجب = تقدم نحو البحر.",
             f"صافي حركة الرمال نحو {abs(qm)/1000:.0f} ألف م³/سنة {dirar} (المحسوب)، والتغير المتوقع من فرق النقل {f(pm)} م/سنة مقابل {f(om)} م/سنة مرصود.",
             f"المنشآت خلال نحو 3 كم: {len(near)} مجموعة، منها {nc} بأثر واضح و{npos} بأثر محتمل على خط الشاطئ."]
        Le = [f"Stretch length {m.sum()*0.1:.1f} km. Shoreline trend {f(t_all)} m/yr over 2000–2025 ({f(t_a)} in 2000–2014, {f(t_b)} in 2015–2025); positive = seaward.",
              f"Net sand transport about {abs(qm)/1000:.0f} thousand m³/yr {'west to east' if east else 'east to west'} (modelled); change implied by the transport gradient {f(pm)} m/yr vs {f(om)} m/yr observed.",
              f"Structures within about 3 km: {len(near)} group(s), {nc} with a clear and {npos} with a possible effect on the shoreline."]
        out.append(dict(name=c["name"], en=c["en"], lon=round(lon0, 5), lat=round(lat0, 5),
                        ser=[None if not np.isfinite(v) else round(float(v), 1) for v in ser], text=L, textEn=Le,
                        trend=t_all, tA=t_a, tB=t_b, q=round(qm), pred=round(pm, 2), obs=round(om, 2)))
    return out


def main(root=".", cache=None):
    t0 = time.time()
    seg = json.load(open(f"{root}/data/segments.json")); F = seg["fields"]
    S = pd.DataFrame([r[:len(F)] for r in seg["seg"]], columns=F).sort_values("lon").reset_index(drop=True)
    rs = np.load(f"{root}/data/raw/rates_series.npz")
    RP = pd.DataFrame(dict(lon=rs["lon"], lat=rs["lat"], rate=rs["rate"], sig=rs["sig"], good=rs["good"]))
    D = np.where(rs["dist"] == -32768, np.nan, rs["dist"] / 10.0)
    st = json.load(open(f"{root}/data/raw/structures.json"))["items"]
    chains = build_chains(RP, S); exposure(chains, RP, st)
    print(f"{len(chains)} chains, {sum(len(c['Q']) for c in chains)} nodes ({time.time()-t0:.0f} s)", flush=True)

    NQ = np.vstack([c["Q"] for c in chains]); NCH = np.concatenate([np.full(len(c["Q"]), i) for i, c in enumerate(chains)])
    NK = np.concatenate([np.arange(len(c["Q"])) for c in chains])
    NB = np.concatenate([c["nb"] for c in chains]); TB = np.concatenate([c["tb"] for c in chains])
    NS = np.concatenate([c["s"] for c in chains]); E = np.vstack([c["E"] for c in chains])
    nlon, nlat = NQ[:, 0] / KX + 25, NQ[:, 1] / KY + 31.2
    px, py = xy(RP.lon.values, RP.lat.values)
    dn, inn = cKDTree(NQ).query(np.c_[px, py]); RP["node"] = np.where(dn < 120, inn, -1)
    g = RP[RP.node >= 0].groupby("node")
    obs = np.full(len(NQ), np.nan); obs[g.rate.median().index] = g.rate.median().values
    sigf = np.zeros(len(NQ)); sigf[g.size().index] = g.apply(lambda x: ((x.sig < 0.05) & (x.good == 1)).mean()).values
    Dn = np.full((len(NQ), len(YRS)), np.nan)
    for nid, gg in g:
        Dn[nid] = np.nanmedian(D[gg.index.values], axis=0)

    # waves
    meta = json.load(open(f"{root}/data/raw/era5/cells.json"))
    keys = [k for k in meta if os.path.exists(f"{root}/data/raw/era5/c_{k}.npz")]
    CS = {}
    for k in keys:
        CS[k] = cell_stats(load_cell(f"{root}/data/raw/era5/c_{k}.npz"))
    CXY = np.array([xy(meta[k]["lon"], meta[k]["lat"]) for k in keys])
    # nearest seaward cell
    vx, vy = CXY[None, :, 0] - NQ[:, 0, None], CXY[None, :, 1] - NQ[:, 1, None]
    nvec = np.c_[np.sin(np.radians(NB)), np.cos(np.radians(NB))]
    seaw = vx * nvec[:, 0, None] + vy * nvec[:, 1, None] > 0
    dist = np.hypot(vx, vy); dist[~seaw] *= 3  # prefer cells on the seaward side
    cell = np.argmin(dist, axis=1)
    Fd = direction_factor(NB, TB, E)
    Qy = np.zeros((len(NQ), len(YRS))); Qp = np.zeros(len(NQ)); Qn = np.zeros(len(NQ)); Qw = np.zeros(len(NQ)); Qst = np.zeros(len(NQ))
    Qm = np.zeros((len(NQ), 12))
    for ci, k in enumerate(keys):
        m = cell == ci
        if not m.any():
            continue
        c = CS[k]; f = Fd[m]
        Qy[m] = K2_CERC * f @ c["A"].T
        Qp[m] = K2_CERC * np.clip(f, 0, None) @ c["A"].mean(0); Qn[m] = K2_CERC * np.clip(f, None, 0) @ c["A"].mean(0)
        Qm[m] = K2_CERC * f @ c["M"].T
        Qst[m] = K2_CERC * f @ c["As"].mean(0)
    Qw = Qm[:, [11, 0, 1, 2]].sum(1)
    q = Qy.mean(1)
    # active depth: closure depth of the wave cell + berm (beach crest from the 1 km segment, clipped 1-4 m)
    sx, sy = xy(S.lon.values, S.lat.values); ds_, is_ = cKDTree(np.c_[sx, sy]).query(NQ)
    crest = S.crest_m.values[is_].astype(float); crest = np.where(np.isfinite(crest) & (ds_ < 1500), np.clip(crest, 1, 4), 2.0)
    dc = np.array([CS[keys[i]]["dc"] for i in cell]); Dsh = dc + crest

    def grad(Qv):
        out = np.full(len(NQ), np.nan)
        for i, ch in enumerate(chains):
            m = NCH == i
            qs = gaussian_filter1d(Qv[m], 3, mode="nearest")
            dq = np.gradient(qs, NS[m]); out[m] = gaussian_filter1d(dq, 5, mode="nearest")
        return out
    pred_raw = -grad(q) / Dsh; predw_raw = -grad(Qw) / Dsh

    # structures -> nodes
    TN = cKDTree(NQ); SG = []
    for s_ in st:
        gg = np.array(s_["g"]) if s_["g"] else np.array([s_["c"]])
        d, i = TN.query(np.c_[xy(gg[:, 0], gg[:, 1])]); j = int(np.argmin(d))
        if d[j] > 300:
            continue
        G2 = np.c_[xy(gg[:, 0], gg[:, 1])]
        SG.append(dict(k=s_["k"], name=s_["name"], start=s_["start"], ch=int(NCH[i[j]]), kn=int(NK[i[j]]),
                       len=float(np.hypot(*np.ptp(G2, axis=0))) if len(G2) > 1 else 0.0, lon=s_["c"][0], lat=s_["c"][1]))
    SG = pd.DataFrame(SG)
    near_struct = np.zeros(len(NQ), bool)
    for r in SG.itertuples():
        base = np.where(NCH == r.ch)[0][0]
        near_struct[base + max(0, r.kn - 15): base + r.kn + 16] = True

    # validation on natural 1 km stretches
    rows = []
    for i, ch in enumerate(chains):
        idx = np.where(NCH == i)[0]
        for a in range(0, len(idx) - 9, 10):
            b = idx[a:a + 10]
            if near_struct[b].any() or E[b].mean() < 0.3 or np.isnan(obs[b]).mean() > 0.5:
                continue
            rows.append(dict(obs=np.nanmedian(obs[b]), sig=sigf[b].mean(), pred=np.nanmean(pred_raw[b]), lon=nlon[b].mean()))
    V = pd.DataFrame(rows)
    Vs = V[(V.sig >= 0.5) & (V.obs.abs() >= 0.3) & V.pred.notna()]
    rho = stats.spearmanr(Vs.obs, Vs.pred).correlation if len(Vs) > 10 else np.nan
    agree = float((np.sign(Vs.obs) == np.sign(Vs.pred)).mean()) if len(Vs) else np.nan
    mm = Vs.pred.abs() > 0.05
    cal = float(np.clip(np.median(np.abs(Vs.obs[mm])) / np.median(np.abs(Vs.pred[mm])), 0.05, 5)) if mm.sum() > 10 else 1.0
    # balanced-sample check: agreement on eroding and accreting stretches separately
    ag_e = float((np.sign(Vs.pred[Vs.obs < 0]) < 0).mean()) if (Vs.obs < 0).any() else np.nan
    ag_a = float((np.sign(Vs.pred[Vs.obs > 0]) > 0).mean()) if (Vs.obs > 0).any() else np.nan
    print(f"validation n={len(Vs)} rho={rho:.2f} sign agreement={agree:.2f} (eroding {ag_e:.2f}, accreting {ag_a:.2f}) cal={cal:.2f}", flush=True)
    pred, predw = pred_raw * cal, predw_raw * cal
    qc, qwc = q * cal, Qw * cal

    # structure groups
    groups = []
    for chn, gg in SG.sort_values(["ch", "kn"]).groupby("ch"):
        cur, last = [], -99
        for r in gg.itertuples():
            if cur and r.kn - last > 4:
                groups.append(cur); cur = []
            cur.append(r); last = max(last, r.kn)
        if cur:
            groups.append(cur)
    yr = YRS.astype(float)

    def side(ch, k0, k1):
        idx = np.where(NCH == ch)[0]; k0 = max(k0, 0); k1 = min(k1, len(idx) - 1)
        if k1 - k0 < 4:
            return None
        Z = Dn[idx[k0:k1 + 1]]
        with np.errstate(all="ignore"):
            s = np.nanmedian(Z, axis=0)
        s[np.isfinite(Z).sum(0) < 2] = np.nan
        return s

    GO = []
    for gr in groups:
        ch = gr[0].ch; k0 = min(r.kn for r in gr); k1 = max(r.kn for r in gr)
        idx = np.where(NCH == ch)[0]
        qloc = np.nanmean(q[idx[max(0, k0 - 5):k1 + 6]])
        sm, spl = side(ch, k0 - 15, k0 - 1), side(ch, k1 + 1, k1 + 15)
        if sm is None or spl is None:
            continue
        cs_ = [c for c in (side(ch, k0 - 60, k0 - 30), side(ch, k1 + 30, k1 + 60)) if c is not None]
        with np.errstate(all="ignore"):
            ctrl = np.nanmean(np.vstack(cs_), axis=0) if cs_ else np.full(len(yr), np.nan)
        up, dn_ = (sm, spl) if qloc >= 0 else (spl, sm)
        ru, rd, rc = trend(up, yr), trend(dn_, yr), trend(ctrl, yr)
        if ru is None or rd is None:
            continue
        tau, dsl, p = hinge(dn_ - up, yr)
        eff = ru - rd
        # a control stretch that jumps >= 25 m between two years has had works (reclamation, nourishment): not a fair reference
        jmp = lambda x: float(np.nanmax(np.abs(np.diff(x)))) if np.isfinite(np.diff(x)).any() else 0.0
        ct_bad = jmp(ctrl) >= 25
        if ct_bad:
            rc = None
        # both sides advancing >= 8 m in the same year: nourishment or works at the site
        dU, dD = up[2:] - up[:-2], dn_[2:] - dn_[:-2]   # change over two years
        with np.errstate(invalid="ignore"):
            wk = np.where((dU >= 10) & (dD >= 10))[0]
        works = int(yr[wk[0] + 2]) if len(wk) else None
        below = rc is None or rd <= rc - 0.5
        clear = (eff >= 1.0 and rd < 0 and below) or (p < 0.01 and dsl <= -1.5 and rd < 0)
        poss = (eff >= 0.5 and (rd <= -0.3 or (rc is not None and rd <= rc - 0.5))) or (p < 0.05 and dsl <= -0.75 and rd <= -0.3)
        rec = int(max(abs(ru), abs(rd)) >= 10)
        v = 2 if clear else 1 if poss else 0
        tr = np.radians(TB[idx[k0:k1 + 1]]); tb = float(np.degrees(np.arctan2(np.sin(tr).mean(), np.cos(tr).mean()))); tdir = (tb + (0 if qloc >= 0 else 180)) % 360
        east = 0 < tdir < 180
        kinds = "+".join(sorted({r.k for r in gr}))
        names = [r.name for r in gr if r.name]
        r1 = lambda a: [None if not np.isfinite(x) else round(float(x), 1) for x in a]
        GO.append(dict(lon=round(float(np.mean([r.lon for r in gr])), 5), lat=round(float(np.mean([r.lat for r in gr])), 5),
                       kinds=kinds, n=len(gr), len=round(max(r.len for r in gr)), name=names[0] if names else "",
                       start=";".join(sorted({r.start for r in gr if r.start})), q=round(float(qloc * cal)),
                       dirt="من الغرب إلى الشرق" if east else "من الشرق إلى الغرب", dirtEn="west to east" if east else "east to west",
                       ru=round(ru, 2), rd=round(rd, 2), rc=None if rc is None else round(rc, 2), eff=round(eff, 2),
                       tau=tau, ds=None if not np.isfinite(dsl) else round(dsl, 2), p=None if not np.isfinite(p) else round(p, 4), v=v, rec=rec, ctBad=int(ct_bad), works=works,
                       up=r1(up), dn=r1(dn_), ct=r1(ctrl)))
    print("structure groups", len(GO), "clear", sum(g["v"] == 2 for g in GO), "possible", sum(g["v"] == 1 for g in GO), flush=True)

    # export nodes every 200 m
    keep = np.where(NK % 2 == 0)[0]
    exm = (E.astype(np.int64) * (2 ** np.arange(35, dtype=np.int64))[None]).sum(1)
    f3 = lambda v, d=2: None if not np.isfinite(v) else round(float(v), d)
    nodes = [[round(float(nlon[i]), 5), round(float(nlat[i]), 5), int(round(NB[i])), int(round(TB[i])), int(NCH[i]), round(float(NS[i]) / 1000, 2),
              int(exm[i]), f3(obs[i]), f3(qc[i], -2), f3(qwc[i], -2), f3(pred[i]), f3(predw[i]),
              f3(Qp[i] * cal, -2), f3(-Qn[i] * cal, -2), round(float(Dsh[i]), 1)] for i in keep]
    out = dict(updated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), period=[int(YRS[0]), int(YRS[-1])], years=[int(y) for y in YRS],
               k2=round(K2_CERC, 4), cal=round(cal, 3),
               valid=dict(n=int(len(Vs)), rho=None if not np.isfinite(rho) else round(float(rho), 2), signAgree=round(100 * agree),
                          eroding=round(100 * ag_e), accreting=round(100 * ag_a), cal=round(cal, 2)),
               cells={k: dict(lat=meta[k]["lat"], lon=meta[k]["lon"], He=round(CS[k]["He"], 2), Te=round(CS[k]["Te"], 1), dc=round(CS[k]["dc"], 1),
                              hs_mean=round(CS[k]["hs_mean"], 2)) for k in keys},
               nodes=dict(f=["lon", "lat", "nb", "tb", "ch", "s", "ex", "obs", "q", "qw", "pred", "pw", "gp", "gn", "dsh"], r=nodes),
               groups=GO)
    vv = out["valid"]; vv["cells"] = len(keys)
    weak = vv["rho"] is None or vv["rho"] < 0.3
    vv["text"] = ("الاتفاق ضعيف، أفضل قليلًا من الصدفة. " if weak else "الاتفاق متوسط. ") + (
        "النموذج يلتقط اتجاه حركة الرمال، وهو متسق مع المعروف عن الساحل: نقل صافٍ نحو الشرق على الدلتا، وتباعد عند رأس رشيد. "
        "لكنه لا يفسر وحده معظم التغير المرصود، لأن التغير الفعلي تحكمه أيضًا المنشآت ومصادر الرمل والتغذية الصناعية والعواصف المنفردة. "
        "استخدم الأسهم لفهم اتجاه الرمال وتحديد الجانب المتأثر من كل منشأة، ولا تعتمد على قيمة التغير المتوقع لقطاع بعينه.")
    vv["textEn"] = ("Agreement is weak, only slightly better than chance. " if weak else "Agreement is moderate. ") + (
        "The model captures the direction of sand transport and matches what is known of this coast (net eastward drift along the Delta, divergence at the Rosetta promontory), "
        "but on its own it explains little of the observed change, which also depends on structures, sediment sources, nourishment and individual storms. "
        "Use the arrows to understand drift direction and which side of a structure is affected, not the predicted rate of an individual stretch.")
    out["cases"] = cases(nlon, nlat, NCH, Dn, obs, q * cal, pred, GO, yr, TB)
    # intermediate arrays for case studies / figures
    if cache:
        np.savez_compressed(cache, NQ=NQ, NCH=NCH, NK=NK, NB=NB, TB=TB, NS=NS, obs=obs, sigf=sigf, Dn=Dn, q=q, Qw=Qw, Qy=Qy, Qm=Qm, Qst=Qst,
                            pred=pred, predw=predw, Dsh=Dsh, cell=cell, near=near_struct, E=E, cal=cal)
        V.to_csv(cache.replace(".npz", "_valid.csv"), index=False)
    return out


if __name__ == "__main__":
    out = main(".")
    json.dump(out, open("data/dynamics.json", "w"), ensure_ascii=False, separators=(",", ":"))
    print("wrote data/dynamics.json")
