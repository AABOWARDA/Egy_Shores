"""Threatened residential shoreline on Egypt's Mediterranean coast -> data/threat.json

Per 100 m shoreline node (the same continuous sea-facing chains as scripts/dynamics.py):
  * natural fluctuation: robust spread (1.4826 x MAD) of the 2000-2025 annual DE Africa shoreline positions about their linear trend
  * long-term rate (linear regression, p value), net movement 2000->last year, recent rate 2015-2025 (acceleration)
  * "real erosion": rate <= -0.5 m/yr, p < 0.05 and net retreat larger than 2 x the natural fluctuation
  * buildings: Overture Maps buildings (Microsoft ML, Google Open Buildings, OSM, ...) within 250 m; beach width = distance
    from the shoreline to the nearest building on the landward side (minus half the building size)
  * protection: OpenStreetMap breakwaters, groynes, revetments, seawalls, dykes and sea-front retaining walls within 300 m
Classes (only residential frontage, no protection mapped within 300 m, no persistent surf line (submerged breakwater / reef) within 300 m, not a port; a stretch takes A if >=30% of its nodes are A,
B if >=30% are A or B, else C; class 4 = a main road at the waterline (corniche, protection likely but unmapped):
  A urgent : beach <= 30 m and (real erosion or accelerating retreat)
  B high   : beach <= 50 m and (real erosion, accelerating, or retreating faster than 0.2 m/yr)
  C watch  : beach <= 50 m, shoreline stable or advancing

Stages: python scripts/threat.py extract   (network: Microsoft + Geofabrik) -> data/raw/coast_exposure.npz
        python scripts/threat.py analyze   -> data/threat.json
"""
import csv, gzip, io, json, math, os, sys, time, urllib.request
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dynamics as dyn  # noqa: E402

UA = {"User-Agent": "Egy_Shores threat (github.com/AABOWARDA/Egy_Shores)"}
MS_LINKS = "https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv"
PBF_URL = "https://download.geofabrik.de/africa/egypt-latest.osm.pbf"
RAW = "data/raw/coast_exposure.npz"


def nodes(root="."):
    seg = json.load(open(f"{root}/data/segments.json")); F = seg["fields"]
    S = pd.DataFrame([r[:len(F)] for r in seg["seg"]], columns=F).sort_values("lon").reset_index(drop=True)
    rs = np.load(f"{root}/data/raw/rates_series.npz")
    RP = pd.DataFrame(dict(lon=rs["lon"], lat=rs["lat"], rate=rs["rate"], sig=rs["sig"], good=rs["good"]))
    chains = dyn.build_chains(RP, S)
    NQ = np.vstack([c["Q"] for c in chains]); NCH = np.concatenate([np.full(len(c["Q"]), i) for i, c in enumerate(chains)])
    NB = np.concatenate([c["nb"] for c in chains]); NS = np.concatenate([c["s"] for c in chains])
    return dict(S=S, RP=RP, rs=rs, NQ=NQ, NCH=NCH, NB=NB, NS=NS)


def get(url, timeout=600):
    for t in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa
            print("  retry", t + 1, url[:100], repr(e)[:120], flush=True); time.sleep(20 * (t + 1))
    raise RuntimeError(url)


def quadkey(lon, lat, z=9):
    n = 2 ** z; x = int((lon + 180) / 360 * n); la = math.radians(lat)
    y = int((1 - math.log(math.tan(la) + 1 / math.cos(la)) / math.pi) / 2 * n)
    q = ""
    for i in range(z, 0, -1):
        d = 0; m = 1 << (i - 1)
        if x & m: d += 1
        if y & m: d += 2
        q += str(d)
    return q


def extract(root="."):
    N = nodes(root); NQ = N["NQ"]; T = cKDTree(NQ)
    lon, lat = NQ[:, 0] / dyn.KX + 25, NQ[:, 1] / dyn.KY + 31.2
    qks = {quadkey(lo + dx, la + dy) for lo, la in zip(lon[::5], lat[::5]) for dx in (-0.012, 0, 0.012) for dy in (-0.012, 0, 0.012)}
    print("nodes", len(NQ), "quadkeys", len(qks), flush=True)
    B = []
    # buildings: Overture Maps (conflated Microsoft ML, Google Open Buildings, OSM and others), coastal strips only
    import subprocess, tempfile
    bins = np.floor((lon - 25) / 0.25).astype(int)
    for b in np.unique(bins):
        m = bins == b
        bb = (lon[m].min() - 0.008, lat[m].min() - 0.008, lon[m].max() + 0.008, lat[m].max() + 0.008)
        out = tempfile.mktemp(suffix=".geojsonseq")
        cmd = ["overturemaps", "download", "--bbox=" + ",".join(f"{v:.5f}" for v in bb), "-f", "geojsonseq", "--type=building", "-o", out]
        for t in range(3):
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                break
            print("  overture retry", b, r.stderr[-300:], flush=True); time.sleep(30)
        kept = 0
        if os.path.exists(out):
            with open(out) as f:
                for line in f:
                    line = line.strip().lstrip("\x1e")
                    if not line:
                        continue
                    try:
                        g = json.loads(line)["geometry"]; ring = g["coordinates"][0] if g["type"] == "Polygon" else g["coordinates"][0][0]
                    except Exception:  # noqa
                        continue
                    a = np.array(ring); x, y = dyn.xy(a[:, 0], a[:, 1]); cx, cy = x.mean(), y.mean()
                    if T.query([cx, cy], distance_upper_bound=800)[0] == np.inf:
                        continue
                    area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
                    B.append((cx, cy, area, 2)); kept += 1
            os.remove(out)
        print(f"  strip {25 + b * 0.25:.2f}E: {kept} buildings near the coast", flush=True)
    if not B:  # fallback: Microsoft tiles
        links = list(csv.DictReader(io.StringIO(get(MS_LINKS).decode())))
        for r in [r for r in links if r["QuadKey"] in qks]:
            for line in gzip.decompress(get(r["Url"])).splitlines():
                try:
                    g = json.loads(line)["geometry"]; a = np.array(g["coordinates"][0])
                except Exception:  # noqa
                    continue
                x, y = dyn.xy(a[:, 0], a[:, 1])
                if T.query([x.mean(), y.mean()], distance_upper_bound=800)[0] != np.inf:
                    B.append((x.mean(), y.mean(), 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))), 0))
    HAVE_OVERTURE = any(b[3] == 2 for b in B)
    # OpenStreetMap: protection, sea-front roads (and buildings only if Overture failed)
    import osmium
    pbf = "/tmp/egypt.osm.pbf"
    if not os.path.exists(pbf):
        open(pbf, "wb").write(get(PBF_URL, timeout=1800))
    P = []  # protection points (x, y, type)
    RD = []  # major-road points within 120 m of the shoreline
    PT = {"breakwater": 1, "groyne": 2, "revetment": 3, "seawall": 4, "dyke": 5, "retaining_wall": 6, "port": 9}

    def ptype(t):
        mm = t.get("man_made"); w = t.get("wall"); b = t.get("barrier")
        if mm in ("breakwater", "groyne", "revetment", "dyke"): return mm
        if w in ("sea_wall", "seawall") or b in ("sea_wall", "seawall") or mm in ("seawall", "sea_wall"): return "seawall"
        if b == "retaining_wall" or mm == "embankment": return "retaining_wall"
        if t.get("leisure") == "marina" or "harbour" in t or t.get("landuse") in ("port", "harbour") or t.get("industrial") == "port": return "port"
        return None

    class H(osmium.SimpleHandler):
        def way(self, w):
            t = {k.k: k.v for k in w.tags}
            isb = "building" in t; pt = ptype(t); hw = t.get("highway") in ("motorway", "trunk", "primary", "secondary", "tertiary", "motorway_link", "trunk_link", "primary_link")
            if not isb and not pt and not hw:
                return
            try:
                pts = np.array([(n.lon, n.lat) for n in w.nodes])
            except Exception:  # noqa
                return
            if len(pts) == 0:
                return
            x, y = dyn.xy(pts[:, 0], pts[:, 1])
            d, _ = T.query(np.c_[x, y], distance_upper_bound=800)
            if not np.isfinite(d).any():
                return
            if hw:
                if np.nanmin(d) <= 120:
                    for (x0, y0), (x1, y1) in zip(zip(x[:-1], y[:-1]), zip(x[1:], y[1:])):
                        k = max(2, int(math.hypot(x1 - x0, y1 - y0) / 15) + 1)
                        for f in np.linspace(0, 1, k):
                            RD.append((x0 + f * (x1 - x0), y0 + f * (y1 - y0)))
                if not isb and not pt:
                    return
            if isb and not HAVE_OVERTURE:
                area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
                B.append((x.mean(), y.mean(), area, 1))
            if pt:
                if pt == "retaining_wall" and np.nanmin(d) > 80:  # only walls right at the shoreline
                    return
                for (x0, y0), (x1, y1) in zip(zip(x[:-1], y[:-1]), zip(x[1:], y[1:])):
                    k = max(2, int(math.hypot(x1 - x0, y1 - y0) / 20) + 1)
                    for f in np.linspace(0, 1, k):
                        P.append((x0 + f * (x1 - x0), y0 + f * (y1 - y0), PT[pt]))
                if len(x) == 1:
                    P.append((x[0], y[0], PT[pt]))

    H().apply_file(pbf, locations=True, idx="flex_mem")
    B = np.array(B, float) if B else np.zeros((0, 4)); P = np.array(P, float) if P else np.zeros((0, 3))
    # drop OSM buildings that duplicate a Microsoft footprint (centroids within 8 m)
    if len(B) and not HAVE_OVERTURE:
        ms, om = B[B[:, 3] == 0], B[B[:, 3] == 1]
        if len(ms) and len(om):
            d, _ = cKDTree(ms[:, :2]).query(om[:, :2]); om = om[d > 8]
        B = np.vstack([ms, om])
    print("buildings near coast", len(B), "(Overture", int((B[:, 3] == 2).sum()), ", Microsoft", int((B[:, 3] == 0).sum()), ", OSM", int((B[:, 3] == 1).sum()), ")  protection points", len(P), flush=True)
    RD = np.array(RD, float) if RD else np.zeros((0, 2))
    print("major-road points near the shoreline", len(RD), flush=True)
    np.savez_compressed(f"{root}/{RAW}", rx=RD[:, 0], ry=RD[:, 1], bx=B[:, 0], by=B[:, 1], barea=B[:, 2], bsrc=B[:, 3].astype(np.int8),
                        px=P[:, 0], py=P[:, 1], pt=P[:, 2].astype(np.int8), updated=time.strftime("%Y-%m-%d"))


def analyze(root=".", s2=False):
    """s2=True: add the Sentinel-2 shoreline of the latest year(s) (data/s2/s2_dist.npz) to the DE Africa series -> data/threat_s2.json"""
    N = nodes(root); NQ, NCH, NB, NS, rs, RP = N["NQ"], N["NCH"], N["NB"], N["NS"], N["rs"], N["RP"]
    yrs = dyn.YRS.astype(float)
    D = np.where(rs["dist"] == -32768, np.nan, rs["dist"] / 10.0)
    s2info = None
    if s2:
        Z = np.load(f"{root}/data/s2/s2_dist.npz"); last = int(yrs[-1])
        extra = sorted(int(k[1:]) for k in Z.files if k.startswith("d") and int(k[1:]) > last)
        for y in extra:
            # difference method: Sentinel-2 change from the last DE Africa year, added to the DE Africa position of that year,
            # so any constant offset between the Sentinel-2 and DE Africa (Landsat) shorelines cancels out
            ch = Z[f"d{y}"].astype(float) - Z[f"d{last}"].astype(float)
            ch[~np.isfinite(ch) | (np.abs(ch) > 150)] = np.nan
            D = np.c_[D, D[:, -1] + ch]; yrs = np.r_[yrs, float(y)]
        a, b = Z[f"d{last}"], D[:, list(yrs).index(float(last))]; m = np.isfinite(a) & np.isfinite(b)
        s2info = dict(years=extra, base=last, measured=int(np.isfinite(D[:, -1]).sum()), points=int(len(D)),
                      offsetMedian=round(float(np.median(a[m] - b[m])), 1), offsetSpread=round(float(1.4826 * np.median(np.abs(a[m] - b[m] - np.median(a[m] - b[m])))), 1))
    px, py = dyn.xy(RP.lon.values, RP.lat.values)
    dn, inn = cKDTree(NQ).query(np.c_[px, py]); node = np.where(dn < 120, inn, -1)
    Dn = np.full((len(NQ), len(yrs)), np.nan)
    for nid in np.unique(node[node >= 0]):
        with np.errstate(all="ignore"):
            Dn[nid] = np.nanmedian(D[node == nid], axis=0)
    n = len(NQ)
    rate = np.full(n, np.nan); pval = np.full(n, np.nan); sd = np.full(n, np.nan); nsm = np.full(n, np.nan); rec = np.full(n, np.nan); prec = np.full(n, np.nan)
    for i in range(n):
        v = Dn[i]; m = np.isfinite(v)
        if m.sum() < 12:
            continue
        r = stats.linregress(yrs[m], v[m]); rate[i], pval[i] = r.slope, r.pvalue
        res = v[m] - (r.intercept + r.slope * yrs[m]); sd[i] = 1.4826 * np.median(np.abs(res - np.median(res)))
        idx = np.where(m)[0]; nsm[i] = v[idx[-1]] - v[idx[0]]
        mr = m & (yrs >= 2015)
        if mr.sum() >= 6:
            q = stats.linregress(yrs[mr], v[mr]); rec[i], prec[i] = q.slope, q.pvalue
    real = (rate <= -0.5) & (pval < 0.05) & (nsm < 0) & (np.abs(nsm) > 2 * np.maximum(sd, 2.5))
    accel = (rec <= -0.5) & (rec - rate <= -1.0) & (prec < 0.1)
    within = (rate < 0) & ~real & (np.abs(nsm) <= 2 * np.maximum(sd, 2.5))
    # exposure
    E = np.load(f"{root}/{RAW}")
    BX = np.c_[E["bx"], E["by"]]; BA = E["barea"]; TB = cKDTree(BX)
    n100 = np.array([len(x) for x in TB.query_ball_point(NQ, 100)]); n250 = np.array([len(x) for x in TB.query_ball_point(NQ, 250)])
    nvec = np.c_[np.sin(np.radians(NB)), np.cos(np.radians(NB))]
    beachW = np.full(n, np.nan); FP = np.full((n, 2), np.nan)
    for i, lst in enumerate(TB.query_ball_point(NQ, 400)):
        if not lst:
            continue
        v = BX[lst] - NQ[i]; land = (v @ nvec[i]) < 10
        if land.any():
            vv = v[land]; r = np.hypot(vv[:, 0], vv[:, 1]); d = r - 0.5 * np.sqrt(BA[lst][land]); k = int(np.argmin(d))
            beachW[i] = max(0.0, float(d[k]))
            FP[i] = NQ[i] + vv[k] * (beachW[i] / max(r[k], 1e-6))  # point on the building edge facing the sea
    if s2 and s2info:
        # beach width measured to the latest (Sentinel-2) shoreline: the shoreline moved seaward (+) or landward (-) since the base year
        sh = Dn[:, -1] - Dn[:, list(yrs).index(float(s2info["base"]))]
        ok = np.isfinite(sh) & np.isfinite(beachW)
        beachW[ok] = np.maximum(0.0, beachW[ok] + sh[ok])
    PX = np.c_[E["px"], E["py"]]; PT = E["pt"]
    prot = np.full(n, np.inf); port = np.full(n, np.inf); ptyp = np.zeros(n, int); pidx = np.full(n, -1)
    if len(PX):
        m = PT != 9
        if m.any():
            d, j = cKDTree(PX[m]).query(NQ); prot = d; ptyp = PT[m][j]; pidx = j
        if (~m).any():
            port = cKDTree(PX[~m]).query(NQ)[0]
    road = np.full(n, np.inf)
    if "rx" in E.files and len(E["rx"]):
        road = cKDTree(np.c_[E["rx"], E["ry"]]).query(NQ)[0]
    corniche = road <= 35  # a main road at the waterline: usually a seawall / promenade that OpenStreetMap does not map
    resid = (n250 >= 15) & (beachW <= 150)
    # persistent surf lines from Sentinel-2 (submerged / low-crested breakwaters and reefs), data/s2/surf.npz
    surf = np.full(n, np.inf); sfid = np.zeros(n, int)
    if os.path.exists(f"{root}/data/s2/surf.npz"):
        Z = np.load(f"{root}/data/s2/surf.npz")
        if len(Z["lon"]):
            d, j = cKDTree(np.c_[dyn.xy(Z["lon"], Z["lat"])]).query(NQ); surf = d; sfid = Z["fid"][j]
    unprot = (prot > 300) & (port > 300) & (surf > 300)
    narrow50, narrow30 = beachW <= 50, beachW <= 30
    cls = np.zeros(n, int)
    base = resid & unprot
    cls[base & narrow50] = 3
    cls[base & narrow50 & (real | accel | (rate <= -0.2))] = 2
    cls[base & narrow30 & (real | accel)] = 1
    cls[(cls > 0) & corniche] = 4  # needs a check: corniche frontage, protection likely but unmapped
    # stretches: consecutive classified nodes on a chain (gaps of one node allowed), at least 200 m
    nlon, nlat = NQ[:, 0] / dyn.KX + 25, NQ[:, 1] / dyn.KY + 31.2
    out = []
    for c in np.unique(NCH):
        idx = np.where(NCH == c)[0]; on = cls[idx] > 0; k = 0
        while k < len(idx):
            if not on[k]:
                k += 1; continue
            j = k
            while j + 1 < len(idx) and (on[j + 1] or (j + 2 < len(idx) and on[j + 2])):
                j += 1
            sl = idx[k:j + 1]; L = (NS[sl[-1]] - NS[sl[0]]) + 100
            if L >= 200:
                cc = cls[sl][cls[sl] > 0]; share = lambda k: float(np.isin(cls[sl], k).mean())
                best = 4 if share([4]) >= 0.5 else 1 if share([1]) >= 0.3 else 2 if share([1, 2]) >= 0.3 else 3; nb = len(set().union(*[set(x) for x in TB.query_ball_point(NQ[sl], 250)]))
                f = lambda a: None if not np.isfinite(a).any() else round(float(np.nanmedian(a)), 2)
                out.append(dict(cls=best, lon=round(float(nlon[sl].mean()), 5), lat=round(float(nlat[sl].mean()), 5), length_m=int(L),
                                a=[round(float(nlon[sl[0]]), 5), round(float(nlat[sl[0]]), 5)], b=[round(float(nlon[sl[-1]]), 5), round(float(nlat[sl[-1]]), 5)],
                                buildings=nb, beachMin=None if not np.isfinite(beachW[sl]).any() else round(float(np.nanmin(beachW[sl]))),
                                beachMed=f(beachW[sl]) and round(f(beachW[sl])), rate=f(rate[sl]), recent=f(rec[sl]), sd=f(sd[sl]), nsm=f(nsm[sl]),
                                real=round(float(real[sl].mean()), 2), accel=round(float(accel[sl].mean()), 2), protNear=None if not np.isfinite(prot[sl]).any() else int(np.nanmin(prot[sl]))))
            k = j + 1
    # stretch-level checks: urgent needs real erosion (>=50% of nodes) or acceleration on an eroding stretch;
    # a stretch whose shoreline positions scatter a lot (sd > 25 m: lagoon mouths, harbours, wet sand) drops one level
    for s in out:
        if s["cls"] == 1 and not (s["real"] >= 0.5 or (s["accel"] >= 0.5 and (s["rate"] or 0) < 0)):
            s["cls"] = 2
        if s["cls"] == 2 and (s["rate"] or 0) >= 0 and s["real"] < 0.3 and s["accel"] < 0.3:
            s["cls"] = 3
        s["noisy"] = bool((s["sd"] or 0) > 25)
        if s["noisy"] and s["real"] < 0.5 and s["cls"] in (1, 2):
            s["cls"] += 1
    out.sort(key=lambda s: (s["cls"], -(s["buildings"] or 0)))
    keep = np.where(np.arange(n) % 2 == 0)[0]
    st = np.where(real, 1, np.where(accel, 2, np.where(within, 3, np.where(rate >= 0.5, 4, 0))))
    g = lambda a, d=2: None if not np.isfinite(a) else round(float(a), d)
    rows = [[round(float(nlon[i]), 5), round(float(nlat[i]), 5), g(rate[i]), g(pval[i], 3), g(sd[i], 1), g(nsm[i], 1), g(rec[i]), int(st[i]),
             int(n250[i]), g(beachW[i], 0), None if not np.isfinite(prot[i]) else int(min(prot[i], 9999)), int(cls[i])] for i in keep]
    res = dict(updated=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), exposureDate=str(E["updated"]), period=[int(yrs[0]), int(yrs[-1])], recentFrom=2015, s2=s2info,
               counts=dict(nodes=int(n), real=int(real.sum()), accel=int(accel.sum()), within=int(within.sum()), A=int((cls == 1).sum()), B=int((cls == 2).sum()), C=int((cls == 3).sum()), K=int((cls == 4).sum()),
                           buildings=int(len(BX)), protPoints=int((PT != 9).sum()) if len(PT) else 0),
               nodes=dict(f=["lon", "lat", "rate", "p", "sd", "nsm", "recent", "state", "n250", "beachW", "prot", "cls"], r=rows), stretches=out)
    json.dump(res, open(f"{root}/data/{'threat_s2' if s2 else 'threat'}.json", "w"), ensure_ascii=False, separators=(",", ":"))
    # per-node arrays for data/threat_nodes.json (criteria recomputed in the browser)
    dT, jT = cKDTree(NQ).query(BX)
    own = {R: np.bincount(jT[dT <= R], minlength=n) for R in (100, 250, 500)}
    cnt = {R: np.array([len(x) for x in TB.query_ball_point(NQ, R)]) for R in (100, 250, 500)}
    shift = None
    if s2 and s2info:
        shift = Dn[:, -1] - Dn[:, list(yrs).index(float(s2info["base"]))]
    mP = PT != 9 if len(PX) else np.zeros(0, bool)
    res["_nodes"] = dict(ch=NCH, s=NS, lon=nlon, lat=nlat, nb=NB, bw=beachW, fx=FP[:, 0] / dyn.KX + 25, fy=FP[:, 1] / dyn.KY + 31.2,
                         cnt=cnt, own=own, prot=prot, pi=pidx, port=port, road=road, surf=surf, sfid=sfid,
                         series=dict(rate=rate, p=pval, sd=sd, nsm=nsm, rec=rec, prec=prec, shift=shift),
                         P=dict(lon=PX[mP, 0] / dyn.KX + 25, lat=PX[mP, 1] / dyn.KY + 31.2, t=PT[mP]) if len(PX) else None)
    print(json.dumps(res["counts"]), "stretches", len(out), "A", sum(s["cls"] == 1 for s in out), "B", sum(s["cls"] == 2 for s in out), "C", sum(s["cls"] == 3 for s in out), "corniche", sum(s["cls"] == 4 for s in out))
    return res


def export_nodes(root="."):
    """data/threat_nodes.json: every shoreline node with exposure and both shoreline series, compact columns"""
    a = analyze(root)["_nodes"]
    b = analyze(root, s2=True) if os.path.exists(f"{root}/data/s2/s2_dist.npz") else None
    def col(x, d=0, cap=None):
        x = np.asarray(x, float)
        if cap is not None:
            x = np.minimum(x, cap)
        return [None if not np.isfinite(v) else (int(round(v)) if d == 0 else round(float(v), d)) for v in x]
    def ser(S):
        o = dict(rate=col(S["rate"], 3), p=col(S["p"], 4), sd=col(S["sd"], 2), nsm=col(S["nsm"], 2), rec=col(S["rec"], 3), prec=col(S["prec"], 4))
        if S.get("shift") is not None:
            o["shift"] = col(S["shift"], 2)
        return o
    out = dict(updated=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()),
               note="per-node columns; distances in m; series dea = DE Africa 2000-2025, s2 = + Sentinel-2 (difference method)",
               period=dict(dea=[2000, 2025]), n=len(a["ch"]),
               ch=col(a["ch"]), s=col(a["s"]), lon=col(a["lon"], 5), lat=col(a["lat"], 5), nb=col(a["nb"]),
               bw=col(a["bw"], 1), fx=col(a["fx"], 5), fy=col(a["fy"], 5),
               c100=col(a["cnt"][100]), c250=col(a["cnt"][250]), c500=col(a["cnt"][500]),
               o100=col(a["own"][100]), o250=col(a["own"][250]), o500=col(a["own"][500]),
               prot=col(a["prot"], 0, 9999), pi=col(a["pi"]), port=col(a["port"], 0, 9999), road=col(a["road"], 0, 9999), surf=col(a["surf"], 0, 9999), sf=col(a["sfid"]),
               dea=ser(a["series"]), prot_pts=dict(lon=col(a["P"]["lon"], 5), lat=col(a["P"]["lat"], 5), t=col(a["P"]["t"])))
    if b:
        out["s2"] = ser(b["_nodes"]["series"]); out["s2info"] = b["s2"]; out["period"]["s2"] = b["period"]
    json.dump(out, open(f"{root}/data/threat_nodes.json", "w"), separators=(",", ":"))
    print("threat_nodes.json", round(os.path.getsize(f"{root}/data/threat_nodes.json") / 1e6, 2), "MB", flush=True)


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "all"
    if st in ("extract", "all"):
        extract()
    if st in ("analyze", "all"):
        analyze()
    if st in ("s2", "all") and os.path.exists("data/s2/s2_dist.npz"):
        analyze(s2=True)
    if st in ("nodes", "all", "s2"):
        export_nodes()
