"""Static attributes of ~1 km coastal segments along Egypt's Mediterranean coast -> data/segments.json.

Segments = DE Africa Coastlines v0.4.4 hotspots at 1 km scale (sea-facing only).
Per segment:
  shore normal (seaward bearing)            from the 2025 annual shoreline + Copernicus DEM
  crest height, crest distance, beach slope, from a Copernicus GLO-30 DEM transect (heights ~ EGM2008 ~ MSL)
  backshore low point
  buildings within 200/500 m, nearest       from OpenStreetMap (Overpass)
  building and major road (beach width proxy),
  critical facilities within 1 km,
  coastal protection structures within 800 m
  erosion rate, significance, certainty     from the DE Africa hotspot
Run by .github/workflows/segments.yml (needs internet); re-run yearly or when OSM improves.
"""
import json, math, os, time, urllib.parse, urllib.request
import numpy as np
import rasterio

os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", VSI_CACHE="TRUE", GDAL_CACHEMAX="512")
GS = "https://geoserver.digitalearth.africa/geoserver/wfs"
V = "coastlines:coastlines_v0_4_4_"
BB = (25.15, 30.8, 34.22, 31.95)
LAT0 = 31.2
KX, KY = 111320 * math.cos(math.radians(LAT0)), 110950.0
UA = {"User-Agent": "Egy_Shores coastal segments (github.com/AABOWARDA/Egy_Shores)"}


def get(url, data=None, timeout=240, tries=5):
    for t in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa
            print("  retry", t + 1, url[:90], repr(e)[:120], flush=True)
            time.sleep(15 * (t + 1))
    raise RuntimeError("failed: " + url[:120])


def wfs(tn):
    q = dict(service="WFS", version="1.0.0", request="GetFeature", outputFormat="application/json",
             srsName="EPSG:4326", typeName=V + tn, bbox=",".join(map(str, BB)))
    return json.loads(get(GS + "?" + urllib.parse.urlencode(q)))["features"]


def xy(lon, lat):
    return (np.asarray(lon) - 25.0) * KX, (np.asarray(lat) - LAT0) * KY


def ll(x, y):
    return x / KX + 25.0, y / KY + LAT0


# ---------------------------------------------------------------- DEM
class DEM:
    def __init__(self):
        self.ds = {}

    def _tile(self, lon, lat):
        la, lo = math.floor(lat), math.floor(lon)
        name = f"Copernicus_DSM_COG_10_N{la:02d}_00_E{lo:03d}_00_DEM"
        if name not in self.ds:
            try:
                self.ds[name] = rasterio.open(f"/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif")
            except Exception as e:  # tile over open sea does not exist
                print("  no DEM tile", name, repr(e)[:80])
                self.ds[name] = None
        return self.ds[name]

    def sample(self, lons, lats):
        out = np.full(len(lons), np.nan)
        groups = {}
        for i, (lo, la) in enumerate(zip(lons, lats)):
            groups.setdefault((math.floor(la), math.floor(lo)), []).append(i)
        for (la, lo), idx in groups.items():
            ds = self._tile(lo + 0.5, la + 0.5)
            if ds is None:
                out[idx] = 0.0  # open sea
                continue
            vals = [v[0] for v in ds.sample([(lons[i], lats[i]) for i in idx])]
            for i, v in zip(idx, vals):
                out[i] = np.nan if v < -1000 else float(v)
        return out


# ---------------------------------------------------------------- Overpass
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter",
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]


def overpass(q, rounds=3):
    for rnd in range(rounds):
        for ep in OVERPASS:
            try:
                raw = get(ep, data=urllib.parse.urlencode({"data": q}).encode(), tries=1, timeout=300)
                return json.loads(raw)["elements"]
            except Exception as e:  # noqa
                print("  overpass endpoint failed", ep, repr(e)[:90], flush=True)
                time.sleep(10)
        time.sleep(45 * (rnd + 1))
    raise RuntimeError("overpass failed")


POI_BITS = [("port", 1), ("power", 2), ("water", 4), ("hospital", 8), ("tourism", 16)]


def osm_chunk(coords):
    """buildings / major roads / facilities / protection around a polyline -> compact lists"""
    out = {"b": [], "r": [], "p": [], "pr": []}
    qb = f'[out:json][timeout:280];(way["building"](around:700,{coords});relation["building"](around:700,{coords}););out center qt;'
    qo = f"""[out:json][timeout:280];
way["highway"~"^(motorway|trunk|primary|secondary|tertiary)$"](around:700,{coords});out geom qt;
(nwr["landuse"="port"](around:1200,{coords});nwr["harbour"](around:1200,{coords});nwr["leisure"="marina"](around:1200,{coords});
 nwr["power"="plant"](around:1200,{coords});nwr["man_made"~"^(water_works|wastewater_plant|desalination_plant)$"](around:1200,{coords});
 nwr["amenity"="hospital"](around:1200,{coords});nwr["tourism"~"^(hotel|resort)$"](around:1200,{coords}););out center qt;
way["man_made"~"^(groyne|breakwater|dyke)$"](around:1000,{coords});out center qt;"""
    for e in overpass(qb):
        c = e.get("center")
        if c:
            out["b"].append([round(c["lon"], 6), round(c["lat"], 6)])
    for e in overpass(qo):
        tg = e.get("tags", {})
        c = e.get("center") or ({"lat": e["lat"], "lon": e["lon"]} if "lat" in e else None)
        if "highway" in tg and "geometry" in e:
            g = e["geometry"]
            for p, q in zip(g[:-1], g[1:]):
                out["r"].append([round(p["lon"], 6), round(p["lat"], 6), round(q["lon"], 6), round(q["lat"], 6)])
        elif tg.get("man_made") in ("groyne", "breakwater", "dyke") and c:
            out["pr"].append([round(c["lon"], 6), round(c["lat"], 6)])
        elif c:
            kind = ("port" if tg.get("landuse") == "port" or "harbour" in tg or tg.get("leisure") == "marina" else
                    "power" if tg.get("power") == "plant" else
                    "water" if tg.get("man_made") else
                    "hospital" if tg.get("amenity") == "hospital" else "tourism")
            out["p"].append([round(c["lon"], 6), round(c["lat"], 6), dict(POI_BITS)[kind]])
    return out


def osm_cached(key, pts):
    """cache per chunk in data/osm_cache so re-runs resume; split the chunk in halves if it keeps failing"""
    os.makedirs("data/osm_cache", exist_ok=True)
    fn = f"data/osm_cache/{key}.json"
    if os.path.exists(fn):
        return json.load(open(fn))
    def go(p, depth):
        coords = ",".join(f"{la:.5f},{lo:.5f}" for lo, la in p)
        try:
            return osm_chunk(coords)
        except Exception as e:  # noqa
            if depth >= 2 or len(p) < 6:
                raise
            print("  splitting chunk", key, "depth", depth + 1, flush=True)
            h = len(p) // 2
            a, b = go(p[: h + 1], depth + 1), go(p[h:], depth + 1)
            return {k: a[k] + b[k] for k in a}
    res = go(pts, 0)
    json.dump(res, open(fn, "w"), separators=(",", ":"))
    return res


def seg_dist(px, py, ax, ay, bx, by):
    """distance from points (px,py) [n] to segments a-b [m] -> [n,m]"""
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    L2[L2 == 0] = 1e-9
    t = ((px[:, None] - ax[None]) * dx[None] + (py[:, None] - ay[None]) * dy[None]) / L2[None]
    t = np.clip(t, 0, 1)
    cx, cy = ax[None] + t * dx[None], ay[None] + t * dy[None]
    return np.hypot(px[:, None] - cx, py[:, None] - cy)


def main():
    t0 = time.time()
    print("DE Africa: 2025 shoreline and 1 km hotspots", flush=True)
    sh = [f for f in wfs("shorelines_annual") if f["properties"].get("year") == "2025"]
    verts, lid = [], []
    for k, f in enumerate(sh):
        g = f["geometry"]
        for li, line in enumerate(g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]):
            for p in line:
                verts.append(p[:2]); lid.append(k * 1000 + li)
    verts = np.array(verts); lid = np.array(lid)
    VX, VY = xy(verts[:, 0], verts[:, 1])
    print("  2025 shoreline vertices:", len(verts))

    hs = wfs("hotspots_zoom_3")
    hs = [h for h in hs if BB[0] <= h["geometry"]["coordinates"][0] <= BB[2]]
    # keep sea-facing segments: within ~1.6 km of the northernmost 2025 shoreline in their longitude bin
    binw = 0.01
    vb = np.floor((verts[:, 0] - BB[0]) / binw).astype(int)
    maxlat = {}
    for b, la in zip(vb, verts[:, 1]):
        if la > maxlat.get(b, -99):
            maxlat[b] = la
    keep = []
    for h in hs:
        lo, la = h["geometry"]["coordinates"][:2]
        b = int((lo - BB[0]) // binw)
        ref = max(maxlat.get(b - 1, -99), maxlat.get(b, -99), maxlat.get(b + 1, -99))
        if ref > 0 and la >= ref - 0.015:
            keep.append(h)
    keep.sort(key=lambda h: h["geometry"]["coordinates"][0])
    print("  hotspots:", len(hs), "sea-facing kept:", len(keep), flush=True)

    n = len(keep)
    HLON = np.array([h["geometry"]["coordinates"][0] for h in keep])
    HLAT = np.array([h["geometry"]["coordinates"][1] for h in keep])
    HX, HY = xy(HLON, HLAT)

    # snap to the 2025 shoreline and get tangent
    SX, SY, TX, TY = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        d = np.hypot(VX - HX[i], VY - HY[i])
        j = int(np.argmin(d))
        same = np.where(lid == lid[j])[0]
        a = same[max(0, np.searchsorted(same, j) - 6)]
        b = same[min(len(same) - 1, np.searchsorted(same, j) + 6)]
        SX[i], SY[i] = VX[j], VY[j]
        tx, ty = VX[b] - VX[a], VY[b] - VY[a]
        L = math.hypot(tx, ty) or 1.0
        TX[i], TY[i] = tx / L, ty / L
    N1X, N1Y = -TY, TX  # one of the two normals

    dem = DEM()
    # choose the seaward normal: lower terrain 150-300 m out
    probes = []
    for s in (+1, -1):
        for dd in (150, 300):
            px, py = SX + s * N1X * dd, SY + s * N1Y * dd
            probes.append(ll(px, py))
    lons = np.concatenate([p[0] for p in probes]); lats = np.concatenate([p[1] for p in probes])
    ev = dem.sample(lons, lats).reshape(4, n)
    plus, minus = np.nanmean(ev[0:2], axis=0), np.nanmean(ev[2:4], axis=0)
    sgn = np.where(np.nan_to_num(plus, nan=0) < np.nan_to_num(minus, nan=0), 1, -1)
    tie = np.isclose(np.nan_to_num(plus), np.nan_to_num(minus), atol=0.3)
    sgn = np.where(tie, np.where(N1Y >= 0, 1, -1), sgn)  # fall back to north-facing
    NX, NY = sgn * N1X, sgn * N1Y  # seaward unit normal
    bearing = (np.degrees(np.arctan2(NX, NY)) + 360) % 360
    print("  normals done", round(time.time() - t0), "s", flush=True)

    # landward DEM transect 0..400 m every 15 m
    D = np.arange(0, 405, 15)
    lons, lats = [], []
    for dd in D:
        lo, la = ll(SX - NX * dd, SY - NY * dd)
        lons.append(lo); lats.append(la)
    E = dem.sample(np.concatenate(lons), np.concatenate(lats)).reshape(len(D), n)
    crest_zone = D <= 60
    crest = np.nanmax(E[crest_zone], axis=0)
    dcrest = D[crest_zone][np.nanargmax(np.nan_to_num(E[crest_zone], nan=-99), axis=0)]
    low = np.nanmin(E[~crest_zone], axis=0)
    slope = np.clip(np.nan_to_num(crest, nan=1.0) / np.maximum(dcrest, 20), 0.01, 0.2)
    print("  DEM transects done", round(time.time() - t0), "s", flush=True)

    # OpenStreetMap exposure, in longitude chunks along the coast
    nb200 = np.full(n, -1); nb500 = np.full(n, -1)
    dbuild = np.full(n, 9999.0); droad = np.full(n, 9999.0)
    pois = np.zeros(n, int); prot = np.zeros(n, int)
    edges = np.arange(BB[0], BB[2] + 0.5, 0.5)
    failed = []
    for c0, c1 in zip(edges[:-1], edges[1:]):
        idx = np.where((HLON >= c0) & (HLON < c1))[0]
        if not len(idx):
            continue
        sel = idx[:: max(1, len(idx) // 120)]
        try:
            o = osm_cached(f"{c0:.2f}", [(float(HLON[i]), float(HLAT[i])) for i in sel])
        except Exception as e:  # noqa
            print("  OSM chunk FAILED, exposure unknown:", c0, repr(e)[:80], flush=True)
            failed.append(round(float(c0), 2))
            continue
        px, py = SX[idx], SY[idx]
        lx, ly = -NX[idx], -NY[idx]
        nb200[idx] = 0; nb500[idx] = 0
        if o["b"]:
            b = np.array(o["b"])
            bx, by = xy(b[:, 0], b[:, 1])
            for k0 in range(0, len(idx), 200):  # memory-friendly blocks
                kk = slice(k0, k0 + 200)
                dx, dy = bx[None] - px[kk, None], by[None] - py[kk, None]
                dist = np.hypot(dx, dy)
                land = (dx * lx[kk, None] + dy * ly[kk, None]) > -20
                dl = np.where(land, dist, 1e9)
                ii = idx[kk]
                nb200[ii] = (dl <= 200).sum(1); nb500[ii] = (dl <= 500).sum(1)
                dbuild[ii] = np.minimum(dbuild[ii], dl.min(1))
        if o["r"]:
            r = np.array(o["r"])
            ax, ay = xy(r[:, 0], r[:, 1]); bx2, by2 = xy(r[:, 2], r[:, 3])
            for k0 in range(0, len(idx), 200):
                kk = slice(k0, k0 + 200)
                droad[idx[kk]] = np.minimum(droad[idx[kk]], seg_dist(px[kk], py[kk], ax, ay, bx2, by2).min(1))
        for (plo, pla, bit) in o["p"]:
            qx, qy = xy(plo, pla)
            near = np.hypot(px - qx, py - qy) <= 1000
            pois[idx[near]] |= int(bit)
        if o["pr"]:
            q = np.array(o["pr"]); qx, qy = xy(q[:, 0], q[:, 1])
            prot[idx] = (np.hypot(px[:, None] - qx[None], py[:, None] - qy[None]) <= 800).sum(1)
        print(f"  OSM {c0:.1f}-{c1:.1f}: segs {len(idx)} buildings {len(o['b'])} road segs {len(o['r'])} pois {len(o['p'])} protection {len(o['pr'])}", flush=True)

    SLON, SLAT = ll(SX, SY)
    beachw = np.minimum(dbuild, droad)
    cert = {"good": 1}
    rows = []
    for i, h in enumerate(keep):
        p = h["properties"]
        f = lambda v, d=1: None if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), d)
        rows.append([round(float(SLAT[i]), 5), round(float(SLON[i]), 5), int(round(bearing[i])),
                     f(crest[i]), int(dcrest[i]), f(low[i]), round(float(slope[i]), 3),
                     f(p.get("rate_time"), 2), f(p.get("sig_time"), 3), cert.get(p.get("certainty"), 0),
                     int(nb200[i]), int(nb500[i]), int(min(dbuild[i], 9999)), int(min(droad[i], 9999)), int(min(beachw[i], 9999)) if nb200[i] >= 0 else -1,
                     int(pois[i]), int(prot[i])])
    out = {"updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "fields": ["lat", "lon", "seaBearing", "crest_m", "crestDist_m", "backshoreLow_m", "slope", "rate_myr", "sig", "certGood",
                      "bld200", "bld500", "dBuild_m", "dRoad_m", "beachW_m", "poiBits", "protection"],
           "poiBits": dict(POI_BITS), "osmFailedChunks": failed,
           "sources": "DE Africa Coastlines v0.4.4 (hotspots 1 km, 2025 shoreline); Copernicus GLO-30 DEM; OpenStreetMap contributors (ODbL)",
           "seg": rows}
    os.makedirs("data", exist_ok=True)
    with open("data/segments.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, separators=(",", ":"))
    c = np.array([r[3] if r[3] is not None else np.nan for r in rows], float)
    print("DONE", n, "segments in", round(time.time() - t0), "s | crest median", np.nanmedian(c),
          "| beachW median", np.median(beachw), "| bld200>0:", int((nb200 > 0).sum()), "| failed chunks:", failed)


if __name__ == "__main__":
    main()
