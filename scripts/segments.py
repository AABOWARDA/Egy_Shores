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


# ---------------------------------------------------------------- OpenStreetMap (Geofabrik Egypt extract, read with pyosmium)
POI_BITS = [("port", 1), ("power", 2), ("water", 4), ("hospital", 8), ("tourism", 16)]
PBF_URL = "https://download.geofabrik.de/africa/egypt-latest.osm.pbf"
ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary", "motorway_link", "trunk_link", "primary_link",
         "secondary_link", "tertiary_link", "residential", "unclassified", "living_street"}


def osm_features(seg_lon, seg_lat, pad_cells=2, cell=0.01):
    """buildings / roads / facilities / protection within ~1.5-2 km of the segments"""
    import osmium
    pbf = "/tmp/egypt.osm.pbf"
    if not os.path.exists(pbf):
        print("  downloading", PBF_URL, flush=True)
        with urllib.request.urlopen(urllib.request.Request(PBF_URL, headers=UA), timeout=900) as r, open(pbf, "wb") as f:
            while True:
                chunk = r.read(1 << 22)
                if not chunk:
                    break
                f.write(chunk)
        print("  downloaded MB", round(os.path.getsize(pbf) / 1e6), flush=True)
    near = set()
    for lo, la in zip(seg_lon, seg_lat):
        cx, cy = int(math.floor(lo / cell)), int(math.floor(la / cell))
        for dx in range(-pad_cells, pad_cells + 1):
            for dy in range(-pad_cells, pad_cells + 1):
                near.add((cx + dx, cy + dy))
    ok = lambda lo, la: (int(math.floor(lo / cell)), int(math.floor(la / cell))) in near
    out = {"b": [], "r": [], "p": [], "pr": []}

    def kind(t):
        if t.get("landuse") == "port" or "harbour" in t or t.get("leisure") == "marina":
            return 1
        if t.get("power") == "plant":
            return 2
        if t.get("man_made") in ("water_works", "wastewater_plant", "desalination_plant"):
            return 4
        if t.get("amenity") == "hospital":
            return 8
        if t.get("tourism") in ("hotel", "resort"):
            return 16
        return 0

    class H(osmium.SimpleHandler):
        def node(self, n):
            if not n.tags:
                return
            k = kind(n.tags)
            if k and n.location.valid() and ok(n.location.lon, n.location.lat):
                out["p"].append((n.location.lon, n.location.lat, k))

        def way(self, w):
            t = w.tags
            isb, hw, mm = "building" in t, t.get("highway"), t.get("man_made")
            k = kind(t)
            if not (isb or hw in ROADS or mm in ("groyne", "breakwater", "dyke") or k):
                return
            try:
                pts = [(nd.lon, nd.lat) for nd in w.nodes if nd.location.valid()]
            except Exception:  # noqa
                return
            if not pts:
                return
            if hw in ROADS:
                for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
                    m = max(1, int(max(abs(x2 - x1), abs(y2 - y1)) / 0.004))
                    if any(ok(x1 + (x2 - x1) * t / m, y1 + (y2 - y1) * t / m) for t in range(m + 1)):
                        out["r"].append((x1, y1, x2, y2))
                return
            cx = sum(p[0] for p in pts) / len(pts); cy = sum(p[1] for p in pts) / len(pts)
            if not ok(cx, cy):
                return
            if isb:
                out["b"].append((cx, cy))
            elif mm in ("groyne", "breakwater", "dyke"):
                out["pr"].append((cx, cy))
            elif k:
                out["p"].append((cx, cy, k))

    t0 = time.time()
    H().apply_file(pbf, locations=True, idx="flex_mem")
    print(f"  OSM read in {round(time.time() - t0)} s: buildings {len(out['b'])} road segs {len(out['r'])} facilities {len(out['p'])} protection {len(out['pr'])}", flush=True)
    return out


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
    nb200 = np.zeros(n, int); nb500 = np.zeros(n, int)
    dbuild = np.full(n, 9999.0); droad = np.full(n, 9999.0)
    pois = np.zeros(n, int); prot = np.zeros(n, int)
    failed = []
    o = osm_features(HLON, HLAT)
    B = np.array(o["b"]) if o["b"] else np.zeros((0, 2)); R = np.array(o["r"]) if o["r"] else np.zeros((0, 4))
    P = np.array(o["p"]) if o["p"] else np.zeros((0, 3)); PR = np.array(o["pr"]) if o["pr"] else np.zeros((0, 2))
    bX, bY = xy(B[:, 0], B[:, 1]); rAX, rAY = xy(R[:, 0], R[:, 1]); rBX, rBY = xy(R[:, 2], R[:, 3])
    pX, pY = xy(P[:, 0], P[:, 1]); qX, qY = xy(PR[:, 0], PR[:, 1])
    rminx, rmaxx = np.minimum(rAX, rBX), np.maximum(rAX, rBX)
    for i in range(n):
        px, py, lx, ly = SX[i], SY[i], -NX[i], -NY[i]
        m = (np.abs(bX - px) < 600) & (np.abs(bY - py) < 600)
        if m.any():
            dx, dy = bX[m] - px, bY[m] - py
            d = np.hypot(dx, dy); d = d[(dx * lx + dy * ly) > -20]
            if len(d):
                nb200[i] = int((d <= 200).sum()); nb500[i] = int((d <= 500).sum()); dbuild[i] = float(d.min())
        m = (rminx - 1500 < px) & (rmaxx + 1500 > px) & (np.minimum(rAY, rBY) - 1500 < py) & (np.maximum(rAY, rBY) + 1500 > py)
        if m.any():
            droad[i] = float(seg_dist(np.array([px]), np.array([py]), rAX[m], rAY[m], rBX[m], rBY[m]).min())
        m = np.hypot(pX - px, pY - py) <= 1000
        for bit in P[m, 2].astype(int):
            pois[i] |= int(bit)
        prot[i] = int((np.hypot(qX - px, qY - py) <= 800).sum())
    print("  exposure done", round(time.time() - t0), "s", flush=True)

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
