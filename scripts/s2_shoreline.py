"""Annual shoreline from Sentinel-2 (Earth Search, collection sentinel-2-c1-l2a), measured on the DE Africa transects.

Method (as close as practical to DE Africa Coastlines):
  * all L2A scenes of the year with scene cloud cover < 40 %; pixels flagged by SCL as no data, saturated,
    cloud shadow, cloud (medium/high), cirrus or snow are masked
  * MNDWI = (green - swir16) / (green + swir16) from surface reflectance (B03 10 m, B11 20 m resampled to 10 m)
  * per-pixel annual median MNDWI; shoreline = sub-pixel 0 contour of the median composite
  * no tide correction (the Egyptian Mediterranean coast is microtidal, spring range ~0.3 m)
  * at every DE Africa rates point (on the latest DE Africa shoreline, ~30 m apart) the contour is intersected with a
    1 km transect along the local seaward normal; distance is signed, positive = seaward (same as DE Africa dist_YYYY)

Usage:
  python scripts/s2_shoreline.py run LON0 LON1 [YEARS]   -> data/s2/part_LON0_LON1.npz (+ lines)
  python scripts/s2_shoreline.py merge                    -> data/s2/s2_dist.npz, data/s2/compare.json, data/s2/shoreline_YYYY.json
"""
import concurrent.futures as cf, glob, json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dynamics as dyn  # noqa: E402

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "4")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
STAC = "https://earth-search.aws.element84.com/v1"
COL = "sentinel-2-c1-l2a"
CELL = 0.1          # degrees
RES = 10.0          # metres
BAD_SCL = [0, 1, 3, 8, 9, 10, 11]
OUT = "data/s2"


def dea_points(root="."):
    rs = np.load(f"{root}/data/raw/rates_series.npz")
    lon, lat = rs["lon"].astype(float), rs["lat"].astype(float)
    import threat  # noqa: E402  (shoreline chains and their seaward normals)
    N = threat.nodes(root)
    px, py = dyn.xy(lon, lat)
    d, j = cKDTree(N["NQ"]).query(np.c_[px, py])
    nb = np.where(d < 300, N["NB"][j], np.nan)
    return lon, lat, nb


def utm_epsg(lon):
    return 32600 + int((lon + 180) // 6) + 1


def scenes(bbox, year):
    from pystac_client import Client
    for t in range(5):
        try:
            cat = Client.open(STAC)
            items = list(cat.search(collections=[COL], bbox=bbox, datetime=f"{year}-01-01/{year}-12-31",
                                    query={"eo:cloud_cover": {"lt": 40}}, max_items=500).items())
            return items
        except Exception as e:  # noqa
            print("  stac retry", repr(e)[:120], flush=True); time.sleep(10 * (t + 1))
    return []


def band_scale(asset):
    rb = (asset.extra_fields.get("raster:bands") or [{}])[0]
    return float(rb.get("scale", 0.0001)), float(rb.get("offset", -0.1))


def read_scene(item, grid):
    import rasterio
    from rasterio.vrt import WarpedVRT
    from rasterio.enums import Resampling
    crs, transform, w, h = grid
    out = {}
    try:
        for key, rs in (("green", Resampling.bilinear), ("swir16", Resampling.bilinear), ("scl", Resampling.nearest)):
            a = item.assets[key]
            with rasterio.open(a.href) as src, WarpedVRT(src, crs=crs, transform=transform, width=w, height=h,
                                                         resampling=rs, src_nodata=0, nodata=0) as v:
                out[key] = v.read(1)
        sg, og = band_scale(item.assets["green"]); ss, os_ = band_scale(item.assets["swir16"])
        g = out["green"].astype(np.float32) * sg + og; s = out["swir16"].astype(np.float32) * ss + os_
        bad = np.isin(out["scl"], BAD_SCL) | (out["green"] == 0) | (out["swir16"] == 0)
        with np.errstate(all="ignore"):
            m = (g - s) / (g + s)
        m[bad | ~np.isfinite(m)] = np.nan
        if np.isfinite(m).mean() < 0.02:
            return None
        q = np.full(m.shape, -32768, np.int16); f = np.isfinite(m)
        q[f] = np.clip(np.round(m[f] * 10000), -10000, 10000).astype(np.int16)
        return q
    except Exception as e:  # noqa
        print("   read fail", item.id, repr(e)[:100], flush=True)
        return None


def composite(bbox, year):
    import rasterio.transform as rt
    from pyproj import Transformer
    lon0, lat0, lon1, lat1 = bbox
    epsg = utm_epsg((lon0 + lon1) / 2)
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    xs, ys = tr.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
    x0, x1 = np.floor(min(xs) / RES) * RES, np.ceil(max(xs) / RES) * RES
    y0, y1 = np.floor(min(ys) / RES) * RES, np.ceil(max(ys) / RES) * RES
    w, h = int((x1 - x0) / RES), int((y1 - y0) / RES)
    transform = rt.from_origin(x0, y1, RES, RES)
    items = scenes(bbox, year)
    # int16 stack filled in place; the median is taken in row blocks to keep memory low (busy delta cells have >200 scenes)
    stack = np.full((len(items), h, w), -32768, np.int16); k = 0
    with cf.ThreadPoolExecutor(8) as ex:
        for r in ex.map(lambda it: read_scene(it, (f"EPSG:{epsg}", transform, w, h)), items):
            if r is not None:
                stack[k] = r; k += 1
    if k < 5:
        return None, k, (epsg, transform)
    med = np.full((h, w), np.nan, np.float32)
    for r0 in range(0, h, 64):
        a = stack[:k, r0:r0 + 64].astype(np.float32); a[a == -32768] = np.nan
        with np.errstate(all="ignore"):
            m = np.nanmedian(a, axis=0) / 10000.0
        m[np.isfinite(a).sum(0) < 5] = np.nan
        med[r0:r0 + 64] = m
    del stack
    return med, k, (epsg, transform)


def contours(med, geo):
    from skimage import measure
    from pyproj import Transformer
    epsg, transform = geo
    f = np.where(np.isfinite(med), med, np.nan)
    cs = measure.find_contours(f, 0.0)
    tr = Transformer.from_crs(epsg, 4326, always_xy=True)
    lines = []
    for c in cs:
        if len(c) < 15:
            continue
        r, cc = c[:, 0], c[:, 1]
        x = transform.c + (cc + 0.5) * transform.a; y = transform.f + (r + 0.5) * transform.e
        lo, la = tr.transform(x, y)
        lines.append(np.c_[lo, la])
    return lines


def measure_on_transects(lines, lon, lat, nb, half=500.0):
    """signed distance (m, + seaward) from each point to the nearest contour crossing along its normal"""
    from shapely.geometry import LineString, MultiLineString, Point
    from shapely.strtree import STRtree
    if not lines:
        return np.full(len(lon), np.nan)
    L = [LineString(np.c_[dyn.xy(l[:, 0], l[:, 1])]) for l in lines]
    tree = STRtree(L)
    px, py = dyn.xy(lon, lat); out = np.full(len(lon), np.nan)
    for i in range(len(lon)):
        if not np.isfinite(nb[i]):
            continue
        nx, ny = np.sin(np.radians(nb[i])), np.cos(np.radians(nb[i]))
        T = LineString([(px[i] - half * nx, py[i] - half * ny), (px[i] + half * nx, py[i] + half * ny)])
        best = None
        for k in tree.query(T):
            g = L[int(k)].intersection(T)
            if g.is_empty:
                continue
            pts = [g] if g.geom_type == "Point" else [p for p in getattr(g, "geoms", []) if p.geom_type == "Point"]
            for p in pts:
                d = (p.x - px[i]) * nx + (p.y - py[i]) * ny
                if best is None or abs(d) < abs(best):
                    best = d
        if best is not None:
            out[i] = best
    return out


def run(lon0, lon1, years=(2025, 2026), root="."):
    lon, lat, nb = dea_points(root)
    sel = np.where((lon >= lon0) & (lon < lon1))[0]
    cells = sorted({(np.floor(lon[i] / CELL) * CELL, np.floor(lat[i] / CELL) * CELL) for i in sel})
    print(f"{len(sel)} DE Africa points, {len(cells)} cells of {CELL} deg", flush=True)
    D = {y: np.full(len(sel), np.nan) for y in years}; NS = {y: np.zeros(len(sel), np.int16) for y in years}
    LINES = {y: [] for y in years}
    pos = {g: k for k, g in enumerate(sel)}
    for (cx, cy) in cells:
        m = [i for i in sel if cx <= lon[i] < cx + CELL and cy <= lat[i] < cy + CELL]
        pad = 0.006
        bbox = (round(cx - pad, 4), round(cy - pad, 4), round(cx + CELL + pad, 4), round(cy + CELL + pad, 4))
        for y in years:
            t0 = time.time()
            med, n, geo = composite(bbox, y)
            if med is None:
                print(f"  cell {cx:.1f},{cy:.1f} {y}: only {n} usable scenes", flush=True); continue
            ls = contours(med, geo)
            d = measure_on_transects(ls, lon[m], lat[m], nb[m])
            for k, i in enumerate(m):
                D[y][pos[i]] = d[k]; NS[y][pos[i]] = n
            # keep only contour pieces near the DE Africa shoreline for display
            px, py = dyn.xy(lon[m], lat[m]); T = cKDTree(np.c_[px, py])
            for l in ls:
                lx, ly = dyn.xy(l[:, 0], l[:, 1]); near = T.query(np.c_[lx, ly])[0] < 400
                if near.mean() > 0.5:
                    LINES[y].append(np.round(l[::2], 5).tolist())
            print(f"  cell {cx:.1f},{cy:.1f} {y}: {n} scenes, {len(ls)} contours, measured {np.isfinite(d).sum()}/{len(m)}"
                  f" ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(f"{root}/{OUT}", exist_ok=True)
    tag = f"{lon0:.2f}_{lon1:.2f}"
    np.savez_compressed(f"{root}/{OUT}/part_{tag}.npz", idx=sel, years=np.array(years),
                        **{f"d{y}": D[y].astype(np.float32) for y in years}, **{f"n{y}": NS[y] for y in years})
    json.dump({str(y): LINES[y] for y in years}, open(f"{root}/{OUT}/lines_{tag}.json", "w"))


def merge(root="."):
    rs = np.load(f"{root}/data/raw/rates_series.npz"); n = len(rs["lon"])
    parts = sorted(glob.glob(f"{root}/{OUT}/part_*.npz"))
    years = sorted({int(y) for p in parts for y in np.load(p)["years"]})
    D = {y: np.full(n, np.nan, np.float32) for y in years}; NS = {y: np.zeros(n, np.int16) for y in years}
    L = {y: [] for y in years}
    for p in parts:
        z = np.load(p)
        for y in z["years"]:
            D[int(y)][z["idx"]] = z[f"d{y}"]; NS[int(y)][z["idx"]] = z[f"n{y}"]
        lj = json.load(open(p.replace("part_", "lines_").replace(".npz", ".json")))
        for y, ls in lj.items():
            L[int(y)] += ls
    np.savez_compressed(f"{root}/{OUT}/s2_dist.npz", **{f"d{y}": D[y] for y in years}, **{f"n{y}": NS[y] for y in years})
    # display copies: 0.25-degree strips (same indexing as data/dea), lines simplified to ~3 m
    from shapely.geometry import LineString
    os.makedirs(f"{root}/{OUT}/strips", exist_ok=True)
    for f in glob.glob(f"{root}/{OUT}/strips/*.json") + glob.glob(f"{root}/{OUT}/shoreline_*.json"):
        os.remove(f)
    for y in years:
        S = {}
        for l in L[y]:
            g = LineString(l).simplify(3e-5)
            c = [[round(x, 5), round(v, 5)] for x, v in g.coords]
            if len(c) >= 2:
                S.setdefault(int((c[0][0] - 25) // 0.25), []).append(c)
        for i, ls in S.items():
            json.dump(ls, open(f"{root}/{OUT}/strips/{y}_{i}.json", "w"), separators=(",", ":"))
        print(y, "strips", len(S), "lines", sum(len(v) for v in S.values()))
    # agreement with DE Africa where both exist
    dea = np.where(rs["dist"] == -32768, np.nan, rs["dist"] / 10.0); yrs = list(rs["years"])
    rep = {"points": int(n), "years": years}
    for y in years:
        rep[f"measured_{y}"] = int(np.isfinite(D[y]).sum())
        if y in yrs:
            a = D[y]; b = dea[:, yrs.index(y)]; m = np.isfinite(a) & np.isfinite(b)
            e = a[m] - b[m]
            rep[f"vs_dea_{y}"] = dict(n=int(m.sum()), median=float(np.median(e)), mad=float(1.4826 * np.median(np.abs(e - np.median(e)))),
                                      within10=float((np.abs(e) <= 10).mean()), within20=float((np.abs(e) <= 20).mean()))
    if len(years) >= 2:
        a, b = D[years[-1]], D[years[-2]]; m = np.isfinite(a) & np.isfinite(b)
        ch = a[m] - b[m]
        rep[f"change_{years[-2]}_{years[-1]}"] = dict(n=int(m.sum()), median=float(np.median(ch)),
                                                    p10=float(np.percentile(ch, 10)), p90=float(np.percentile(ch, 90)))
    json.dump(rep, open(f"{root}/{OUT}/compare.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        ys = tuple(int(v) for v in sys.argv[4].split(",")) if len(sys.argv) > 4 else (2025, 2026)
        run(float(sys.argv[2]), float(sys.argv[3]), ys)
    elif sys.argv[1] == "merge":
        merge()
