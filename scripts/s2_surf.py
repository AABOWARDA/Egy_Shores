"""Persistent wave-breaking lines offshore from Sentinel-2: candidate submerged breakwaters and reefs.

A submerged (or low-crested) breakwater makes waves break on it in most images, so the same offshore pixels are white
water again and again, while breaking on a moving sand bar shifts and sun glint is random.

  * all Sentinel-2 L2A scenes 2025-2026 with scene cloud < 40 % (Earth Search, sentinel-2-c1-l2a)
  * per scene, valid = SCL not no-data / saturated / cloud shadow / cloud / cirrus / snow;
    white water = NIR (B08) > 0.08 and blue (B02) > 0.10 (clear water is dark in NIR; foam is bright in every band)
  * frequency = white-water scenes / valid scenes, on a 10 m grid, only seaward of the DE Africa shoreline (20-1200 m)
  * persistent breaking = frequency >= 0.25 with >= 20 valid scenes; connected features whose skeleton is >= 80 m long
    and lie on average 40-900 m offshore are kept
Output: data/s2/surf_<lon0>_<lon1>.npz (feature points every ~10 m: lon, lat, feature id, offshore distance, frequency)
        and data/s2/surf_lines_<..>.json; `merge` joins them into data/s2/surf.npz and data/s2/surf_lines.json
"""
import concurrent.futures as cf, glob, json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dynamics as dyn  # noqa: E402
import s2_shoreline as s2s  # noqa: E402

YEARS = (2025, 2026)
FOAM_NIR, FOAM_BLUE, FREQ, MINVALID = 0.08, 0.10, 0.25, 20
OUT = "data/s2"


def read_foam(item, grid):
    import rasterio
    from rasterio.vrt import WarpedVRT
    from rasterio.enums import Resampling
    crs, transform, w, h = grid
    o = {}
    try:
        for key, rs in (("blue", Resampling.bilinear), ("nir", Resampling.bilinear), ("scl", Resampling.nearest)):
            with rasterio.open(item.assets[key].href) as src, WarpedVRT(src, crs=crs, transform=transform, width=w, height=h,
                                                                        resampling=rs, src_nodata=0, nodata=0) as v:
                o[key] = v.read(1)
        sb, ob = s2s.band_scale(item.assets["blue"]); sn, on = s2s.band_scale(item.assets["nir"])
        b = o["blue"].astype(np.float32) * sb + ob; n = o["nir"].astype(np.float32) * sn + on
        valid = ~np.isin(o["scl"], s2s.BAD_SCL) & (o["blue"] > 0) & (o["nir"] > 0)
        if valid.mean() < 0.05:
            return None
        return valid, valid & (n > FOAM_NIR) & (b > FOAM_BLUE)
    except Exception as e:  # noqa
        print("   read fail", item.id, repr(e)[:100], flush=True)
        return None


def cell_freq(bbox):
    import rasterio.transform as rt
    from pyproj import Transformer
    lon0, lat0, lon1, lat1 = bbox
    epsg = s2s.utm_epsg((lon0 + lon1) / 2)
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    xs, ys = tr.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
    R = s2s.RES
    x0, x1 = np.floor(min(xs) / R) * R, np.ceil(max(xs) / R) * R
    y0, y1 = np.floor(min(ys) / R) * R, np.ceil(max(ys) / R) * R
    w, h = int((x1 - x0) / R), int((y1 - y0) / R)
    transform = rt.from_origin(x0, y1, R, R)
    items = [it for y in YEARS for it in s2s.scenes(bbox, y)]
    nv = np.zeros((h, w), np.uint16); nf = np.zeros((h, w), np.uint16); k = 0
    with cf.ThreadPoolExecutor(8) as ex:
        for r in ex.map(lambda it: read_foam(it, (f"EPSG:{epsg}", transform, w, h)), items):
            if r is None:
                continue
            nv += r[0]; nf += r[1]; k += 1
    return nv, nf, k, epsg, transform


def features(nv, nf, epsg, transform, nodes):
    """persistent breaking features seaward of the shoreline"""
    from pyproj import Transformer
    from scipy import ndimage
    from skimage.morphology import skeletonize
    h, w = nv.shape
    with np.errstate(all="ignore"):
        f = np.where(nv >= MINVALID, nf / np.maximum(nv, 1), 0.0)
    # offshore distance of every pixel from the nearest shoreline node, along that node's seaward normal
    tr = Transformer.from_crs(epsg, 4326, always_xy=True)
    cc, rr = np.meshgrid(np.arange(w), np.arange(h))
    X = transform.c + (cc + 0.5) * transform.a; Y = transform.f + (rr + 0.5) * transform.e
    lo, la = tr.transform(X.ravel(), Y.ravel()); px, py = dyn.xy(np.asarray(lo), np.asarray(la))
    NQ, NV = nodes
    d, j = cKDTree(NQ).query(np.c_[px, py], distance_upper_bound=1500)
    off = np.full(px.shape, np.nan); ok = np.isfinite(d)
    off[ok] = (px[ok] - NQ[j[ok], 0]) * NV[j[ok], 0] + (py[ok] - NQ[j[ok], 1]) * NV[j[ok], 1]
    off = off.reshape(h, w)
    sea = (off > 20) & (off < 1200)
    m = (f >= FREQ) & sea
    m = ndimage.binary_closing(m, iterations=1) & sea
    lab, nlab = ndimage.label(m, structure=np.ones((3, 3)))
    sk = skeletonize(m)
    out = []
    for i in range(1, nlab + 1):
        comp = lab == i
        s = sk & comp
        L = s.sum() * 10.0
        if L < 80:
            continue
        mo = float(np.nanmean(off[comp]))
        if not (40 <= mo <= 900):
            continue
        r_, c_ = np.nonzero(s)
        out.append(dict(lon=np.asarray(lo).reshape(h, w)[r_, c_], lat=np.asarray(la).reshape(h, w)[r_, c_], off=off[r_, c_],
                        freq=f[r_, c_], length=L, meanoff=mo, meanf=float(f[comp].mean())))
    return out, f, off


def run(lon0, lon1, root="."):
    import threat
    N = threat.nodes(root)
    NQ = N["NQ"]; NB = N["NB"]; NV = np.c_[np.sin(np.radians(NB)), np.cos(np.radians(NB))]
    lon, lat = NQ[:, 0] / dyn.KX + 25, NQ[:, 1] / dyn.KY + 31.2
    sel = (lon >= lon0) & (lon < lon1)
    cells = sorted({(np.floor(a / s2s.CELL) * s2s.CELL, np.floor(b / s2s.CELL) * s2s.CELL) for a, b in zip(lon[sel], lat[sel])})
    print(f"{sel.sum()} shoreline nodes, {len(cells)} cells", flush=True)
    P = []; lines = []; fid = 0
    for (cx, cy) in cells:
        t0 = time.time(); pad = 0.012
        bbox = (round(cx - pad, 4), round(cy - pad, 4), round(cx + s2s.CELL + pad, 4), round(cy + s2s.CELL + pad, 4))
        nv, nf, k, epsg, transform = cell_freq(bbox)
        if k < 10:
            print(f"  cell {cx:.1f},{cy:.1f}: only {k} scenes", flush=True); continue
        feats, f, off = features(nv, nf, epsg, transform, (NQ, NV))
        kept = 0
        for F in feats:
            # keep the part inside this cell (cells overlap by the padding)
            m = (F["lon"] >= cx) & (F["lon"] < cx + s2s.CELL) & (F["lat"] >= cy) & (F["lat"] < cy + s2s.CELL)
            if m.sum() < 8:
                continue
            fid += 1; kept += 1
            for a, b, o, q in zip(F["lon"][m], F["lat"][m], F["off"][m], F["freq"][m]):
                P.append((a, b, fid, o, q))
            # display line: order the skeleton points along their main axis
            x, y = dyn.xy(F["lon"][m], F["lat"][m]); A = np.c_[x - x.mean(), y - y.mean()]
            u = np.linalg.svd(A, full_matrices=False)[2][0]; o_ = np.argsort(A @ u)
            pts = np.c_[F["lon"][m][o_], F["lat"][m][o_]][::2]
            lines.append(dict(id=fid, len=round(float(F["length"])), off=round(F["meanoff"]), freq=round(F["meanf"], 2),
                              c=np.round(pts, 5).tolist()))
        print(f"  cell {cx:.1f},{cy:.1f}: {k} scenes, {len(feats)} features, kept {kept} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(f"{root}/{OUT}", exist_ok=True)
    tag = f"{lon0:.2f}_{lon1:.2f}"
    P = np.array(P, float) if P else np.zeros((0, 5))
    np.savez_compressed(f"{root}/{OUT}/surf_{tag}.npz", lon=P[:, 0], lat=P[:, 1], fid=P[:, 2].astype(int), off=P[:, 3], freq=P[:, 4])
    json.dump(lines, open(f"{root}/{OUT}/surflines_{tag}.json", "w"), separators=(",", ":"))
    print("features", len(lines), "points", len(P), flush=True)


def merge(root="."):
    parts = sorted(glob.glob(f"{root}/{OUT}/surf_*_*.npz"))
    Ls, Ps = [], []; off = 0
    for p in parts:
        z = np.load(p); lj = json.load(open(p.replace("surf_", "surflines_").replace(".npz", ".json")))
        ids = {}
        for l in lj:
            off += 1; ids[l["id"]] = off; l["id"] = off; Ls.append(l)
        if len(z["lon"]):
            Ps.append(np.c_[z["lon"], z["lat"], [ids.get(int(i), 0) for i in z["fid"]], z["off"], z["freq"]])
    P = np.vstack(Ps) if Ps else np.zeros((0, 5))
    np.savez_compressed(f"{root}/{OUT}/surf.npz", lon=P[:, 0], lat=P[:, 1], fid=P[:, 2].astype(int), off=P[:, 3], freq=P[:, 4])
    json.dump(Ls, open(f"{root}/{OUT}/surf_lines.json", "w"), separators=(",", ":"))
    print("merged features", len(Ls), "points", len(P))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(float(sys.argv[2]), float(sys.argv[3]))
    else:
        merge()
