"""Persistent wave-breaking lines offshore from Sentinel-2: candidate submerged breakwaters and reefs.

A submerged (or low-crested) breakwater makes waves break on it in most images, so the same offshore pixels are white
water again and again, while breaking on a moving sand bar shifts and sun glint is random.

  * all Sentinel-2 L2A scenes 2025-2026 with scene cloud < 40 % (Earth Search, sentinel-2-c1-l2a)
  * per scene, valid = SCL not no-data / saturated / cloud shadow / cloud / cirrus / snow; scenes whose median NIR over
    the sea is above 0.04 (sun glint, haze) are skipped
  * white water = NIR (B08) > 0.10, blue (B02) > 0.12 and NIR/green > 0.55: foam is bright and spectrally flat, while
    clear, turbid or shallow-bottom water drops sharply into the NIR
  * frequency = white-water scenes / valid scenes, on a 10 m grid, only seaward of the DE Africa shoreline (20-1200 m)
  * persistent breaking = frequency >= 0.25 with >= 20 valid scenes; connected features whose skeleton is >= 80 m long,
    mean width <= 80 m (lines, not patches) and mean offshore distance 40-900 m are kept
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
FOAM_NIR = float(os.environ.get("SURF_NIR", 0.10)); FOAM_BLUE = float(os.environ.get("SURF_BLUE", 0.12))
FOAM_FLAT = float(os.environ.get("SURF_FLAT", 0.55)); FREQ = float(os.environ.get("SURF_FREQ", 0.25))
MINVALID, GLINT, MAXW = 20, float(os.environ.get("SURF_GLINT", 0.04)), 80.0
OUT = "data/s2"


def read_foam(item, grid, sea):
    import rasterio
    from rasterio.vrt import WarpedVRT
    from rasterio.enums import Resampling
    crs, transform, w, h = grid
    o = {}
    try:
        for key, rs in (("blue", Resampling.bilinear), ("green", Resampling.bilinear), ("nir", Resampling.bilinear), ("scl", Resampling.nearest)):
            with rasterio.open(item.assets[key].href) as src, WarpedVRT(src, crs=crs, transform=transform, width=w, height=h,
                                                                        resampling=rs, src_nodata=0, nodata=0) as v:
                o[key] = v.read(1)
        sc = {k: s2s.band_scale(item.assets[k]) for k in ("blue", "green", "nir")}
        b, g, n = (o[k].astype(np.float32) * sc[k][0] + sc[k][1] for k in ("blue", "green", "nir"))
        valid = ~np.isin(o["scl"], s2s.BAD_SCL) & (o["blue"] > 0) & (o["nir"] > 0) & sea
        if valid.sum() < 0.05 * sea.sum() or np.median(n[valid]) > GLINT:
            return None
        with np.errstate(all="ignore"):
            foam = valid & (n > FOAM_NIR) & (b > FOAM_BLUE) & (n / g > FOAM_FLAT)
        return valid, foam
    except Exception as e:  # noqa
        print("   read fail", item.id, repr(e)[:100], flush=True)
        return None


def grid_for(bbox):
    import rasterio.transform as rt
    from pyproj import Transformer
    lon0, lat0, lon1, lat1 = bbox
    epsg = s2s.utm_epsg((lon0 + lon1) / 2)
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    xs, ys = tr.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
    R = s2s.RES
    x0, x1 = np.floor(min(xs) / R) * R, np.ceil(max(xs) / R) * R
    y0, y1 = np.floor(min(ys) / R) * R, np.ceil(max(ys) / R) * R
    return epsg, rt.from_origin(x0, y1, R, R), int((x1 - x0) / R), int((y1 - y0) / R)


def offshore(epsg, transform, w, h, nodes):
    """offshore distance of every pixel from the nearest shoreline node, along that node's seaward normal"""
    from pyproj import Transformer
    tr = Transformer.from_crs(epsg, 4326, always_xy=True)
    cc, rr = np.meshgrid(np.arange(w), np.arange(h))
    X = transform.c + (cc + 0.5) * transform.a; Y = transform.f + (rr + 0.5) * transform.e
    lo, la = tr.transform(X.ravel(), Y.ravel()); lo, la = np.asarray(lo), np.asarray(la); px, py = dyn.xy(lo, la)
    NQ, NV = nodes
    d, j = cKDTree(NQ).query(np.c_[px, py], distance_upper_bound=1500)
    off = np.full(px.shape, np.nan); ok = np.isfinite(d)
    off[ok] = (px[ok] - NQ[j[ok], 0]) * NV[j[ok], 0] + (py[ok] - NQ[j[ok], 1]) * NV[j[ok], 1]
    return off.reshape(h, w), lo.reshape(h, w), la.reshape(h, w)


def cell_freq(bbox, grid, sea):
    epsg, transform, w, h = grid
    items = [it for y in YEARS for it in s2s.scenes(bbox, y)]
    nv = np.zeros((h, w), np.uint16); nf = np.zeros((h, w), np.uint16); k = 0
    with cf.ThreadPoolExecutor(8) as ex:
        for r in ex.map(lambda it: read_foam(it, (f"EPSG:{epsg}", transform, w, h), sea), items):
            if r is None:
                continue
            nv += r[0]; nf += r[1]; k += 1
    return nv, nf, k, len(items)


def features(nv, nf, off, lo, la, sea):
    """persistent breaking features seaward of the shoreline"""
    from scipy import ndimage
    from skimage.morphology import skeletonize
    with np.errstate(all="ignore"):
        f = np.where(nv >= MINVALID, nf / np.maximum(nv, 1), 0.0)
    m = (f >= FREQ) & sea
    m = ndimage.binary_closing(m, iterations=1) & sea
    lab, nlab = ndimage.label(m, structure=np.ones((3, 3)))
    sk = skeletonize(m)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        comp = lab[sl] == i
        s = sk[sl] & comp
        L = s.sum() * 10.0
        if L < 80:
            continue
        width = comp.sum() * 100.0 / L
        mo = float(np.nanmean(off[sl][comp]))
        if width > MAXW or not (40 <= mo <= 900):
            continue
        r_, c_ = np.nonzero(s)
        out.append(dict(lon=lo[sl][r_, c_], lat=la[sl][r_, c_], off=off[sl][r_, c_], freq=f[sl][r_, c_], length=L, meanoff=mo,
                        meanf=float(f[sl][comp].mean())))
    return out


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
        grid = grid_for(bbox)
        off, lo, la = offshore(*grid, (NQ, NV))
        sea = (off > 20) & (off < 1200)
        if sea.sum() < 100:
            continue
        nv, nf, k, ntot = cell_freq(bbox, grid, sea)
        if k < 10:
            print(f"  cell {cx:.1f},{cy:.1f}: only {k} of {ntot} scenes usable", flush=True); continue
        feats = features(nv, nf, off, lo, la, sea)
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
            print(f"    feature {np.mean(pts[:, 0]):.4f} {np.mean(pts[:, 1]):.4f} len {m.sum() * 10} off {F['meanoff']:.0f} freq {F['meanf']:.2f}", flush=True)
            lines.append(dict(id=fid, len=round(float(F["length"])), off=round(F["meanoff"]), freq=round(F["meanf"], 2),
                              c=np.round(pts, 5).tolist()))
        print(f"  cell {cx:.1f},{cy:.1f}: {k} of {ntot} scenes, {len(feats)} features, kept {kept} ({time.time() - t0:.0f}s)", flush=True)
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
    # length of each kept piece (cells cut features; the run stored the whole feature length)
    cnt = np.bincount(P[:, 2].astype(int), minlength=off + 1) if len(P) else np.zeros(1)
    for l in Ls:
        l["len"] = int(cnt[l["id"]] * 10)
    np.savez_compressed(f"{root}/{OUT}/surf.npz", lon=P[:, 0], lat=P[:, 1], fid=P[:, 2].astype(int), off=P[:, 3], freq=P[:, 4])
    json.dump(Ls, open(f"{root}/{OUT}/surf_lines.json", "w"), separators=(",", ":"))
    print("merged features", len(Ls), "points", len(P))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(float(sys.argv[2]), float(sys.argv[3]))
    else:
        merge()
