"""Raw inputs for the coastal-dynamics analysis (longshore transport + structure impacts).

Writes data/raw/:
  era5/c_<lat>_<lon>.npz   hourly ERA5-Ocean waves 2000-01-01..2025-12-31 (Open-Meteo marine API, model era5_ocean)
                           arrays: t0 (epoch hours of first record), hs (cm, int16), dir (deg, int16), tp (ds, int16)
  hotspots_series.json     DE Africa Coastlines v0.4.4 1 km hotspots: lon, lat, dist_2000..dist_2025 (m, relative to 2025)
  rates_series.npz         DE Africa 30 m rates-of-change points: lon, lat, rate, sig, dist_YYYY (dm, int16)
  structures.json          OpenStreetMap coastal structures / ports / industry within 1.5 km of the shoreline

Resumable: wave cells already on disk are skipped; Open-Meteo request weight is paced
(<= 500 per minute, <= 4500 per hour, stops at BUDGET per run).
Run by .github/workflows/dyn_fetch.yml.
"""
import calendar, json, math, os, sys, time, urllib.parse, urllib.request
import numpy as np

OUT = "data/raw"
os.makedirs(OUT + "/era5", exist_ok=True)
UA = {"User-Agent": "Egy_Shores coastal dynamics (github.com/AABOWARDA/Egy_Shores)"}
GS = "https://geoserver.digitalearth.africa/geoserver/wfs"
V = "coastlines:coastlines_v0_4_4_"
BB = (25.15, 30.8, 34.22, 31.95)
Y0, Y1 = 2000, 2025
BUDGET = float(os.environ.get("OM_BUDGET", "9000"))
ONLY = os.environ.get("ONLY", "all")  # all | waves | dea | osm


def get(url, data=None, timeout=300, tries=5, ok429=False):
    for t in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            body = e.read()[:300]
            print("  HTTP", e.code, url[:110], body, flush=True)
            if e.code == 429:
                if ok429:
                    return None
                time.sleep(70)
            elif e.code == 400:
                return b'{"error":true,"reason":' + json.dumps(body.decode("utf8", "replace")).encode() + b"}"
            else:
                time.sleep(15 * (t + 1))
        except Exception as e:  # noqa
            print("  retry", t + 1, url[:110], repr(e)[:150], flush=True)
            time.sleep(15 * (t + 1))
    raise RuntimeError("failed: " + url[:150])


# ------------------------------------------------------------------ waves
class Pace:
    def __init__(self):
        self.log = []  # (time, weight)
        self.total = 0.0

    def wait(self, w):
        while True:
            now = time.time()
            self.log = [x for x in self.log if now - x[0] < 3600]
            m = sum(x[1] for x in self.log if now - x[0] < 60)
            h = sum(x[1] for x in self.log)
            if m + w <= 500 and h + w <= 4500:
                break
            time.sleep(5)
        self.log.append((time.time(), w))
        self.total += w


MARINE = "https://marine-api.open-meteo.com/v1/marine"
VARS = "wave_height,wave_direction,wave_period,wave_peak_period"


def om(lat, lon, d0, d1, model="era5_ocean", var=VARS):
    q = dict(latitude=lat, longitude=lon, hourly=var, start_date=d0, end_date=d1,
             timezone="GMT", models=model, cell_selection="sea")
    return json.loads(get(MARINE + "?" + urllib.parse.urlencode(q)))


def probe():
    """Which model name/variables work, and which 0.5 deg cells off Egypt are sea."""
    for model in ("era5_ocean", "ecmwf_era5_ocean", "era5"):
        j = om(32.0, 30.0, "2001-01-01", "2001-01-02", model)
        ok = "hourly" in j and any(v is not None for v in j["hourly"].get("wave_height", []))
        print("probe model", model, "->", "OK" if ok else j.get("reason", j)[:200] if isinstance(j, dict) else j, flush=True)
        if ok:
            print("  vars:", {k: (v[:3] if isinstance(v, list) else v) for k, v in j["hourly"].items()}, j.get("latitude"), j.get("longitude"))
            return model
    raise SystemExit("no ERA5-Ocean model name worked")


def cells_needed():
    seg = json.load(open("data/segments.json"))
    F = seg["fields"]
    S = np.array([[r[F.index("lat")], r[F.index("lon")], r[F.index("seaBearing")]] for r in seg["seg"]], float)
    lat, lon, b = S[:, 0], S[:, 1], np.radians(S[:, 2])
    # point ~25 km seaward of every segment, rounded to the 0.5 deg grid
    kx = 111.32 * math.cos(math.radians(31.2))
    plat = lat + 25 * np.cos(b) / 110.95
    plon = lon + 25 * np.sin(b) / kx
    c = set()
    for a, o in zip(plat, plon):
        ra, ro = round(a * 2) / 2, round(o * 2) / 2
        c.add((max(ra, 31.5), ro))
    c = sorted(c, key=lambda t: (t[1], t[0]))
    # priority: every other longitude first, so a first partial run still covers the whole coast
    lons = sorted({o for _, o in c})
    pri = {o: (0 if i % 2 == 0 else 1) for i, o in enumerate(lons)}
    return sorted(c, key=lambda t: (pri[t[1]], t[1], t[0]))


def fetch_waves():
    model = probe()
    pace = Pace()
    cells = cells_needed()
    print("cells needed:", len(cells), cells, flush=True)
    meta_p = OUT + "/era5/cells.json"
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    for (la, lo) in cells:
        key = f"{la:.1f}_{lo:.1f}"
        fn = f"{OUT}/era5/c_{key}.npz"
        if os.path.exists(fn):
            continue
        per_year = 365 / 14 * 1.0  # weight of one year request (4 variables < 10)
        if pace.total + per_year * (Y1 - Y0 + 1) > BUDGET:
            print("budget reached, stopping; re-run the workflow later to continue", flush=True)
            break
        hs, di, tp, tps, t0 = [], [], [], [], None
        grid = None
        for y in range(Y0, Y1 + 1):
            pace.wait(per_year)
            j = om(la, lo, f"{y}-01-01", f"{y}-12-31", model)
            if "hourly" not in j:
                raise SystemExit(f"cell {key} year {y}: {j}")
            h = j["hourly"]
            if t0 is None:
                t0 = calendar.timegm(time.strptime(h["time"][0], "%Y-%m-%dT%H:%M")) // 3600
                grid = (j.get("latitude"), j.get("longitude"))
            hs += h["wave_height"]; di += h["wave_direction"]; tp += h["wave_period"]
            tps += h.get("wave_peak_period", [None] * len(h["time"]))
        A = lambda v, f: np.array([-1 if x is None else round(x * f) for x in v], np.int16)
        np.savez_compressed(fn, t0=np.int64(t0), hs=A(hs, 100), dir=A(di, 1), tm=A(tp, 10), tp=A(tps, 10))
        nn = sum(x is None for x in hs)
        meta[key] = dict(lat=la, lon=lo, grid=grid, n=len(hs), missing=nn, model=model)
        json.dump(meta, open(meta_p, "w"), indent=1)
        print(f"cell {key} grid={grid} n={len(hs)} missing={nn} weight_used={pace.total:.0f}", flush=True)


# ------------------------------------------------------------------ DE Africa series
def wfs(tn, bbox=BB, extra=None):
    q = dict(service="WFS", version="1.0.0", request="GetFeature", outputFormat="application/json",
             srsName="EPSG:4326", typeName=V + tn, bbox=",".join(map(str, bbox)))
    if extra:
        q.update(extra)
    return json.loads(get(GS + "?" + urllib.parse.urlencode(q)))["features"]


def fetch_dea():
    yrs = list(range(Y0, Y1 + 1))
    hs = wfs("hotspots_zoom_3")
    print("hotspots", len(hs), "fields", sorted(hs[0]["properties"].keys()), flush=True)
    rows = []
    for f in hs:
        p = f["properties"]; x, y = f["geometry"]["coordinates"][:2]
        rows.append([round(x, 5), round(y, 5), p.get("rate_time"), p.get("sig_time"), p.get("certainty")] +
                    [None if p.get(f"dist_{k}") is None else round(p[f"dist_{k}"], 1) for k in yrs])
    json.dump({"fields": ["lon", "lat", "rate", "sig", "certainty"] + [f"dist_{k}" for k in yrs], "rows": rows},
              open(OUT + "/hotspots_series.json", "w"), separators=(",", ":"))
    # 30 m rate points: in longitude strips to keep responses small
    L = []
    fields = None
    lo = BB[0]
    while lo < BB[2]:
        fs = wfs("rates_of_change", (lo, BB[1], min(lo + 0.5, BB[2]), BB[3]))
        if fs and fields is None:
            fields = sorted(fs[0]["properties"].keys()); print("rates fields", fields, flush=True)
        for f in fs:
            p = f["properties"]; x, y = f["geometry"]["coordinates"][:2]
            L.append([x, y, p.get("rate_time", np.nan), p.get("sig_time", np.nan), p.get("se_time", np.nan),
                      1 if p.get("certainty") == "good" else 0] +
                     [np.nan if p.get(f"dist_{k}") is None else p[f"dist_{k}"] for k in yrs])
        print(f"  rates strip {lo:.2f}: {len(fs)}", flush=True)
        lo += 0.5
    L = np.array(L, float)
    np.savez_compressed(OUT + "/rates_series.npz", lon=L[:, 0], lat=L[:, 1], rate=L[:, 2].astype(np.float32),
                        sig=L[:, 3].astype(np.float32), se=L[:, 4].astype(np.float32), good=L[:, 5].astype(np.int8),
                        dist=np.where(np.isnan(L[:, 6:]), -32768, np.round(L[:, 6:] * 10)).astype(np.int16),
                        years=np.array(yrs))
    print("rates points", len(L), flush=True)


# ------------------------------------------------------------------ OSM structures
PBF_URL = "https://download.geofabrik.de/africa/egypt-latest.osm.pbf"


def classify(t):
    mm, lu, ld = t.get("man_made"), t.get("landuse"), t.get("leisure")
    if mm in ("groyne",): return "groyne"
    if mm in ("breakwater",): return "breakwater"
    if mm in ("pier", "jetty", "quay"): return "pier"
    if mm == "dyke" or t.get("wall") == "sea_wall" or t.get("barrier") == "sea_wall": return "seawall"
    if ld == "marina" or "harbour" in t or lu in ("harbour", "port") or t.get("industrial") == "port" or \
            t.get("seamark:type") in ("harbour",): return "port"
    if mm in ("desalination_plant", "water_works", "wastewater_plant") or t.get("water_works"): return "water"
    if t.get("power") == "plant": return "power"
    if lu == "industrial" or t.get("industrial"): return "industrial"
    return None


def fetch_osm():
    import osmium
    seg = json.load(open("data/segments.json"))
    F = seg["fields"]
    S = np.array([[r[F.index("lon")], r[F.index("lat")]] for r in seg["seg"]], float)
    cell = 0.01
    near = set()
    for lo, la in S:
        i, j = int(math.floor(lo / cell)), int(math.floor(la / cell))
        for di in range(-2, 3):
            for dj in range(-2, 3):
                near.add((i + di, j + dj))
    ok = lambda lo, la: (int(math.floor(lo / cell)), int(math.floor(la / cell))) in near
    pbf = "/tmp/egypt.osm.pbf"
    if not os.path.exists(pbf):
        print("downloading", PBF_URL, flush=True)
        with urllib.request.urlopen(urllib.request.Request(PBF_URL, headers=UA), timeout=900) as r, open(pbf, "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
    out = []

    class H(osmium.SimpleHandler):
        def way(self, w):
            t = {k.k: k.v for k in w.tags}
            k = classify(t)
            if not k:
                return
            try:
                pts = [(n.lon, n.lat) for n in w.nodes]
            except Exception:  # noqa
                return
            if not pts or not any(ok(*p) for p in pts):
                return
            a = np.array(pts)
            closed = len(pts) > 3 and pts[0] == pts[-1]
            step = max(1, len(pts) // 40)
            out.append(dict(id=w.id, k=k, closed=closed, name=t.get("name:ar") or t.get("name") or t.get("name:en") or "",
                            start=t.get("start_date") or t.get("opening_date") or "",
                            tags={x: t[x] for x in ("man_made", "landuse", "industrial", "power", "leisure", "harbour", "operator") if x in t},
                            c=[round(float(a[:, 0].mean()), 5), round(float(a[:, 1].mean()), 5)],
                            g=[[round(x, 5), round(y, 5)] for x, y in pts[::step] + ([pts[-1]] if step > 1 else [])]))

        def node(self, n):
            t = {k.k: k.v for k in n.tags}
            k = classify(t)
            if k and ok(n.location.lon, n.location.lat):
                out.append(dict(id=-n.id, k=k, closed=False, name=t.get("name:ar") or t.get("name") or "",
                                start=t.get("start_date") or "", tags={}, c=[round(n.location.lon, 5), round(n.location.lat, 5)], g=[]))

    H().apply_file(pbf, locations=True, idx="flex_mem")
    from collections import Counter
    print("structures", len(out), Counter(o["k"] for o in out), flush=True)
    json.dump({"updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "items": out},
              open(OUT + "/structures.json", "w"), ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    do = {"dea", "osm", "waves"} if ONLY == "all" else set(ONLY.split(","))
    if "dea" in do:
        fetch_dea()
    if "osm" in do:
        fetch_osm()
    if "waves" in do:
        fetch_waves()
