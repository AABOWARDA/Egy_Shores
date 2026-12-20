"""Saved copy of DE Africa Coastlines v0.4.4 for Egypt's Mediterranean coast (fallback when the GeoServer is down).

data/dea/hotspots_zoom_{1,2,3}.json   GeoJSON, whole coast
data/dea/shorelines/<i>.json          annual shorelines 2000-2025, strip i = floor((lon-25)/0.25)
data/dea/rates/<i>.json               30 m rates-of-change points, same strips
data/dea/shp/*.zip                    Shapefiles of each layer (whole coast) for GIS use
data/dea/shorelines_s/, shorelines_o.json  light versions for small map scales (scripts/dea_simplify.py)
data/dea/updated.txt                  date of the copy
Lines crossing a strip edge appear in both strips (same feature id); the page removes duplicates.
"""
import json, os, time, urllib.parse, urllib.request

GS = "https://geoserver.digitalearth.africa/geoserver/wfs"
V = "coastlines:coastlines_v0_4_4_"
W, S, E, N = 25.15, 30.8, 34.22, 31.95
STRIP = 0.25
OUT = "data/dea"
UA = {"User-Agent": "Egy_Shores DE Africa cache (github.com/AABOWARDA/Egy_Shores)"}
KEEP = {"shorelines_annual": ["year", "certainty", "tide_datum"],
        "rates_of_change": ["rate_time", "se_time", "sig_time", "certainty", "nsm", "sce", "max_year", "min_year", "valid_obs", "valid_span", "outl_time"]}


def get(url, tries=5, timeout=300):
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa
            print("  retry", t + 1, repr(e)[:120], flush=True)
            time.sleep(20 * (t + 1))
    raise RuntimeError("failed " + url[:120])


def q(tn, bbox, fmt="application/json"):
    return GS + "?" + urllib.parse.urlencode(dict(service="WFS", version="1.0.0", request="GetFeature", outputFormat=fmt,
                                                  srsName="EPSG:4326", typeName=V + tn, bbox=",".join(map(str, bbox))))


def rnd(c):
    if isinstance(c[0], (int, float)):
        return [round(c[0], 6), round(c[1], 6)]
    return [rnd(x) for x in c]


def main():
    for sub in ("shorelines", "rates", "shp"):
        os.makedirs(f"{OUT}/{sub}", exist_ok=True)
    for z in (1, 2, 3):
        b = get(q(f"hotspots_zoom_{z}", (W, S, E, N)))
        j = json.loads(b); assert j["features"], z
        open(f"{OUT}/hotspots_zoom_{z}.json", "wb").write(b)
        print("hotspots", z, len(j["features"]), flush=True)
    for tn, sub in (("shorelines_annual", "shorelines"), ("rates_of_change", "rates")):
        i0, i1 = int((W - 25) // STRIP), int((E - 25) // STRIP)
        tot, size = 0, 0
        for i in range(i0, i1 + 1):
            x0, x1 = 25 + i * STRIP, 25 + (i + 1) * STRIP
            j = json.loads(get(q(tn, (max(x0, W), S, min(x1, E), N))))
            fs = [dict(type="Feature", id=f.get("id"), geometry=dict(type=f["geometry"]["type"], coordinates=rnd(f["geometry"]["coordinates"])),
                       properties={k: f["properties"].get(k) for k in KEEP[tn]}) for f in j["features"] if f.get("geometry")]
            p = f"{OUT}/{sub}/{i}.json"
            json.dump(dict(type="FeatureCollection", features=fs), open(p, "w"), separators=(",", ":"))
            tot += len(fs); size += os.path.getsize(p)
        print(tn, "features", tot, "MB", round(size / 1e6, 1), flush=True)
    for tn in ("shorelines_annual", "rates_of_change", "hotspots_zoom_3"):
        b = get(q(tn, (W, S, E, N), "SHAPE-ZIP"), timeout=600)
        if b[:2] != b"PK":
            print("shapefile not returned for", tn, b[:200]); continue
        p = f"{OUT}/shp/dea_coastlines_v0_4_4_egypt_med_{tn}.zip"
        if len(b) > 45e6:
            print("shapefile too large for the repository, skipped:", tn, round(len(b) / 1e6, 1), "MB"); continue
        open(p, "wb").write(b); print("shapefile", tn, round(len(b) / 1e6, 1), "MB", flush=True)
    import dea_simplify
    dea_simplify.main(OUT)
    open(f"{OUT}/updated.txt", "w").write(time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()))


if __name__ == "__main__":
    main()
