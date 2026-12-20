"""Light versions of the saved DE Africa shorelines for viewing at small map scales.

data/dea/shorelines/<i>.json (full resolution, ~30 m vertices) ->
data/dea/shorelines_s/<i>.json  (Douglas-Peucker, tolerance 0.0003 deg ~ 30 m; for zoom 9-11)
data/dea/shorelines_o.json      (whole coast, tolerance 0.002 deg ~ 200 m, years 2000/2005/.../2025; for zoom < 9)
"""
import glob, json, os
import numpy as np


def rdp(P, eps):
    P = np.asarray(P, float)
    if len(P) < 3:
        return P
    keep = np.zeros(len(P), bool); keep[0] = keep[-1] = True
    stack = [(0, len(P) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        A, B = P[a], P[b]; seg = B - A; L = np.hypot(*seg)
        Q = P[a + 1:b] - A
        d = np.abs(seg[0] * Q[:, 1] - seg[1] * Q[:, 0]) / L if L > 0 else np.hypot(Q[:, 0], Q[:, 1])
        i = int(np.argmax(d))
        if d[i] > eps:
            k = a + 1 + i; keep[k] = True; stack += [(a, k), (k, b)]
    return P[keep]


def simplify_feature(f, eps, nd):
    g = f["geometry"]
    parts = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
    out = []
    for c in parts:
        s = rdp(c, eps)
        if len(s) >= 2:
            out.append([[round(x, nd), round(y, nd)] for x, y in s])
    if not out:
        return None
    geom = dict(type="LineString", coordinates=out[0]) if len(out) == 1 else dict(type="MultiLineString", coordinates=out)
    return dict(type="Feature", id=f.get("id"), geometry=geom, properties=dict(year=f["properties"].get("year")))


def main(root="data/dea"):
    os.makedirs(f"{root}/shorelines_s", exist_ok=True)
    over = {}
    for p in sorted(glob.glob(f"{root}/shorelines/*.json")):
        fs = json.load(open(p))["features"]
        s = [x for x in (simplify_feature(f, 0.0003, 5) for f in fs) if x]
        json.dump(dict(type="FeatureCollection", features=s), open(f"{root}/shorelines_s/{os.path.basename(p)}", "w"), separators=(",", ":"))
        for f in fs:
            y = str(f["properties"].get("year"))
            if y.isdigit() and int(y) % 5 == 0:
                o = simplify_feature(f, 0.002, 4)
                if o:
                    over[o["id"] or len(over)] = o
    json.dump(dict(type="FeatureCollection", features=list(over.values())), open(f"{root}/shorelines_o.json", "w"), separators=(",", ":"))
    sz = lambda d: sum(os.path.getsize(x) for x in glob.glob(d)) / 1e6
    print(f"full {sz(root + '/shorelines/*.json'):.1f} MB -> light {sz(root + '/shorelines_s/*.json'):.1f} MB; overview {sz(root + '/shorelines_o.json'):.1f} MB")


if __name__ == "__main__":
    main()
