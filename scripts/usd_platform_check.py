"""
Check an exported twin INSIDE a USD platform (NVIDIA Omniverse Script Editor, usdview's Python
shell, or Blender's Python console if it provides 'pxr').

1. Open the route's twin.usdc in the platform (Omniverse: File > Open).
2. Paste this whole file into the Script Editor and run it.
   It uses the stage that is open in the platform; outside a platform, set USD_PATH below.
3. Copy the printed report into a text file and send it back.

Expected values are read from expected.json next to the USD file (written by the pipeline)
if present; otherwise the attributes are only listed.
"""
import json
import os

USD_PATH = ""        # only needed outside a platform, e.g. r"C:\\data\\C_hydro_aware\\twin.usdc"


def open_stage():
    try:                                    # inside Omniverse Kit
        import omni.usd
        st = omni.usd.get_context().get_stage()
        if st is not None:
            return st, "Omniverse Kit " + str(getattr(__import__("omni.kit.app", fromlist=["app"]).get_app(), "get_build_version", lambda: "?")())
    except Exception:
        pass
    from pxr import Usd
    return Usd.Stage.Open(USD_PATH), "pxr " + ".".join(map(str, Usd.GetVersion()))


def main():
    from pxr import UsdGeom
    st, where = open_stage()
    path = st.GetRootLayer().realPath
    print("platform:", where)
    print("file:", path)
    print("upAxis:", UsdGeom.GetStageUpAxis(st), " metersPerUnit:", UsdGeom.GetStageMetersPerUnit(st))
    print("layer data:", dict(st.GetRootLayer().customLayerData))
    exp_file = os.path.join(os.path.dirname(path), "expected.json")
    expected = json.load(open(exp_file)) if os.path.exists(exp_file) else {}
    n = ok = tot = 0
    for prim in st.Traverse():
        attrs = {a.GetName()[6:]: a.Get() for a in prim.GetAttributes() if a.GetName().startswith("hydro:")}
        if not attrs:
            continue
        n += 1
        sid = attrs.get("struct_id", prim.GetName())
        line = f"{sid:14s} {attrs.get('struct_type', ''):14s}"
        for k in ("invert_a_m", "invert_b_m", "deck_m", "crest_m"):
            if k in attrs:
                line += f" {k}={attrs[k]:.3f}"
        exp = expected.get(sid, {})
        for k, v in exp.items():
            tot += 1
            g = attrs.get(k)
            ok += (str(g) == v) if isinstance(v, str) else (g is not None and abs(float(g) - float(v)) <= 1e-4)
        print(line)
    print(f"structures with hydro attributes: {n}")
    if tot:
        print(f"attribute values matching expected: {ok}/{tot} ({100 * ok / tot:.1f}%)")


main()
