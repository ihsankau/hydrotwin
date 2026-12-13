"""
Minimal binary glTF (GLB) writer and reader for hydro twin content.

Supports: triangle meshes (POSITION float32, uint32 indices), an optional per-vertex feature id
(_FEATURE_ID_0, EXT_mesh_features) and one EXT_structural_metadata property table.
"""
import json
import struct

import numpy as np

FLOAT, UINT, USHORT = 5126, 5125, 5123


class _Buf:
    def __init__(self):
        self.data = bytearray()
        self.views = []

    def add(self, arr_bytes, target=None, align=8):
        while len(self.data) % align:
            self.data += b"\x00"
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(arr_bytes)}
        if target:
            view["target"] = target
        self.data += arr_bytes
        self.views.append(view)
        return len(self.views) - 1


def write_glb(path, meshes, metadata=None, extras=None):
    """
    meshes: list of dict(name, positions (N,3) float array in glTF axes, indices (M,3) uint32,
                         feature_ids (N,) optional ints)
    metadata: dict(class_name, properties: {name: (type, values)}) for EXT_structural_metadata,
              type in {'STRING', 'FLOAT64', 'FLOAT32', 'UINT32'}; count = len(values)
    """
    buf = _Buf()
    gltf = {"asset": {"version": "2.0", "generator": "hydrotwin"}, "scenes": [{"nodes": []}], "scene": 0,
            "nodes": [], "meshes": [], "accessors": [], "bufferViews": []}
    if extras:
        gltf["asset"]["extras"] = extras
    used_ext = set()
    for m in meshes:
        pos = np.ascontiguousarray(m["positions"], dtype=np.float32)
        idx = np.ascontiguousarray(m["indices"], dtype=np.uint32).reshape(-1)
        vp = buf.add(pos.tobytes(), target=34962)
        gltf["accessors"].append({"bufferView": vp, "componentType": FLOAT, "count": len(pos), "type": "VEC3",
                                  "min": pos.min(0).tolist(), "max": pos.max(0).tolist()})
        a_pos = len(gltf["accessors"]) - 1
        vi = buf.add(idx.tobytes(), target=34963)
        gltf["accessors"].append({"bufferView": vi, "componentType": UINT, "count": int(idx.size), "type": "SCALAR"})
        a_idx = len(gltf["accessors"]) - 1
        prim = {"attributes": {"POSITION": a_pos}, "indices": a_idx, "mode": 4}
        if m.get("feature_ids") is not None:
            fid = np.ascontiguousarray(m["feature_ids"], dtype=np.float32)
            vf = buf.add(fid.tobytes(), target=34962)
            gltf["accessors"].append({"bufferView": vf, "componentType": FLOAT, "count": len(fid), "type": "SCALAR"})
            prim["attributes"]["_FEATURE_ID_0"] = len(gltf["accessors"]) - 1
            fdef = {"featureCount": int(m.get("feature_count") or np.unique(fid).size), "attribute": 0}
            if metadata:
                fdef["propertyTable"] = 0
            prim["extensions"] = {"EXT_mesh_features": {"featureIds": [fdef]}}
            used_ext.add("EXT_mesh_features")
        gltf["meshes"].append({"name": m["name"], "primitives": [prim]})
        node = {"name": m["name"], "mesh": len(gltf["meshes"]) - 1}
        if m.get("extras"):
            node["extras"] = m["extras"]          # core glTF app data: kept by generic tools (assimp, Blender)
        gltf["nodes"].append(node)
        gltf["scenes"][0]["nodes"].append(len(gltf["nodes"]) - 1)

    if metadata:
        cls, props = metadata["class_name"], metadata["properties"]
        count = len(next(iter(props.values()))[1])
        schema_props, table_props = {}, {}
        for name, (typ, values) in props.items():
            if typ == "STRING":
                enc = [str(v).encode("utf-8") for v in values]
                if sum(len(e) for e in enc) == 0:          # all empty: omit (a 0-byte bufferView is invalid glTF)
                    schema_props[name] = {"type": "STRING"}
                    continue
                offsets = np.cumsum([0] + [len(e) for e in enc]).astype(np.uint32)
                v_vals = buf.add(b"".join(enc))
                v_offs = buf.add(offsets.tobytes())
                schema_props[name] = {"type": "STRING"}
                table_props[name] = {"values": v_vals, "stringOffsets": v_offs}
            else:
                dt = {"FLOAT64": np.float64, "FLOAT32": np.float32, "UINT32": np.uint32}[typ]
                v_vals = buf.add(np.asarray(values, dtype=dt).tobytes())
                schema_props[name] = {"type": "SCALAR", "componentType": typ}
                table_props[name] = {"values": v_vals}
        gltf["extensions"] = {"EXT_structural_metadata": {
            "schema": {"id": "hydrotwin", "classes": {cls: {"properties": schema_props}}},
            "propertyTables": [{"class": cls, "count": count, "properties": table_props}]}}
        used_ext.add("EXT_structural_metadata")
    if used_ext:
        gltf["extensionsUsed"] = sorted(used_ext)
    gltf["bufferViews"] = buf.views
    while len(buf.data) % 4:
        buf.data += b"\x00"
    gltf["buffers"] = [{"byteLength": len(buf.data)}]
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(js) % 4:
        js += b" "
    total = 12 + 8 + len(js) + 8 + len(buf.data)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(buf.data), 0x004E4942) + bytes(buf.data))
    return path


def read_glb(path):
    """Return (gltf_json, meshes[{name, positions(float32), indices, feature_ids}], property_table dict)."""
    raw = open(path, "rb").read()
    jlen = struct.unpack_from("<I", raw, 12)[0]
    gltf = json.loads(raw[20:20 + jlen])
    bin_ = raw[20 + jlen + 8:]

    def view_bytes(vi):
        v = gltf["bufferViews"][vi]
        return bin_[v.get("byteOffset", 0): v.get("byteOffset", 0) + v["byteLength"]]

    def acc(ai):
        a = gltf["accessors"][ai]
        dt = {FLOAT: np.float32, UINT: np.uint32, USHORT: np.uint16}[a["componentType"]]
        n = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        arr = np.frombuffer(view_bytes(a["bufferView"]), dtype=dt, count=a["count"] * n)
        return arr.reshape(-1, n) if n > 1 else arr

    meshes = []
    for m in gltf["meshes"]:
        p = m["primitives"][0]
        meshes.append({"name": m.get("name"), "positions": acc(p["attributes"]["POSITION"]),
                       "indices": acc(p["indices"]).reshape(-1, 3),
                       "feature_ids": acc(p["attributes"]["_FEATURE_ID_0"]) if "_FEATURE_ID_0" in p["attributes"] else None})
    table = {}
    md = gltf.get("extensions", {}).get("EXT_structural_metadata")
    if md:
        pt = md["propertyTables"][0]
        sch = md["schema"]["classes"][pt["class"]]["properties"]
        for name, tp in pt["properties"].items():
            if sch[name]["type"] == "STRING":
                offs = np.frombuffer(view_bytes(tp["stringOffsets"]), dtype=np.uint32)
                vals = view_bytes(tp["values"])
                table[name] = [vals[offs[i]:offs[i + 1]].decode("utf-8") for i in range(pt["count"])]
            else:
                dt = {"FLOAT64": np.float64, "FLOAT32": np.float32, "UINT32": np.uint32}[sch[name]["componentType"]]
                table[name] = np.frombuffer(view_bytes(tp["values"]), dtype=dt, count=pt["count"]).tolist()
    return gltf, meshes, table
