"""Load config/project.yaml with simple ${key} substitution inside the 'paths' block."""
import os
import re
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(path=None):
    path = path or os.path.join(ROOT, "config", "project.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    paths = cfg.get("paths", {})
    for _ in range(5):  # resolve nested ${...}
        for k, v in paths.items():
            if isinstance(v, str):
                paths[k] = re.sub(r"\$\{(\w+)\}", lambda m: str(paths.get(m.group(1), m.group(0))), v)
    cfg["paths"] = paths
    return cfg


def class_index(cfg):
    """Map class name -> integer id used in Pointcept 'segment' arrays."""
    return {name: i for i, name in enumerate(cfg["classes"])}


def source_map(cfg, scheme):
    """Return {source_las_code: target_id or -1} for a class_maps scheme."""
    idx = class_index(cfg)
    out = {}
    for code, target in cfg["class_maps"][scheme].items():
        out[int(code)] = -1 if target == -1 else idx[target]
    return out
