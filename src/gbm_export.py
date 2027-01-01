"""Compact LightGBM dump -> small JSON that web/src/ml/gbm.ts evaluates.

Format per tree: {"f":[feat...],"t":[thr...],"c":[cats|null...],"d":[flags...],
                  "l":[left...],"r":[right...],"v":[leaf values...]}
Child index >= 0 -> internal node, < 0 -> leaf ~idx.
flags bit0 = default_left, bit1..2 = missing_type (0 None, 1 Zero, 2 NaN)
"""
import json


def compact_tree(root):
    f, t, c, d, l, r, v = [], [], [], [], [], [], []

    def walk(n):
        if "leaf_value" in n:
            v.append(round(n["leaf_value"], 6))
            return ~(len(v) - 1)
        i = len(f)
        f.append(n["split_feature"]); t.append(None); c.append(None); d.append(0); l.append(0); r.append(0)
        if n["decision_type"] == "==":
            c[i] = [int(x) for x in str(n["threshold"]).split("||")]
            t[i] = 0
        else:
            t[i] = float(n["threshold"])
        mt = {"None": 0, "Zero": 1, "NaN": 2}[n.get("missing_type", "None")]
        d[i] = (1 if n.get("default_left", True) else 0) | (mt << 1)
        l[i] = walk(n["left_child"])
        r[i] = walk(n["right_child"])
        return i

    walk(root)
    return {"f": f, "t": t, "c": c, "d": d, "l": l, "r": r, "v": v}


def compact_dump(booster, num_class):
    dump = booster.dump_model()
    return {"num_class": num_class, "feature_names": dump["feature_names"],
            "trees": [compact_tree(ti["tree_structure"]) for ti in dump["tree_info"]]}


def save(booster, num_class, path):
    s = json.dumps(compact_dump(booster, num_class), separators=(",", ":"))
    # trim float noise
    path.write_text(s)
    return len(s)
