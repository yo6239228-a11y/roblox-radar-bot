#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out. A game is eligible when its total visits are under 25,000;
it breaks out when its visits plus the next 30 days reach 100,000.

Method: a bagged gradient-boosted tree ensemble (histogram binning,
depth 2, nine bags sharing one set of bin edges), fitted offline on the
12 public practice snapshots (2,325 eligible games, 68 breakouts), scores
every eligible game with a breakout probability. Features describe the
game's recent daily-visit level and growth, its favorites share and
session length (staying power), its age, trajectory shape, several
capped-growth projections of the next 30 days, the game's percentile
ranks inside its own snapshot, and aggregates over all games by the same
creator in the snapshot (how many, their size, whether the creator already
has an established game, their typical favorites share and best growth).
A platform-drift statistic (the established games' last-3-days vs
first-3-days daily visits) classifies the week: in a dying week the
answer is an empty list; viral, quiet and normal weeks use different
probability bars and list lengths, because every extra pick dilutes the
score, and a week whose top candidates carry almost no total breakout
probability is also answered empty. The fitted model ships as model.json
(bin edges and trees, plain text). Pure standard library, no network,
deterministic.
"""

import bisect
import json
import math
import os
import sys

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.json")

# ---------------- features (identical to the training pipeline) ----------------

def _slope(xs):
    n = len(xs)
    mx = (n - 1) / 2.0
    my = sum(xs) / n
    num = sum((i - mx) * (x - my) for i, x in enumerate(xs))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def game_features(g):
    dv = [float(x) for x in g["daily_visits"]]
    n = len(dv)
    visits = g["visits"]
    fav_ratio = g["favorites"] / visits if visits > 0 else 0.0
    sess = float(g["avg_session_min"])
    age = g["days_since_release"]
    last3 = sum(dv[-3:]) / 3.0
    mean14 = sum(dv) / n if n else 0.0
    logs = [math.log(x + 1.0) for x in dv]
    slope14 = _slope(logs) if n >= 2 else 0.0
    slope7 = _slope(logs[-7:]) if n >= 7 else slope14
    first3 = sum(dv[:3])
    active = sum(1 for x in dv if x > 0)
    s14 = sum(dv)
    last_share = dv[-1] / s14 if s14 > 0 else 0.0
    mean_act = s14 / active if active else 0.0
    var = sum((x - mean_act) ** 2 for x in dv if x > 0) / active if active else 0.0
    cv = math.sqrt(var) / mean_act if mean_act > 0 else 0.0
    return {
        "log_level": math.log(last3 + 1.0),
        "log_mean": math.log(mean14 + 1.0),
        "slope14": slope14,
        "slope7": slope7,
        "log_visits": math.log(visits + 1.0),
        "fav_ratio": fav_ratio,
        "sess": sess,
        "log_age": math.log(age) if age > 0 else 0.0,
        "active": float(active),
        "last_share": last_share,
        "cv": cv,
        "log_first3": math.log(first3 + 1.0),
        "last3": last3,
    }


def feats3(g):
    f = game_features(g)
    dv = [float(x) for x in g["daily_visits"]]
    logs = [math.log(x + 1.0) for x in dv]
    slope_first = _slope(logs[:7]) if len(logs) >= 7 else f["slope14"]
    accel = f["slope7"] - slope_first
    last3 = f["last3"]
    need = 100000.0 - g["visits"]

    def proj_ratio(gr):
        gr = min(max(gr, -0.05), 0.40)
        proj = last3 * sum((1.0 + gr) ** t for t in range(1, 31))
        return math.log((proj + 1.0) / need) if need > 0 else 10.0

    gr_obs = math.exp(f["slope14"]) - 1.0
    return [f["log_level"], f["log_mean"], f["slope14"], f["slope7"], accel,
            f["log_visits"], f["fav_ratio"] * 20.0, f["sess"] / 10.0, f["log_age"],
            f["active"], f["last_share"] * 5.0, f["cv"],
            proj_ratio(0.0), proj_ratio(0.05), proj_ratio(0.10), proj_ratio(gr_obs),
            max(f["slope14"], 0.0), f["fav_ratio"] * f["sess"],
            f["fav_ratio"] * 20.0 * max(f["slope14"], 0.0)]


def creator_context(games):
    """Aggregates over all games of each creator in the snapshot."""
    by = {}
    for g in games:
        by.setdefault(g.get("creator"), []).append(g)
    ctx = {}
    for c, gs in by.items():
        slopes = []
        favs = []
        for g in gs:
            dv = [float(x) for x in g["daily_visits"]]
            logs = [math.log(x + 1.0) for x in dv]
            slopes.append(_slope(logs) if len(logs) >= 2 else 0.0)
            favs.append(g["favorites"] / g["visits"] if g["visits"] > 0 else 0.0)
        ctx[c] = (float(len(gs)),
                  math.log(max(g["visits"] for g in gs) + 1.0),
                  math.log(sum(g["visits"] for g in gs) + 1.0),
                  1.0 if any(g["visits"] >= 25000 for g in gs) else 0.0,
                  sum(favs) / len(favs),
                  max(slopes),
                  float(len(gs) - 1))
    return ctx


def snap_features(games):
    """feats3 + within-snapshot percentiles + creator aggregates (29 features)."""
    elig = [g for g in games if g["visits"] < 25000]
    base = {g["id"]: feats3(g) for g in elig}
    if not elig:
        return {}
    cols = {}
    for idx in (0, 2, 6):
        cols[idx] = sorted(base[g["id"]][idx] for g in elig)

    def pct(idx, v):
        vals = cols[idx]
        if len(vals) <= 1:
            return 0.0
        return (bisect.bisect_right(vals, v) - 1) / (len(vals) - 1)

    ctx = creator_context(games)
    out = {}
    for g in elig:
        b = base[g["id"]]
        out[g["id"]] = (b + [pct(0, b[0]), pct(2, b[2]), pct(6, b[6])]
                        + list(ctx[g.get("creator")]))
    return out


def drift_est(games):
    est = [g for g in games if g["visits"] >= 25000]
    a = sum(sum(g["daily_visits"][:3]) for g in est)
    b = sum(sum(g["daily_visits"][-3:]) for g in est)
    return b / a if a else 1.0


# ---------------- model ----------------

def _bin_index(edges, x):
    i = bisect.bisect_right(edges, x) - 1
    if i < 0:
        return 0
    top = len(edges) - 2
    return i if i <= top else top


def _tree_value(node, bins):
    while "f" in node:
        node = node["l"] if bins[node["f"]] <= node["b"] else node["r"]
    return node["v"]


def predict_proba(model, x):
    edges = model["edges"]
    bins = [_bin_index(edges[j], x[j]) for j in range(len(x))]
    total = 0.0
    for bag in model["bags"]:
        f = bag["base"]
        for tree in bag["trees"]:
            f += bag["lr"] * _tree_value(tree, bins)
        total += 1.0 / (1.0 + math.exp(-f))
    return total / len(model["bags"])


# ---------------- policy ----------------

DRIFT_NONE = 0.95     # at or below: a week where nothing breaks out
DRIFT_VIRAL = 1.13    # at or above: viral week, list up to 10
DRIFT_QUIET = 1.08    # at or below (and above NONE): quiet week
TAU_QUIET, CAP_QUIET = 0.18, 5
TAU_NORMAL, CAP_NORMAL = 0.28, 6
TAU_VIRAL, CAP_VIRAL = 0.08, 10
E_MIN = 0.8           # below this total top-10 probability, answer empty


def rank_snapshot(model, snap):
    games = snap["games"]
    drift = drift_est(games)
    if drift <= DRIFT_NONE:
        return []
    feats = snap_features(games)
    cand = []
    for gid, x in feats.items():
        cand.append((predict_proba(model, x), gid))
    cand.sort(key=lambda t: (-t[0], t[1]))
    # The total-probability gate is calibrated for full-size snapshots
    # (240+ games); on a tiny snapshot the top-10 sum is small by
    # construction, so the gate only applies with at least 20 eligible.
    if len(cand) >= 20 and sum(p for p, _ in cand[:10]) < E_MIN:
        return []
    if drift >= DRIFT_VIRAL:
        tau, cap = TAU_VIRAL, CAP_VIRAL
    elif drift <= DRIFT_QUIET:
        tau, cap = TAU_QUIET, CAP_QUIET
    else:
        tau, cap = TAU_NORMAL, CAP_NORMAL
    return [gid for p, gid in cand if p >= tau][:cap]


def main():
    with open(MODEL_PATH, "r", encoding="utf-8") as fh:
        model = json.load(fh)
    in_dir, out_dir = "/input", "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        picks = rank_snapshot(model, snap)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
