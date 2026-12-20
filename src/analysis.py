"""Central-midfielder recruitment screen on Ligue 1 2015/16 (StatsBomb open data).

Usage: python src/analysis.py <data_dir> <out_dir> [target player name]

Steps
 1. Expected threat (xT) grid fitted on the season's own open-play passes, carries and shots.
 2. Per-90 profile for every player with >= 900 minutes in central midfield;
    defensive volumes possession-adjusted (PAdj) so players in low-possession teams
    are not penalised for having more defending to do.
 3. Metric stability: split-half (odd vs even matches) reliability, stepped up to a full
    season with Spearman-Brown. Tells us which numbers are signal and which are noise.
 4. Regression to the mean: each player's rate is shrunk toward the position average
    in proportion to how reliable that metric is at his minutes.
 5. Profile score for a "progressive box-to-box midfielder" -> long list / short list.
 6. Role clustering (k-means, k picked by silhouette; bootstrap stability reported).
 7. Similarity search: most similar profiles to a target player.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

CM_POSITIONS = {"Center Defensive Midfield", "Left Defensive Midfield", "Right Defensive Midfield",
                "Center Midfield", "Left Center Midfield", "Right Center Midfield"}
MIN_MINUTES = 900
NX, NY = 16, 12           # xT grid on a 120 x 80 StatsBomb pitch
GOAL = np.array([120, 40])

METRICS = {               # column -> label used in tables and charts
    "xt": "xT added (passes + carries)",
    "prog_pass": "Progressive passes",
    "prog_carry": "Progressive carries",
    "f3_entries": "Final-third entry passes",
    "key_pass": "Key passes",
    "xa": "Expected assists (xA)",
    "op_xg": "Open-play xG",
    "pass_pct": "Pass completion %",
    "padj_tkl_int": "PAdj tackles + interceptions",
    "padj_pressures": "PAdj pressures",
    "padj_recoveries": "PAdj ball recoveries",
}
PROFILE_WEIGHTS = {       # "progressive box-to-box 8"; weights are a scouting decision, not a model output
    "xt": .25, "prog_pass": .15, "prog_carry": .15, "xa": .10, "op_xg": .10,
    "padj_tkl_int": .15, "padj_pressures": .10,
}


# ---------------------------------------------------------------- 1. xT
def cell(x, y):
    cx = np.clip((np.asarray(x) / 120 * NX).astype(int), 0, NX - 1)
    cy = np.clip((np.asarray(y) / 80 * NY).astype(int), 0, NY - 1)
    return cx, cy


def fit_xt(ev, iters=50):
    moves = ev[ev["type"].isin(["Pass", "Carry"]) & ev["open_play"].astype(bool)]
    shots = ev[(ev["type"] == "Shot") & ev["open_play"].astype(bool)]
    sx, sy = cell(shots["x"], shots["y"])
    shot_n = np.zeros((NX, NY)); np.add.at(shot_n, (sx, sy), 1)
    xg_sum = np.zeros((NX, NY)); np.add.at(xg_sum, (sx, sy), shots["xg"].to_numpy())
    mx, my = cell(moves["x"], moves["y"])
    move_n = np.zeros((NX, NY)); np.add.at(move_n, (mx, my), 1)
    ok = moves["complete"].astype(bool).to_numpy()
    ex, ey = cell(moves["end_x"], moves["end_y"])
    trans = np.zeros((NX, NY, NX, NY))
    np.add.at(trans, (mx[ok], my[ok], ex[ok], ey[ok]), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        total = shot_n + move_n
        p_shot = np.nan_to_num(shot_n / total)
        p_move = np.nan_to_num(move_n / total)
        g = np.nan_to_num(xg_sum / shot_n)          # mean xG per shot from the cell
        T = np.nan_to_num(trans / move_n[:, :, None, None])
    xt = np.zeros((NX, NY))
    for _ in range(iters):
        xt = p_shot * g + p_move * np.einsum("ijkl,kl->ij", T, xt)
    return xt


def add_xt(ev, grid):
    m = ev["type"].isin(["Pass", "Carry"]) & ev["complete"].fillna(False).astype(bool) & ev["open_play"].fillna(False).astype(bool)
    sx, sy = cell(ev.loc[m, "x"], ev.loc[m, "y"])
    ex, ey = cell(ev.loc[m, "end_x"], ev.loc[m, "end_y"])
    ev["xt_added"] = 0.0
    ev.loc[m, "xt_added"] = grid[ex, ey] - grid[sx, sy]
    return ev


# ---------------------------------------------------------------- 2. per-match player counts
def match_counts(ev, tm):
    op = ev["open_play"].fillna(False).astype(bool)
    ok = ev["complete"].fillna(False).astype(bool)
    d0 = np.hypot(*(GOAL[:, None] - ev[["x", "y"]].to_numpy().T))
    d1 = np.hypot(*(GOAL[:, None] - ev[["end_x", "end_y"]].to_numpy().T))
    progressive = (d1 <= 0.75 * d0) & (ev["end_x"] > ev["x"])
    is_pass, is_carry = ev["type"] == "Pass", ev["type"] == "Carry"

    xg_by_shot = ev.loc[ev["type"] == "Shot"].set_index("id")["xg"]
    ev["xa"] = ev["assisted_shot_id"].map(xg_by_shot).fillna(0.0)

    f = pd.DataFrame({
        "match_id": ev["match_id"], "player_id": ev["player_id"], "team": ev["team"],
        "xt": ev["xt_added"],
        "prog_pass": (is_pass & op & ok & progressive).astype(int),
        "prog_carry": (is_carry & progressive & ((ev["end_x"] - ev["x"]) >= 5)).astype(int),
        "f3_entries": (is_pass & op & ok & (ev["x"] < 80) & (ev["end_x"] >= 80)).astype(int),
        "key_pass": (is_pass & ev["shot_assist"]).astype(int),
        "xa": ev["xa"].where(is_pass, 0.0),
        "op_xg": ev["xg"].where((ev["type"] == "Shot") & op, 0.0).fillna(0.0),
        "op_passes": (is_pass & op).astype(int),
        "op_passes_ok": (is_pass & op & ok).astype(int),
        "tkl_int": (((ev["type"] == "Duel") & (ev["duel_type"] == "Tackle")) | (ev["type"] == "Interception")).astype(int),
        "pressures": (ev["type"] == "Pressure").astype(int),
        "recoveries": (ev["type"] == "Ball Recovery").astype(int),
    }).dropna(subset=["player_id"])
    g = f.groupby(["match_id", "player_id", "team"], as_index=False).sum(numeric_only=True)
    # possession adjustment: scale defensive counts to a 50/50 game (opponent pass share as proxy)
    g = g.merge(tm[["match_id", "team", "pass_share"]], on=["match_id", "team"], how="left")
    factor = 0.5 / (1 - g["pass_share"])
    for raw, adj in [("tkl_int", "padj_tkl_int"), ("pressures", "padj_pressures"), ("recoveries", "padj_recoveries")]:
        g[adj] = g[raw] * factor
    return g


def rates(df):
    """Aggregate player-match rows to per-90 rates."""
    s = df.groupby("player_id").sum(numeric_only=True)
    out = pd.DataFrame(index=s.index)
    for c in METRICS:
        if c == "pass_pct":
            out[c] = 100 * s["op_passes_ok"] / s["op_passes"].replace(0, np.nan)
        else:
            out[c] = s[c] / s["minutes"] * 90
    out["minutes"] = s["minutes"]
    return out


# ---------------------------------------------------------------- 3-4. stability and shrinkage
def split_half(pmx, players):
    d = pmx[pmx["player_id"].isin(players)].sort_values("match_id").copy()
    d["half"] = d.groupby("player_id").cumcount() % 2
    a, b = rates(d[d["half"] == 0]), rates(d[d["half"] == 1])
    rows = []
    for c in METRICS:
        r = a[c].corr(b[c])
        rows.append({"metric": c, "label": METRICS[c], "split_half_r": r,
                     "season_reliability": 2 * r / (1 + r),
                     "half_minutes": (a["minutes"].mean() + b["minutes"].mean()) / 2})
    return pd.DataFrame(rows).set_index("metric")


def shrink(df, stab):
    out = df.copy()
    for c in METRICS:
        r_half, m_half = stab.loc[c, "split_half_r"], stab.loc[c, "half_minutes"]
        r_half = max(r_half, 0.05)
        k = m_half * (1 - r_half) / r_half      # minutes of "prior" weight
        w = df["minutes"] / (df["minutes"] + k)
        out[c] = df[c].mean() + w * (df[c] - df[c].mean())
    return out


# ---------------------------------------------------------------- main
def main(data_dir, out_dir, target_name):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ev = pd.read_parquet(data_dir / "events.parquet")
    pm = pd.read_parquet(data_dir / "player_match.parquet")
    tm = pd.read_parquet(data_dir / "team_match.parquet")

    grid = fit_xt(ev)
    np.save(out_dir / "xt_grid.npy", grid)
    ev = add_xt(ev, grid)

    counts = match_counts(ev, tm)
    pmx = pm.merge(counts.drop(columns="team"), on=["match_id", "player_id"], how="left").fillna(
        {c: 0 for c in counts.columns if c not in ("match_id", "player_id", "team")})
    pmx = pmx[pmx["minutes"] > 0]
    cm = pmx[pmx["position"].isin(CM_POSITIONS)]

    raw = rates(cm)
    raw = raw[raw["minutes"] >= MIN_MINUTES]
    info = cm.groupby("player_id").agg(player=("player", "first"),
                                       team=("team", lambda s: s.value_counts().index[0]),
                                       apps=("match_id", "nunique"))
    raw = info.join(raw, how="inner")
    stab = split_half(cm, raw.index)
    adj = info.join(shrink(raw[list(METRICS) + ["minutes"]], stab), how="inner")

    z = (adj[list(METRICS)] - adj[list(METRICS)].mean()) / adj[list(METRICS)].std()
    zraw = (raw[list(METRICS)] - raw[list(METRICS)].mean()) / raw[list(METRICS)].std()
    score = lambda zz: sum(w * zz[c] for c, w in PROFILE_WEIGHTS.items())
    adj["profile_score"] = score(z)
    adj["profile_score_raw"] = score(zraw)
    adj["rank"] = adj["profile_score"].rank(ascending=False).astype(int)
    adj["rank_raw"] = adj["profile_score_raw"].rank(ascending=False).astype(int)

    # 6. role clustering
    X = z.to_numpy()
    sil = {k: silhouette_score(X, KMeans(k, n_init=20, random_state=0).fit_predict(X)) for k in range(2, 7)}
    k = max(range(3, 7), key=lambda kk: sil[kk])   # at least 3 roles to be useful for scouts
    km = KMeans(k, n_init=50, random_state=0).fit(X)
    adj["role_cluster"] = km.labels_
    rng = np.random.default_rng(0)
    ari = []
    for b in range(100):
        idx = rng.choice(len(X), len(X), replace=True)
        lab = KMeans(k, n_init=10, random_state=b).fit(X[idx]).predict(X)
        ari.append(adjusted_rand_score(km.labels_, lab))
    centroids = pd.DataFrame(km.cluster_centers_, columns=list(METRICS))
    centroids["players"] = pd.Series(km.labels_).value_counts().sort_index().values

    # 7. similarity
    tgt = adj.index[adj["player"].str.contains(target_name, case=False)][0]
    v = z.loc[tgt].to_numpy()
    sim = z.apply(lambda r: float(np.dot(r, v) / (np.linalg.norm(r) * np.linalg.norm(v))), axis=1)
    similar = adj.assign(similarity=sim).drop(index=tgt).sort_values("similarity", ascending=False).head(10)

    # save tables
    rnd = lambda d: d.round(3)
    rnd(raw).to_csv(out_dir / "cm_metrics_raw.csv")
    rnd(adj.sort_values("rank")).to_csv(out_dir / "cm_metrics_adjusted_ranked.csv")
    rnd(stab).to_csv(out_dir / "metric_stability.csv")
    rnd(centroids).to_csv(out_dir / "role_cluster_centroids.csv")
    rnd(similar[["player", "team", "minutes", "similarity"]]).to_csv(out_dir / "similar_players.csv")
    summary = {
        "players screened (CM, >=900 min)": len(adj), "k (roles)": k,
        "silhouette by k": {kk: round(v_, 3) for kk, v_ in sil.items()},
        "bootstrap ARI mean": round(float(np.mean(ari)), 3),
        "bootstrap ARI 5th pct": round(float(np.percentile(ari, 5)), 3),
        "target": adj.loc[tgt, "player"],
    }
    pd.Series(summary).to_json(out_dir / "summary.json", indent=2)
    print(pd.Series(summary).to_string())
    print(stab[["split_half_r", "season_reliability"]].round(2).to_string())
    print(adj.sort_values("rank")[["player", "team", "minutes", "profile_score", "rank", "rank_raw", "role_cluster"]].head(15).round(2).to_string())
    print(centroids.round(2).to_string())
    print(similar[["player", "team", "minutes", "similarity"]].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "Matuidi")
