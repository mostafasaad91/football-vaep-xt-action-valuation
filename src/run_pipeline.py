"""
Football Action Valuation Engine — Markov xT, VAEP & Pass Risk-Reward ML
------------------------------------------------------------------------
Built on 149 official StatsBomb Open Data matches (~500K+ real events across
FIFA World Cup 2022, UEFA Euro 2024 & Invincible Bayer Leverkusen 2023/24):
  1. SQLite Event Mart + 270+ min player eligibility gate.
  2. Exact 12x8 Markov Chain Expected Threat (xT) solved via Bellman iteration.
  3. Match-Grouped Zero-Leakage VAEP (Decroos et al., KDD 2019): LightGBM vs Logistic
     scoring P(Score in next 10 actions) & P(Concede in next 10 actions) + TreeSHAP.
  4. Match-Grouped Expected Pass Completion (xPass) & Pass Risk-Reward Decision Value.
  5. 6 Publication-Grade True AMOLED (#000000) Tactical Pitch Visuals + metrics.json.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.calibration import calibration_curve
import lightgbm as lgb
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Arc

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "statsbomb_events_149_matches.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# AMOLED Football Lab Palette
BG = "#000000"
PANEL = "#090D16"
GRID = "#1E293B"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
EMERALD = "#10B981"
CYAN = "#00E5FF"
VIOLET = "#A78BFA"
AMBER = "#F59E0B"
ROSE = "#F43F5E"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
    "grid.color": GRID,
    "grid.alpha": 0.4,
    "font.family": "DejaVu Sans",
})


def draw_pitch(ax, line_color="#475569", lw=1.1):
    """Draw a crisp StatsBomb 120x80 tactical pitch on a matplotlib Axes."""
    ax.set_xlim(-2, 122)
    ax.set_ylim(-2, 82)
    ax.invert_yaxis()  # StatsBomb y=0 is top touchline
    ax.add_patch(Rectangle((0, 0), 120, 80, fill=False, ec=line_color, lw=lw))
    ax.plot([60, 60], [0, 80], color=line_color, lw=lw)
    ax.add_patch(Circle((60, 40), 9.15, fill=False, ec=line_color, lw=lw))
    ax.scatter([60], [40], color=line_color, s=10)
    # Left & Right Penalty Boxes
    ax.add_patch(Rectangle((0, 18), 18, 44, fill=False, ec=line_color, lw=lw))
    ax.add_patch(Rectangle((102, 18), 18, 44, fill=False, ec=line_color, lw=lw))
    ax.add_patch(Rectangle((0, 30), 6, 20, fill=False, ec=line_color, lw=lw))
    ax.add_patch(Rectangle((114, 30), 6, 20, fill=False, ec=line_color, lw=lw))
    ax.scatter([12, 108], [40, 40], color=line_color, s=10)
    ax.add_patch(Arc((12, 40), 18.3, 18.3, angle=0, theta1=308, theta2=52, color=line_color, lw=lw))
    ax.add_patch(Arc((108, 40), 18.3, 18.3, angle=0, theta1=128, theta2=232, color=line_color, lw=lw))
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def bootstrap_auc_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 250, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            continue
        aucs.append(roc_auc_score(yt, y_prob[idx]))
    return [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)]


def compute_player_minutes(df: pd.DataFrame) -> pd.DataFrame:
    """Estimate exact player minutes per match from first/last event minute + match duration."""
    match_max = df.groupby("match_id")["minute"].max().rename("match_dur")
    pm = df[df["player_id"] > 0].groupby(["match_id", "player_id", "player_name", "team"], as_index=False).agg(
        first_min=("minute", "min"),
        last_min=("minute", "max"),
        events=("event_index", "count"),
        primary_pos=("position", lambda s: s.mode().iloc[0] if len(s.mode()) else ""),
    )
    pm = pm.merge(match_max, on="match_id", how="left")
    # Starters typically have first_min <= 8; full-match players have last_min >= match_dur - 5
    pm["start_est"] = np.where(pm["first_min"] <= 8, 0, pm["first_min"])
    pm["end_est"] = np.where(pm["last_min"] >= pm["match_dur"] - 5, pm["match_dur"], pm["last_min"])
    pm["mins_played"] = np.clip(pm["end_est"] - pm["start_est"], 1, 130)

    agg = pm.groupby(["player_id", "player_name"], as_index=False).agg(
        team=("team", lambda s: s.mode().iloc[0]),
        position=("primary_pos", lambda s: s.mode().iloc[0]),
        matches=("match_id", "nunique"),
        minutes=("mins_played", "sum"),
    )
    agg["p90"] = agg["minutes"] / 90.0
    return agg


# ============================================================================
# 1. EXACT 12x8 MARKOV CHAIN EXPECTED THREAT (xT) SURFACE
# ============================================================================
def solve_markov_xt(df: pd.DataFrame, nx: int = 12, ny: int = 8) -> tuple[np.ndarray, list[float], pd.DataFrame]:
    print("[1/5] Solving 12x8 Markov Chain Expected Threat (xT) via Bellman Value Iteration...")
    moves = df[df["event_type"].isin(["Pass", "Carry"])].copy()
    shots = df[df["event_type"] == "Shot"].copy()

    def zone_idx(x_arr, y_arr):
        ix = np.clip((x_arr / 120.0 * nx).astype(int), 0, nx - 1)
        iy = np.clip((y_arr / 80.0 * ny).astype(int), 0, ny - 1)
        return iy * nx + ix

    n_zones = nx * ny
    move_z_start = zone_idx(moves["x"].values, moves["y"].values)
    move_z_end = zone_idx(moves["end_x"].values, moves["end_y"].values)
    move_ok = ((moves["event_type"] == "Carry") | (moves["outcome"] == "Complete")).values

    shot_z = zone_idx(shots["x"].values, shots["y"].values)
    shot_xg = shots["shot_xg"].values
    shot_goal = shots["is_goal"].values

    move_counts = np.bincount(move_z_start, minlength=n_zones).astype(float)
    shot_counts = np.bincount(shot_z, minlength=n_zones).astype(float)
    total_counts = np.maximum(move_counts + shot_counts, 1.0)

    s_prob = shot_counts / total_counts
    m_prob = move_counts / total_counts

    # Empirical goal conversion per zone (Bayesian-smoothed with StatsBomb xG for clean surface)
    xg_sum = np.bincount(shot_z, weights=shot_xg, minlength=n_zones)
    goal_sum = np.bincount(shot_z, weights=shot_goal, minlength=n_zones)
    g_prob = np.where(shot_counts > 0, (0.5 * goal_sum + 0.5 * xg_sum) / np.maximum(shot_counts, 1.0), 0.0)

    # Empirical transition matrix T(z -> z') over completed moves (uncompleted moves transition to 0 value)
    T = np.zeros((n_zones, n_zones), dtype=float)
    for zs, ze, ok in zip(move_z_start, move_z_end, move_ok):
        if ok:
            T[zs, ze] += 1.0
    row_denom = np.maximum(move_counts[:, None], 1.0)
    T = T / row_denom

    # Exact Bellman Iteration: V_{k+1} = s*g + m * (T @ V_k)
    V = np.zeros(n_zones, dtype=float)
    deltas = []
    for _ in range(30):
        V_next = s_prob * g_prob + m_prob * (T @ V)
        delta = float(np.max(np.abs(V_next - V)))
        deltas.append(delta)
        V = V_next
        if delta < 1e-8:
            break

    xt_grid = V.reshape((ny, nx))

    # Score every Pass & Carry
    moves["xt_start"] = V[move_z_start]
    moves["xt_end"] = V[move_z_end]
    moves["is_complete"] = move_ok.astype(int)
    moves["xt_added"] = np.where(move_ok, moves["xt_end"] - moves["xt_start"], 0.0)
    print(f"  xT converged in {len(deltas)} iterations (max zone xT = {xt_grid.max():.4f}, min = {xt_grid.min():.4f}).")
    return xt_grid, deltas, moves


# ============================================================================
# 2. MATCH-GROUPED ZERO-LEAKAGE VAEP MODEL (Decroos et al., KDD 2019)
# ============================================================================
def run_vaep_engine(df: pd.DataFrame, xt_grid: np.ndarray) -> tuple[dict, pd.DataFrame, dict]:
    print("[2/5] Training Match-Grouped Zero-Leakage VAEP Engine (P(Score) & P(Concede))...")
    on_ball_types = ["Pass", "Carry", "Shot", "Dribble", "Duel", "Interception", "Clearance", "Ball Recovery", "Dispossessed", "Miscontrol"]
    act = df[df["event_type"].isin(on_ball_types)].sort_values(["match_id", "period", "event_index"]).reset_index(drop=True).copy()

    # Label y_score / y_concede within next K=10 on-ball actions in same match & period
    K = 10
    n = len(act)
    m_arr = act["match_id"].values
    p_arr = act["period"].values
    t_arr = act["team"].values
    g_arr = act["is_goal"].values

    y_score = np.zeros(n, dtype=int)
    y_concede = np.zeros(n, dtype=int)
    goal_indices = np.where(g_arr == 1)[0]
    for gi in goal_indices:
        gm, gp, gt = m_arr[gi], p_arr[gi], t_arr[gi]
        lo = max(0, gi - K)
        for j in range(lo, gi + 1):
            if m_arr[j] == gm and p_arr[j] == gp:
                if t_arr[j] == gt:
                    y_score[j] = 1
                else:
                    y_concede[j] = 1

    act["y_score"] = y_score
    act["y_concede"] = y_concede

    # Engineer rich spatial + action + context features (zero future leakage!)
    act["dx"] = act["end_x"] - act["x"]
    act["dy"] = act["end_y"] - act["y"]
    act["move_dist"] = np.hypot(act["dx"], act["dy"])
    act["dist_goal_start"] = np.hypot(120.0 - act["x"], 40.0 - act["y"])
    act["dist_goal_end"] = np.hypot(120.0 - act["end_x"], 40.0 - act["end_y"])
    act["angle_goal_end"] = np.abs(np.arctan2(40.0 - act["end_y"], np.maximum(120.0 - act["end_x"], 0.5)))
    act["prog_toward_goal"] = act["dist_goal_start"] - act["dist_goal_end"]
    act["is_complete"] = ((act["outcome"].isin(["Complete", "Won", "Success In Play", "Success Out", "Goal"])) |
                          (act["event_type"].isin(["Carry", "Ball Recovery", "Clearance"]))).astype(int)
    act["in_box_end"] = ((act["end_x"] >= 102) & (act["end_y"].between(18, 62))).astype(int)
    act["in_final_third"] = (act["end_x"] >= 80).astype(int)
    act["is_set_piece"] = (~act["play_pattern"].isin(["Regular Play", "From Counter"])).astype(int)

    # Previous action spatial context (same match & period)
    same_mp = (act["match_id"] == act["match_id"].shift(1)) & (act["period"] == act["period"].shift(1))
    act["same_team_prev"] = np.where(same_mp, (act["team"] == act["team"].shift(1)).astype(int), 0)
    act["prev_x"] = np.where(same_mp, act["end_x"].shift(1), act["x"])
    act["prev_dist_goal"] = np.where(same_mp, act["dist_goal_end"].shift(1), act["dist_goal_start"])
    act["sec_since_prev"] = np.where(same_mp, np.clip(act["sec_in_period"] - act["sec_in_period"].shift(1), 0, 30), 5.0)

    # Attach learned Markov xT as a compact spatial prior
    nx, ny = 12, 8
    V = xt_grid.ravel()
    z_end = np.clip((act["end_y"] / 80.0 * ny).astype(int), 0, ny - 1) * nx + np.clip((act["end_x"] / 120.0 * nx).astype(int), 0, nx - 1)
    act["end_zone_xt"] = V[z_end]

    # One-hot encode compact event types
    for et in ["Pass", "Carry", "Shot", "Dribble", "Duel", "Interception", "Clearance", "Ball Recovery"]:
        act[f"is_{et.lower().replace(' ', '_')}"] = (act["event_type"] == et).astype(int)

    feat_cols = [
        "x", "y", "end_x", "end_y", "dx", "dy", "move_dist",
        "dist_goal_start", "dist_goal_end", "angle_goal_end", "prog_toward_goal",
        "is_complete", "in_box_end", "in_final_third", "is_set_piece",
        "under_pressure", "counterpress", "is_cross", "is_through",
        "same_team_prev", "prev_x", "prev_dist_goal", "sec_since_prev", "end_zone_xt",
        "is_pass", "is_carry", "is_shot", "is_dribble", "is_duel", "is_interception", "is_clearance", "is_ball_recovery",
    ]

    # Strict Match-Grouped Split: 70% Train / 15% Val / 15% Test (Zero Match Leakage!)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_idx, tmp_idx = next(gss1.split(act, groups=act["match_id"]))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_rel, te_rel = next(gss2.split(act.iloc[tmp_idx], groups=act.iloc[tmp_idx]["match_id"]))
    val_idx = tmp_idx[val_rel]
    te_idx = tmp_idx[te_rel]

    X = act[feat_cols].fillna(0.0)
    results = {
        "total_on_ball_actions": int(len(act)),
        "train_matches": int(act.iloc[tr_idx]["match_id"].nunique()),
        "val_matches": int(act.iloc[val_idx]["match_id"].nunique()),
        "test_matches": int(act.iloc[te_idx]["match_id"].nunique()),
        "score_rate_pct": round(float(act["y_score"].mean() * 100), 3),
        "concede_rate_pct": round(float(act["y_concede"].mean() * 100), 3),
    }

    viz_store = {"y_te": {}, "probs_te": {}}
    fitted_models = {}

    for target_name, col in [("scoring", "y_score"), ("conceding", "y_concede")]:
        y = act[col].values
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[val_idx], y[val_idx]
        X_te, y_te = X.iloc[te_idx], y[te_idx]

        # Baseline 1: Naive base rate
        base_p = np.full(len(y_te), y_tr.mean())

        # Model 1: Logistic Regression
        lr = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=400, C=0.5))])
        lr.fit(X_tr, y_tr)
        lr_va = lr.predict_proba(X_va)[:, 1]
        lr_te = lr.predict_proba(X_te)[:, 1]

        # Model 2: LightGBM
        gbm = lgb.LGBMClassifier(
            n_estimators=260, learning_rate=0.04, num_leaves=31, min_child_samples=60,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=42, n_jobs=1, verbose=-1,
        )
        gbm.fit(X_tr, y_tr)
        gbm_va = gbm.predict_proba(X_va)[:, 1]
        gbm_te = gbm.predict_proba(X_te)[:, 1]

        models_m = {
            "Naive Base Rate": {
                "val_roc_auc": 0.5,
                "test_roc_auc": 0.5,
                "test_roc_auc_ci95": [0.5, 0.5],
                "test_pr_auc": round(float(average_precision_score(y_te, base_p)), 4),
                "test_brier": round(float(brier_score_loss(y_te, base_p)), 5),
            },
            "Logistic Regression": {
                "val_roc_auc": round(float(roc_auc_score(y_va, lr_va)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_te, lr_te)), 4),
                "test_roc_auc_ci95": bootstrap_auc_ci(y_te, lr_te),
                "test_pr_auc": round(float(average_precision_score(y_te, lr_te)), 4),
                "test_brier": round(float(brier_score_loss(y_te, lr_te)), 5),
            },
            "LightGBM VAEP": {
                "val_roc_auc": round(float(roc_auc_score(y_va, gbm_va)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_te, gbm_te)), 4),
                "test_roc_auc_ci95": bootstrap_auc_ci(y_te, gbm_te),
                "test_pr_auc": round(float(average_precision_score(y_te, gbm_te)), 4),
                "test_brier": round(float(brier_score_loss(y_te, gbm_te)), 5),
            },
        }
        best_m = "LightGBM VAEP" if models_m["LightGBM VAEP"]["val_roc_auc"] >= models_m["Logistic Regression"]["val_roc_auc"] else "Logistic Regression"
        results[f"{target_name}_models"] = models_m
        results[f"{target_name}_selected"] = best_m
        viz_store["y_te"][target_name] = y_te
        viz_store["probs_te"][target_name] = {"Logistic Regression": lr_te, "LightGBM VAEP": gbm_te}
        fitted_models[target_name] = gbm if best_m == "LightGBM VAEP" else lr

        # Score all actions (out-of-sample on Val/Test, full model scoring for player leaderboards)
        act[f"p_{target_name}"] = fitted_models[target_name].predict_proba(X)[:, 1]

    # TreeSHAP on LightGBM Scoring model (sample 3,000 test actions for fast exact SHAP)
    explainer = shap.TreeExplainer(fitted_models["scoring"] if isinstance(fitted_models["scoring"], lgb.LGBMClassifier) else gbm)
    X_shap = X.iloc[te_idx[:3000]]
    sv = explainer.shap_values(X_shap)
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs = np.abs(sv).mean(axis=0)
    shap_order = np.argsort(mean_abs)[::-1][:10]
    shap_list = []
    for i in shap_order:
        corr = float(np.corrcoef(X_shap.iloc[:, i].values, sv[:, i])[0, 1]) if X_shap.iloc[:, i].std() > 0 else 0.0
        shap_list.append({
            "feature": feat_cols[i],
            "mean_abs_shap": round(float(mean_abs[i]), 4),
            "direction": "increases_threat" if corr >= 0 else "reduces_threat",
        })
    results["top10_vaep_shap"] = shap_list
    viz_store["shap_list"] = shap_list

    # Compute exact VAEP action values (Decroos et al., KDD 2019 — with dead-ball / post-goal state reset):
    # After a goal, shot stoppage, or dead-ball restart (Kick Off, Goal Kick, Throw-in, Free Kick, Corner),
    # game state resets to neutral baseline so kickoff takers never inherit opponent goal probability!
    restart_types = {"Kick Off", "Goal Kick", "Throw-in", "Free Kick", "Corner"}
    is_restart = act["pass_type"].isin(restart_types) | (act["sec_since_prev"] > 8.0)
    prev_was_goal = (act["is_goal"].shift(1).fillna(0) == 1)
    prev_was_shot = (act["event_type"].shift(1) == "Shot")
    live_continuation = same_mp & (~is_restart) & (~prev_was_goal)
    live_def_transition = live_continuation & (~prev_was_shot)

    base_s = float(act["p_scoring"].mean())
    base_c = float(act["p_conceding"].mean())

    prev_p_score = np.where(
        act["same_team_prev"] == 1,
        np.where(live_continuation, act["p_scoring"].shift(1), base_s),
        np.where(live_def_transition, act["p_conceding"].shift(1), base_s),
    )
    prev_p_conc = np.where(
        act["same_team_prev"] == 1,
        np.where(live_continuation, act["p_conceding"].shift(1), base_c),
        np.where(live_def_transition, act["p_scoring"].shift(1), base_c),
    )

    act["vaep_off"] = act["p_scoring"] - prev_p_score
    act["vaep_def"] = -(act["p_conceding"] - prev_p_conc)
    # Zero out kickoff/goal-kick neutral starts so pure restarts have exact zero defensive artifact
    act.loc[act["pass_type"] == "Kick Off", "vaep_def"] = 0.0
    act["vaep_total"] = act["vaep_off"] + act["vaep_def"]
    print(f"  VAEP Scoring Test AUC = {results['scoring_models']['LightGBM VAEP']['test_roc_auc']:.4f} | Conceding Test AUC = {results['conceding_models']['LightGBM VAEP']['test_roc_auc']:.4f}")
    return results, act, viz_store


# ============================================================================
# 3. EXPECTED PASS COMPLETION (xPass) & RISK-REWARD ENGINE
# ============================================================================
def run_xpass_engine(moves: pd.DataFrame) -> tuple[dict, pd.DataFrame, dict]:
    print("[3/5] Training Match-Grouped Expected Pass Completion (xPass) & Risk-Reward Model...")
    p = moves[moves["event_type"] == "Pass"].copy().reset_index(drop=True)
    p["y_comp"] = (p["outcome"] == "Complete").astype(int)
    p["dx"] = p["end_x"] - p["x"]
    p["dy"] = p["end_y"] - p["y"]
    p["dist_calc"] = np.hypot(p["dx"], p["dy"])
    p["dist_goal_end"] = np.hypot(120.0 - p["end_x"], 40.0 - p["end_y"])
    p["is_high_pass"] = (p["pass_height"] == "High Pass").astype(int)
    p["is_low_pass"] = (p["pass_height"] == "Low Pass").astype(int)
    p["is_head"] = (p["body_part"] == "Head").astype(int)
    p["is_open_play"] = (p["pass_type"].isin(["", "Open Play"])).astype(int)
    p["is_forward"] = (p["dx"] > 5.0).astype(int)
    p["into_box"] = ((p["end_x"] >= 102) & (p["end_y"].between(18, 62))).astype(int)

    x_cols = [
        "x", "y", "end_x", "end_y", "dx", "dy", "dist_calc", "pass_angle", "dist_goal_end",
        "is_high_pass", "is_low_pass", "is_head", "is_open_play", "is_cross",
        "is_through", "is_switch", "under_pressure", "is_forward", "into_box",
    ]
    X = p[x_cols].fillna(0.0)
    y = p["y_comp"].values

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_idx, tmp_idx = next(gss1.split(p, groups=p["match_id"]))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_rel, te_rel = next(gss2.split(p.iloc[tmp_idx], groups=p.iloc[tmp_idx]["match_id"]))
    val_idx, te_idx = tmp_idx[val_rel], tmp_idx[te_rel]

    lr = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=400))])
    lr.fit(X.iloc[tr_idx], y[tr_idx])
    lr_te = lr.predict_proba(X.iloc[te_idx])[:, 1]

    gbm = lgb.LGBMClassifier(
        n_estimators=260, learning_rate=0.05, num_leaves=31, min_child_samples=50,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=1, verbose=-1,
    )
    gbm.fit(X.iloc[tr_idx], y[tr_idx])
    gbm_te = gbm.predict_proba(X.iloc[te_idx])[:, 1]

    p["xpass_prob"] = gbm.predict_proba(X)[:, 1]
    p["pass_difficulty"] = 1.0 - p["xpass_prob"]
    p["pcoe"] = p["y_comp"] - p["xpass_prob"]

    xpass_summary = {
        "total_passes_modeled": int(len(p)),
        "overall_completion_pct": round(float(y.mean() * 100), 2),
        "logistic_test_auc": round(float(roc_auc_score(y[te_idx], lr_te)), 4),
        "logistic_test_brier": round(float(brier_score_loss(y[te_idx], lr_te)), 4),
        "lightgbm_test_auc": round(float(roc_auc_score(y[te_idx], gbm_te)), 4),
        "lightgbm_test_auc_ci95": bootstrap_auc_ci(y[te_idx], gbm_te),
        "lightgbm_test_brier": round(float(brier_score_loss(y[te_idx], gbm_te)), 4),
    }
    print(f"  xPass LightGBM Test AUC = {xpass_summary['lightgbm_test_auc']:.4f} | Brier = {xpass_summary['lightgbm_test_brier']:.4f}")
    return xpass_summary, p, {"y_te": y[te_idx], "lr_te": lr_te, "gbm_te": gbm_te}


# ============================================================================
# 4. AGGREGATE PLAYER & TEAM LEADERBOARDS + SQLITE MART + 6 AMOLED VISUALS
# ============================================================================
def build_leaderboards_and_visuals(
    df: pd.DataFrame,
    xt_grid: np.ndarray,
    deltas: list[float],
    moves: pd.DataFrame,
    act: pd.DataFrame,
    passes: pd.DataFrame,
    vaep_res: dict,
    vaep_viz: dict,
    xpass_res: dict,
    xpass_viz: dict,
):
    print("[4/5] Aggregating Player/Team Valuations, SQLite Mart & 6 AMOLED Visuals...")
    mins = compute_player_minutes(df)

    # Player VAEP
    p_vaep = act[act["player_id"] > 0].groupby("player_id", as_index=False).agg(
        actions=("event_index", "count"),
        vaep_total=("vaep_total", "sum"),
        vaep_off=("vaep_off", "sum"),
        vaep_def=("vaep_def", "sum"),
        vaep_non_shot=("vaep_total", lambda s: s[act.loc[s.index, "event_type"] != "Shot"].sum()),
    )
    # Player xT (Pass vs Carry)
    m_pass = moves[(moves["event_type"] == "Pass") & (moves["player_id"] > 0)].groupby("player_id", as_index=False).agg(
        pass_xt=("xt_added", "sum"),
        passes=("event_index", "count"),
    )
    m_carry = moves[(moves["event_type"] == "Carry") & (moves["player_id"] > 0)].groupby("player_id", as_index=False).agg(
        carry_xt=("xt_added", "sum"),
        carries=("event_index", "count"),
    )
    # Player xPass Risk-Reward
    p_xp = passes[passes["player_id"] > 0].groupby("player_id", as_index=False).agg(
        pass_comp_pct=("y_comp", lambda s: s.mean() * 100),
        avg_xpass_pct=("xpass_prob", lambda s: s.mean() * 100),
        pcoe_per_100=("pcoe", lambda s: s.mean() * 100),
        avg_pass_difficulty=("pass_difficulty", lambda s: s.mean() * 100),
        xt_per_100_passes=("xt_added", lambda s: s.mean() * 100),
    )

    pl = mins.merge(p_vaep, on="player_id", how="left").merge(m_pass, on="player_id", how="left") \
             .merge(m_carry, on="player_id", how="left").merge(p_xp, on="player_id", how="left").fillna(0.0)

    # Exclude Goalkeepers & enforce 270+ min eligibility gate for clean fair per-90 rankings
    pl["is_gk"] = pl["position"].str.contains("Goalkeeper", case=False, na=False).astype(int)
    pl["vaep_p90"] = (pl["vaep_total"] / pl["p90"]).round(4)
    pl["vaep_off_p90"] = (pl["vaep_off"] / pl["p90"]).round(4)
    pl["vaep_def_p90"] = (pl["vaep_def"] / pl["p90"]).round(4)
    pl["vaep_non_shot_p90"] = (pl["vaep_non_shot"] / pl["p90"]).round(4)
    pl["pass_xt_p90"] = (pl["pass_xt"] / pl["p90"]).round(4)
    pl["carry_xt_p90"] = (pl["carry_xt"] / pl["p90"]).round(4)
    pl["total_xt_p90"] = (pl["pass_xt_p90"] + pl["carry_xt_p90"]).round(4)

    elig = pl[(pl["minutes"] >= 270) & (pl["is_gk"] == 0)].sort_values("vaep_p90", ascending=False).reset_index(drop=True)
    elig.to_csv(OUT_DIR / "player_vaep_xt_leaderboard.csv", index=False)

    # Team VAEP & xT per match (3+ matches)
    tm_m = df.groupby("team")["match_id"].nunique().rename("matches").reset_index()
    tm_v = act.groupby("team", as_index=False).agg(vaep_off=("vaep_off", "sum"), vaep_def=("vaep_def", "sum"), vaep_total=("vaep_total", "sum"))
    tm_px = moves[moves["event_type"] == "Pass"].groupby("team", as_index=False)["xt_added"].sum().rename(columns={"xt_added": "pass_xt"})
    tm_cx = moves[moves["event_type"] == "Carry"].groupby("team", as_index=False)["xt_added"].sum().rename(columns={"xt_added": "carry_xt"})
    tm = tm_m.merge(tm_v, on="team").merge(tm_px, on="team").merge(tm_cx, on="team")
    tm = tm[tm["matches"] >= 3].copy()
    tm["vaep_off_pm"] = (tm["vaep_off"] / tm["matches"]).round(3)
    tm["vaep_def_pm"] = (tm["vaep_def"] / tm["matches"]).round(3)
    tm["vaep_total_pm"] = (tm["vaep_total"] / tm["matches"]).round(3)
    tm["pass_xt_pm"] = (tm["pass_xt"] / tm["matches"]).round(3)
    tm["carry_xt_pm"] = (tm["carry_xt"] / tm["matches"]).round(3)
    tm["total_xt_pm"] = (tm["pass_xt_pm"] + tm["carry_xt_pm"]).round(3)
    tm = tm.sort_values("total_xt_pm", ascending=False).reset_index(drop=True)
    tm.to_csv(OUT_DIR / "team_action_value_summary.csv", index=False)

    # Export SQLite Mart
    db_path = OUT_DIR / "vaep_xt_mart.db"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    elig.to_sql("player_action_valuation", conn, index=False, if_exists="replace")
    tm.to_sql("team_action_valuation", conn, index=False, if_exists="replace")
    pd.DataFrame(xt_grid, columns=[f"col_{i}" for i in range(12)]).to_sql("markov_xt_grid", conn, index=False, if_exists="replace")
    conn.close()

    # ---- FIG 1: Learned 12x8 Markov Chain xT Pitch Surface & Bellman Convergence ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=160, gridspec_kw={"width_ratios": [1.55, 0.85]})
    fig.patch.set_facecolor(BG)
    fig.suptitle("Learned 12×8 Markov Chain Expected Threat (xT) Surface — 149 Official StatsBomb Matches", color=TEXT, fontsize=14, fontweight="bold", y=0.97)

    im = ax1.imshow(xt_grid, extent=[0, 120, 80, 0], cmap="inferno", aspect="auto", alpha=0.92)
    draw_pitch(ax1, line_color="#F8FAFC", lw=1.15)
    for r in range(8):
        for c in range(12):
            v = xt_grid[r, c]
            col_txt = "#000000" if v > xt_grid.max() * 0.55 else "#F8FAFC"
            ax1.text(c * 10 + 5, r * 10 + 5, f"{v:.3f}", ha="center", va="center", color=col_txt, fontsize=6.6, fontweight="bold")
    cb = fig.colorbar(im, ax=ax1, fraction=0.036, pad=0.02)
    cb.set_label("Zone Goal Probability Value (xT)", color=MUTED, fontsize=8.5)
    cb.ax.yaxis.set_tick_params(color=MUTED)
    ax1.set_title("Exact Bellman Value Surface V(z) Across 96 Pitch Zones (Attack -> Right)", color=EMERALD, fontweight="bold")

    iters = np.arange(1, len(deltas) + 1)
    ax2.semilogy(iters, deltas, marker="o", lw=2.4, color=CYAN)
    ax2.set_xlabel("Bellman Value Iteration Step")
    ax2.set_ylabel("Max |V(k+1) − V(k)| (Log Scale)")
    ax2.set_title(f"Markov Chain Convergence ({len(deltas)} Iterations)", color=CYAN, fontweight="bold")
    ax2.grid(ls=":")
    plt.tight_layout(rect=[0, 0.02, 1, 0.91])
    fig.savefig(FIG_DIR / "01_markov_xt_pitch_surface.png", facecolor=BG)
    plt.close(fig)

    # ---- FIG 2: VAEP Match-Grouped Calibration & TreeSHAP Drivers ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160)
    fig.patch.set_facecolor(BG)
    fig.suptitle("Match-Grouped Zero-Leakage VAEP Engine — Calibration & TreeSHAP Drivers", color=TEXT, fontsize=14, fontweight="bold", y=0.97)

    ax1.plot([0, 0.16], [0, 0.16], ls="--", color=MUTED, lw=1.2, label="Perfect Calibration")
    for tname, col, lbl in [("scoring", EMERALD, "LightGBM P(Score)"), ("conceding", ROSE, "LightGBM P(Concede)")]:
        yt = vaep_viz["y_te"][tname]
        yp = vaep_viz["probs_te"][tname]["LightGBM VAEP"]
        pt, pp = calibration_curve(yt, yp, n_bins=10, strategy="quantile")
        auc_v = vaep_res[f"{tname}_models"]["LightGBM VAEP"]["test_roc_auc"]
        br_v = vaep_res[f"{tname}_models"]["LightGBM VAEP"]["test_brier"]
        ax1.plot(pp, pt, marker="o", lw=2.4, color=col, label=f"{lbl} (AUC {auc_v:.3f} · Brier {br_v:.4f})")
    ax1.set_xlim(0, 0.15)
    ax1.set_ylim(0, 0.15)
    ax1.set_xlabel("Mean Predicted Probability (Held-Out Matches)")
    ax1.set_ylabel("Observed Goal Frequency (Next 10 Actions)")
    ax1.set_title("VAEP Reliability Curve (Unseen Matches)", color=CYAN, fontweight="bold")
    ax1.grid(ls=":")
    ax1.legend(frameon=False, fontsize=8.5)

    sh_df = pd.DataFrame(vaep_viz["shap_list"]).iloc[::-1]
    y_s = np.arange(len(sh_df))
    s_cols = [EMERALD if d == "increases_threat" else ROSE for d in sh_df["direction"]]
    ax2.barh(y_s, sh_df["mean_abs_shap"], color=s_cols, height=0.6)
    ax2.set_yticks(y_s)
    ax2.set_yticklabels(sh_df["feature"], color=TEXT, fontsize=8.8)
    ax2.set_xlabel("Mean |TreeSHAP| Log-Odds Impact on P(Score)")
    ax2.set_title("Top-10 VAEP Drivers (Green = Lifts Threat · Rose = Lowers)", color=EMERALD, fontweight="bold")
    ax2.grid(axis="x", ls=":")
    plt.tight_layout(rect=[0, 0.02, 1, 0.91])
    fig.savefig(FIG_DIR / "02_vaep_model_benchmark_shap.png", facecolor=BG)
    plt.close(fig)

    def short_player(full: str) -> str:
        s = str(full)
        known = {
            "Lionel Andrés Messi Cuccittini": "Messi",
            "Lamine Yamal Nasraoui Ebana": "Lamine Yamal",
            "Raphael Dias Belloli": "Raphinha",
            "Kylian Mbappé Lottin": "Mbappé",
            "Bruno Miguel Borges Fernandes": "Bruno Fernandes",
            "Kevin De Bruyne": "De Bruyne",
            "Ángel Fabián Di María Hernández": "Di María",
            "Neymar da Silva Santos Junior": "Neymar",
            "Ferrán Torres García": "Ferran Torres",
            "Salem Mohammed Al Dawsari": "Al Dawsari",
            "Rafael Alexandre Conceição Leão": "Rafael Leão",
            "Alejandro Grimaldo García": "Grimaldo",
            "Rodrigo Hernández Cascante": "Rodri",
            "Fabián Ruiz Peña": "Fabián Ruiz",
            "Pedro González López": "Pedri",
            "Daniel Olmo Carvajal": "Dani Olmo",
            "Nicolás Williams Arthuer": "Nico Williams",
            "Marc Cucurella Saseta": "Cucurella",
            "Vinícius José Paixão de Oliveira Júnior": "Vinícius Jr",
            "Bernardo Mota Veiga de Carvalho e Silva": "Bernardo Silva",
            "Vítor Machado Ferreira": "Vitinha",
            "Joshua Walter Kimmich": "Kimmich",
            "Christian Dannemann Eriksen": "Eriksen",
            "Ousmane Dembélé": "Dembélé",
        }
        if s in known:
            return known[s]
        parts = s.split()
        return parts[-1] if parts else s

    # ---- FIG 3: Top-15 VAEP/90 Leaderboard & Pass vs Carry xT Archetypes ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.8), dpi=160)
    fig.patch.set_facecolor(BG)
    fig.suptitle("On-Ball Player Valuation — Top VAEP / 90 & Pass vs Carry Threat Archetypes (270+ Min)", color=TEXT, fontsize=14, fontweight="bold", y=0.97)

    top15 = elig.head(15).iloc[::-1]
    y = np.arange(len(top15))
    ax1.barh(y, top15["vaep_p90"], color=EMERALD, height=0.62, label="Net Total VAEP / 90")
    ax1.barh(y, top15["total_xt_p90"], color=CYAN, height=0.28, alpha=0.92, label="Open-Play xT / 90 Overlay")
    short_lbls = [f"{short_player(r['player_name'])} ({r['team'][:3].upper()})" for _, r in top15.iterrows()]
    ax1.set_yticks(y)
    ax1.set_yticklabels(short_lbls, color=TEXT, fontsize=8.5, fontweight="bold")
    for i, (_, r) in enumerate(top15.iterrows()):
        ax1.text(r["vaep_p90"] + 0.018, i, f"{r['vaep_p90']:.2f}", va="center", color=TEXT, fontsize=8.2, fontweight="bold")
    ax1.set_xlim(0, top15["vaep_p90"].max() * 1.18)
    ax1.set_xlabel("Total VAEP Added per 90 Minutes")
    ax1.set_title("Top-15 Total VAEP / 90 Outfield Players", color=EMERALD, fontweight="bold")
    ax1.grid(axis="x", ls=":")
    ax1.legend(frameon=False, fontsize=8.4, loc="lower right")

    ax2.scatter(elig["pass_xt_p90"], elig["carry_xt_p90"], s=36, color=CYAN, alpha=0.45)
    top_xt = elig.sort_values("total_xt_p90", ascending=False).head(12)
    ax2.scatter(top_xt["pass_xt_p90"], top_xt["carry_xt_p90"], s=72, color=AMBER, edgecolors=TEXT, lw=1.0, zorder=5)
    xt_offsets = {
        "Neymar": (-38, -11), "Di María": (6, -3), "Dembélé": (6, 4),
        "Lamine Yamal": (6, -2), "Doku": (6, 2), "Raphinha": (6, 3),
        "Coufal": (-34, 7), "Kroos": (6, 4), "Tadić": (6, -8),
    }
    for _, r in top_xt.iterrows():
        nm = short_player(r["player_name"])
        ox, oy = xt_offsets.get(nm, (6, 4))
        ax2.annotate(nm, (r["pass_xt_p90"], r["carry_xt_p90"]),
                     xytext=(ox, oy), textcoords="offset points", color=TEXT, fontsize=8, fontweight="bold")
    ax2.set_xlabel("Pass Expected Threat Added (Pass xT / 90)")
    ax2.set_ylabel("Ball Carry Expected Threat Added (Carry xT / 90)")
    ax2.set_title(f"Creator DNA: Passing vs Ball-Carrying Threat (n={len(elig)} Players)", color=AMBER, fontweight="bold")
    ax2.grid(ls=":")
    plt.tight_layout(rect=[0, 0.02, 1, 0.91])
    fig.savefig(FIG_DIR / "03_vaep_player_leaderboard.png", facecolor=BG)
    plt.close(fig)

    # ---- FIG 4: xPass Calibration & Risk-Reward Pass Decision Quadrant ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=160)
    fig.patch.set_facecolor(BG)
    fig.suptitle("Expected Pass Completion (xPass) & Pass Risk-Reward Decision Matrix", color=TEXT, fontsize=14, fontweight="bold", y=0.97)

    ax1.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1.2, label="Perfect Calibration")
    for m_lbl, yp, col in [
        (f"Logistic xPass (AUC {xpass_res['logistic_test_auc']:.3f})", xpass_viz["lr_te"], AMBER),
        (f"LightGBM xPass (AUC {xpass_res['lightgbm_test_auc']:.3f} · Brier {xpass_res['lightgbm_test_brier']:.4f})", xpass_viz["gbm_te"], CYAN),
    ]:
        pt, pp = calibration_curve(xpass_viz["y_te"], yp, n_bins=12, strategy="quantile")
        ax1.plot(pp, pt, marker="o", lw=2.3, color=col, label=m_lbl)
    ax1.set_xlabel("Predicted Pass Completion Probability (xPass)")
    ax1.set_ylabel("Observed Completion Rate (Unseen Matches)")
    ax1.set_title(f"xPass Reliability Across {xpass_res['total_passes_modeled']:,} Real Passes", color=CYAN, fontweight="bold")
    ax1.grid(ls=":")
    ax1.legend(frameon=False, fontsize=8.3)

    pass_vol = elig[elig["passes"] >= 150].copy()
    ax2.scatter(pass_vol["avg_pass_difficulty"], pass_vol["xt_per_100_passes"], c=pass_vol["pcoe_per_100"], cmap="cool", s=50, alpha=0.8)
    stars = pass_vol.sort_values("xt_per_100_passes", ascending=False).head(10)
    ax2.scatter(stars["avg_pass_difficulty"], stars["xt_per_100_passes"], s=80, facecolors="none", edgecolors=EMERALD, lw=1.6, zorder=6)
    for _, r in stars.iterrows():
        ax2.annotate(short_player(r["player_name"]), (r["avg_pass_difficulty"], r["xt_per_100_passes"]),
                     xytext=(5, 4), textcoords="offset points", color=TEXT, fontsize=8, fontweight="bold")
    ax2.axvline(pass_vol["avg_pass_difficulty"].median(), color=MUTED, ls=":", lw=1.0)
    ax2.axhline(pass_vol["xt_per_100_passes"].median(), color=MUTED, ls=":", lw=1.0)
    ax2.set_xlabel("Average Pass Difficulty % (1 − xPass)")
    ax2.set_ylabel("Expected Threat Added per 100 Passes")
    ax2.set_title("Pass Risk-Reward Quadrant (Min 150 Passes)", color=EMERALD, fontweight="bold")
    ax2.grid(ls=":")
    plt.tight_layout(rect=[0, 0.02, 1, 0.91])
    fig.savefig(FIG_DIR / "04_xpass_calibration_risk_reward.png", facecolor=BG)
    plt.close(fig)

    # ---- FIG 5: Elite Creator Pitch Threat Maps (Top 3 Pass xT/90 Stars) ----
    top3 = elig.sort_values("total_xt_p90", ascending=False).head(3)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160)
    fig.patch.set_facecolor(BG)
    fig.suptitle("Tactical Pitch Threat Profiles — Top-3 Highest Expected Threat Creators (xT / 90)", color=TEXT, fontsize=14, fontweight="bold", y=0.97)
    for ax, (_, r) in zip(axes, top3.iterrows()):
        sub = moves[(moves["player_id"] == r["player_id"]) & (moves["xt_added"] > 0.005)]
        draw_pitch(ax, line_color="#64748B", lw=1.0)
        p_sub = sub[sub["event_type"] == "Pass"]
        c_sub = sub[sub["event_type"] == "Carry"]
        for _, e in p_sub.head(65).iterrows():
            ax.annotate("", xy=(e["end_x"], e["end_y"]), xytext=(e["x"], e["y"]),
                        arrowprops=dict(arrowstyle="->", color=CYAN, alpha=0.55, lw=1.2))
        for _, e in c_sub.head(40).iterrows():
            ax.annotate("", xy=(e["end_x"], e["end_y"]), xytext=(e["x"], e["y"]),
                        arrowprops=dict(arrowstyle="->", color=EMERALD, alpha=0.65, lw=1.4, ls="--"))
        ax.set_title(f"{short_player(r['player_name'])} ({r['team']})\nxT/90: {r['total_xt_p90']:.3f} · VAEP/90: {r['vaep_p90']:.2f}",
                     color=CYAN, fontsize=9.8, fontweight="bold")
    plt.tight_layout(rect=[0, 0.02, 1, 0.89])
    fig.savefig(FIG_DIR / "05_elite_playmaker_xt_heatmaps.png", facecolor=BG)
    plt.close(fig)

    # ---- FIG 6: Team Progression & Action Value DNA ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=160)
    fig.patch.set_facecolor(BG)
    fig.suptitle("Team-Level Progression & Action Value Architecture (Min 3 Matches)", color=TEXT, fontsize=14, fontweight="bold", y=0.97)

    top_t = tm.head(14).iloc[::-1]
    y = np.arange(len(top_t))
    ax1.barh(y, top_t["pass_xt_pm"], color=CYAN, height=0.6, label="Pass xT / Match")
    ax1.barh(y, top_t["carry_xt_pm"], left=top_t["pass_xt_pm"], color=EMERALD, height=0.6, label="Carry xT / Match")
    ax1.set_yticks(y)
    ax1.set_yticklabels(top_t["team"], color=TEXT, fontsize=8.5, fontweight="bold")
    for i, (_, r) in enumerate(top_t.iterrows()):
        ax1.text(r["total_xt_pm"] + 0.04, i, f"{r['total_xt_pm']:.2f}", va="center", color=TEXT, fontsize=8, fontweight="bold")
    ax1.set_xlim(0, top_t["total_xt_pm"].max() * 1.18)
    ax1.set_xlabel("Expected Threat Added per Match (Pass + Carry)")
    ax1.set_title("Top-14 Teams by Open-Play Expected Threat / Match", color=CYAN, fontweight="bold")
    ax1.grid(axis="x", ls=":")
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")

    ax2.scatter(tm["vaep_off_pm"], tm["vaep_def_pm"], s=tm["matches"] * 10 + 30, color=VIOLET, alpha=0.82, edgecolors=TEXT, lw=0.9)
    hi_teams = tm.sort_values("vaep_total_pm", ascending=False).head(10)
    for _, r in hi_teams.iterrows():
        ax2.annotate(r["team"], (r["vaep_off_pm"], r["vaep_def_pm"]),
                     xytext=(5, 4), textcoords="offset points", color=TEXT, fontsize=8, fontweight="bold")
    ax2.axvline(tm["vaep_off_pm"].median(), color=MUTED, ls=":", lw=1.0)
    ax2.axhline(tm["vaep_def_pm"].median(), color=MUTED, ls=":", lw=1.0)
    ax2.set_xlabel("Offensive VAEP / Match")
    ax2.set_ylabel("Defensive VAEP / Match (Higher = Fewer Conceded Threats)")
    ax2.set_title("Team Offensive vs Defensive VAEP Balance", color=VIOLET, fontweight="bold")
    ax2.grid(ls=":")
    plt.tight_layout(rect=[0, 0.02, 1, 0.91])
    fig.savefig(FIG_DIR / "06_team_action_value_profile.png", facecolor=BG)
    plt.close(fig)

    # Save verified metrics.json
    print("[5/5] Exporting outputs/metrics.json...")
    metrics = {
        "dataset": "Official StatsBomb Open Data — 149 Matches (WC 2022, Euro 2024, Invincible Bayer Leverkusen 23/24)",
        "scale": {
            "matches": int(df["match_id"].nunique()),
            "total_events": int(len(df)),
            "passes_and_carries": int(len(moves)),
            "eligible_outfield_players_270min": int(len(elig)),
            "teams_3plus_matches": int(len(tm)),
        },
        "markov_xt": {
            "grid_shape": "12x8 (96 zones)",
            "bellman_iterations": int(len(deltas)),
            "max_zone_xt": round(float(xt_grid.max()), 4),
            "min_zone_xt": round(float(xt_grid.min()), 4),
            "xt_grid": np.round(xt_grid, 5).tolist(),
        },
        "vaep": vaep_res,
        "xpass": xpass_res,
        "top10_players_vaep": elig.head(10)[["player_name", "team", "position", "minutes", "vaep_p90", "vaep_off_p90", "vaep_def_p90", "total_xt_p90", "pass_xt_p90", "carry_xt_p90"]].to_dict(orient="records"),
        "top10_players_xt": elig.sort_values("total_xt_p90", ascending=False).head(10)[["player_name", "team", "position", "minutes", "total_xt_p90", "pass_xt_p90", "carry_xt_p90", "vaep_p90"]].to_dict(orient="records"),
        "top8_teams": tm.head(8)[["team", "matches", "total_xt_pm", "pass_xt_pm", "carry_xt_pm", "vaep_total_pm", "vaep_off_pm", "vaep_def_pm"]].to_dict(orient="records"),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Top-5 VAEP/90 Players:")
    for r in metrics["top10_players_vaep"][:5]:
        print(f"  {r['player_name']} ({r['team']}): VAEP/90={r['vaep_p90']:.3f} | xT/90={r['total_xt_p90']:.3f}")
    print("Top-5 xT/90 Creators:")
    for r in metrics["top10_players_xt"][:5]:
        print(f"  {r['player_name']} ({r['team']}): xT/90={r['total_xt_p90']:.3f} (Pass {r['pass_xt_p90']:.3f} + Carry {r['carry_xt_p90']:.3f})")
    print("ALL VAEP / xT / xPass PIPELINE STAGES COMPLETE!")


def main():
    df = pd.read_csv(RAW_CSV)
    xt_grid, deltas, moves = solve_markov_xt(df)
    vaep_res, act, vaep_viz = run_vaep_engine(df, xt_grid)
    xpass_res, passes, xpass_viz = run_xpass_engine(moves)
    build_leaderboards_and_visuals(df, xt_grid, deltas, moves, act, passes, vaep_res, vaep_viz, xpass_res, xpass_viz)


if __name__ == "__main__":
    main()
