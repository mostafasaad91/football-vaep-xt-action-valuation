"""
Render 4 Additional Deep-Dive True AMOLED (#000000) Tactical Visuals (Figures 07..10)
for `football-vaep-xt-action-valuation`, bringing the full suite to 10 publication visuals.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "statsbomb_events_149_matches.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"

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
    "figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": TEXT, "grid.color": GRID, "grid.alpha": 0.4, "font.family": "DejaVu Sans",
})


def map_role_group(pos: str) -> str:
    p = str(pos)
    if "Center Back" in p:
        return "Center Backs"
    if "Back" in p or "Wing Back" in p:
        return "Fullbacks / Wingbacks"
    if "Defensive Midfield" in p:
        return "Defensive Mids (6)"
    if "Attacking Midfield" in p:
        return "Attacking Mids (10)"
    if "Midfield" in p:
        return "Central Mids (8)"
    if "Wing" in p:
        return "Wingers"
    if "Forward" in p or "Striker" in p:
        return "Strikers (9)"
    return "Other"


def main():
    print("Rendering 4 extra AMOLED visuals (07..10) for VAEP & xT Action Valuation...")
    df = pd.read_csv(RAW_CSV)
    elig = pd.read_csv(OUT_DIR / "player_vaep_xt_leaderboard.csv")
    metrics = pd.read_json(OUT_DIR / "metrics.json", typ="series")
    xt_grid = np.array(metrics["markov_xt"]["xt_grid"])
    V = xt_grid.ravel()

    # Attach xT added to passes & carries quickly
    moves = df[df["event_type"].isin(["Pass", "Carry"])].copy()
    zs = np.clip((moves["y"] / 80.0 * 8).astype(int), 0, 7) * 12 + np.clip((moves["x"] / 120.0 * 12).astype(int), 0, 11)
    ze = np.clip((moves["end_y"] / 80.0 * 8).astype(int), 0, 7) * 12 + np.clip((moves["end_x"] / 120.0 * 12).astype(int), 0, 11)
    ok = (moves["event_type"] == "Carry") | (moves["outcome"] == "Complete")
    moves["xt_added"] = np.where(ok, V[ze] - V[zs], 0.0)
    moves["is_complete"] = ok.astype(int)

    # ---- FIG 7: Positional Valuation Blueprint (Pass xT vs Carry xT vs VAEP/90) ----
    elig["role_group"] = elig["position"].apply(map_role_group)
    rg = elig[elig["role_group"] != "Other"].groupby("role_group", as_index=False).agg(
        players=("player_id", "count"),
        pass_xt=("pass_xt_p90", "mean"),
        carry_xt=("carry_xt_p90", "mean"),
        vaep_off=("vaep_off_p90", "mean"),
        vaep_def=("vaep_def_p90", "mean"),
        vaep_tot=("vaep_p90", "mean"),
    ).sort_values("vaep_tot", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160)
    fig.patch.set_facecolor(BG)
    fig.suptitle("Positional Action Valuation Blueprint — Threat Creation & VAEP by Role (270+ Min)", color=TEXT, fontsize=14, fontweight="bold", y=0.97)
    y = np.arange(len(rg))
    ax1.barh(y, rg["pass_xt"], color=CYAN, height=0.58, label="Avg Pass xT / 90")
    ax1.barh(y, rg["carry_xt"], left=rg["pass_xt"], color=EMERALD, height=0.58, label="Avg Carry xT / 90")
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r['role_group']} (n={int(r['players'])})" for _, r in rg.iterrows()], color=TEXT, fontsize=8.8, fontweight="bold")
    for i, (_, r) in enumerate(rg.iterrows()):
        tot = r["pass_xt"] + r["carry_xt"]
        ax1.text(tot + 0.004, i, f"{tot:.3f}", va="center", color=TEXT, fontsize=8.3, fontweight="bold")
    ax1.set_xlim(0, (rg["pass_xt"] + rg["carry_xt"]).max() * 1.2)
    ax1.set_xlabel("Mean Expected Threat Added per 90 (Pass + Carry)")
    ax1.set_title("Expected Threat (xT) Decomposition by Tactical Role", color=CYAN, fontweight="bold")
    ax1.grid(axis="x", ls=":")
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")

    ax2.barh(y + 0.16, rg["vaep_off"], height=0.30, color=EMERALD, label="Offensive VAEP / 90")
    ax2.barh(y - 0.16, rg["vaep_def"], height=0.30, color=VIOLET, label="Defensive VAEP / 90")
    ax2.axvline(0, color=MUTED, lw=1.0)
    ax2.set_yticks(y)
    ax2.set_yticklabels(rg["role_group"], color=TEXT, fontsize=8.8, fontweight="bold")
    ax2.set_xlabel("Mean VAEP Added per 90 Minutes")
    ax2.set_title("Offensive vs Defensive VAEP Contribution by Role", color=VIOLET, fontweight="bold")
    ax2.grid(axis="x", ls=":")
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")
    plt.tight_layout(rect=[0, 0.02, 1, 0.91])
    fig.savefig(FIG_DIR / "07_positional_vaep_xt_distributions.png", facecolor=BG)
    plt.close(fig)

    # ---- FIG 8: Pass Mechanics, Height & Defensive Pressure Impact ----
    ps = moves[moves["event_type"] == "Pass"].copy()
    cats = [
        ("Ground Pass (Free)", ps[(ps["pass_height"] == "Ground Pass") & (ps["under_pressure"] == 0)]),
        ("Ground Pass (Under Press)", ps[(ps["pass_height"] == "Ground Pass") & (ps["under_pressure"] == 1)]),
        ("Low Pass", ps[ps["pass_height"] == "Low Pass"]),
        ("High Pass", ps[ps["pass_height"] == "High Pass"]),
        ("Switch (>36m)", ps[ps["is_switch"] == 1]),
        ("Through Ball", ps[ps["is_through"] == 1]),
        ("Cross into Box", ps[ps["is_cross"] == 1]),
    ]
    c_rows = []
    for lbl, sub in cats:
        if len(sub) > 0:
            c_rows.append({
                "cat": lbl, "n": len(sub),
                "comp_pct": sub["is_complete"].mean() * 100,
                "xt_per_100": sub["xt_added"].mean() * 100,
            })
    cdf = pd.DataFrame(c_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.3), dpi=160)
    fig.patch.set_facecolor(BG)
    fig.suptitle(f"Pass Mechanics & Pressure Impact — Completion Rate vs Threat Reward ({len(ps):,} Real Passes)", color=TEXT, fontsize=14, fontweight="bold", y=0.97)
    y = np.arange(len(cdf))
    cols1 = [EMERALD if v >= 80 else CYAN if v >= 60 else AMBER if v >= 40 else ROSE for v in cdf["comp_pct"]]
    ax1.barh(y, cdf["comp_pct"], color=cols1, height=0.58)
    ax1.set_yticks(y)
    ax1.set_yticklabels(cdf["cat"], color=TEXT, fontsize=8.8, fontweight="bold")
    for i, r in cdf.iterrows():
        ax1.text(r["comp_pct"] + 1.2, i, f"{r['comp_pct']:.1f}%", va="center", color=TEXT, fontsize=8.3, fontweight="bold")
    ax1.set_xlim(0, 108)
    ax1.set_xlabel("Actual Pass Completion Rate (%)")
    ax1.set_title("Completion Probability by Pass Type & Pressure", color=CYAN, fontweight="bold")
    ax1.grid(axis="x", ls=":")

    cols2 = [AMBER if v >= 1.5 else EMERALD if v >= 0.5 else CYAN for v in cdf["xt_per_100"]]
    ax2.barh(y, cdf["xt_per_100"], color=cols2, height=0.58)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cdf["cat"], color=TEXT, fontsize=8.8, fontweight="bold")
    for i, r in cdf.iterrows():
        ax2.text(r["xt_per_100"] + 0.06, i, f"+{r['xt_per_100']:.2f}", va="center", color=TEXT, fontsize=8.3, fontweight="bold")
    ax2.set_xlim(0, cdf["xt_per_100"].max() * 1.25)
    ax2.set_xlabel("Expected Threat Added per 100 Attempts (xT × 100)")
    ax2.set_title("Threat Reward per 100 Passes (Why Risky Passes Pay Off)", color=AMBER, fontweight="bold")
    ax2.grid(axis="x", ls=":")
    plt.tight_layout(rect=[0, 0.02, 1, 0.91])
    fig.savefig(FIG_DIR / "08_pass_type_height_pressure_impact.png", facecolor=BG)
    plt.close(fig)

    # ---- FIG 9: Match-Flow Threat Evolution (0-90+ Min) & Pass Distance Curve ----
    moves["min_bin"] = pd.cut(moves["minute"], bins=[-1, 15, 30, 45, 60, 75, 90, 130],
                              labels=["0–15'", "15–30'", "30–45'", "45–60'", "60–75'", "75–90'", "90'+"])
    mb = moves.groupby("min_bin", observed=True).agg(
        pass_xt=("xt_added", lambda s: s[moves.loc[s.index, "event_type"] == "Pass"].sum()),
        carry_xt=("xt_added", lambda s: s[moves.loc[s.index, "event_type"] == "Carry"].sum()),
        actions=("event_index", "count"),
    ).reset_index()
    mb["xt_per_1k"] = ((mb["pass_xt"] + mb["carry_xt"]) / mb["actions"]) * 1000.0

    ps["dist_bin"] = pd.cut(ps["pass_length"], bins=[0, 10, 20, 30, 45, 120],
                            labels=["0–10m\nShort", "10–20m\nMedium", "20–30m\nLine-Break", "30–45m\nLong", "45m+\nSwitch"])
    db = ps.groupby("dist_bin", observed=True).agg(
        comp_pct=("is_complete", lambda s: s.mean() * 100),
        xt_100=("xt_added", lambda s: s.mean() * 100),
    ).reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.3), dpi=160)
    fig.patch.set_facecolor(BG)
    fig.suptitle("Match-Flow Threat Dynamics (0–90'+) & Pass Distance Risk-Reward Curve", color=TEXT, fontsize=14, fontweight="bold", y=0.97)
    x1 = np.arange(len(mb))
    ax1.bar(x1, mb["xt_per_1k"], color=[CYAN, CYAN, EMERALD, CYAN, AMBER, EMERALD, ROSE], width=0.58)
    for i, v in enumerate(mb["xt_per_1k"]):
        ax1.text(i, v + 0.08, f"{v:.2f}", ha="center", color=TEXT, fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(mb["min_bin"], color=TEXT, fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("Expected Threat Added per 1,000 Actions")
    ax1.set_title("Threat Intensity Across Match Intervals (Late-Game Surge)", color=EMERALD, fontweight="bold")
    ax1.set_ylim(0, mb["xt_per_1k"].max() * 1.18)
    ax1.grid(axis="y", ls=":")

    x2 = np.arange(len(db))
    ax2_t = ax2.twinx()
    ax2.bar(x2 - 0.16, db["comp_pct"], width=0.32, color=CYAN, label="Completion Rate (%)")
    ax2_t.bar(x2 + 0.16, db["xt_100"], width=0.32, color=AMBER, label="xT Added / 100 Passes")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(db["dist_bin"], color=TEXT, fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Pass Completion %", color=CYAN)
    ax2_t.set_ylabel("xT Added per 100 Passes", color=AMBER)
    ax2.set_title("Pass Distance Trade-Off: Completion vs Threat Gain", color=AMBER, fontweight="bold")
    ax2.grid(axis="y", ls=":")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_t.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8.2, loc="upper right")
    plt.tight_layout(rect=[0, 0.02, 1, 0.91])
    fig.savefig(FIG_DIR / "09_vaep_action_type_breakdown.png", facecolor=BG)
    plt.close(fig)

    # ---- FIG 10: Competition Comparison (WC 2022 vs Euro 2024 vs Bundesliga 23/24) & Non-Shot Creators ----
    comp_m = moves.groupby("competition", as_index=False).agg(
        matches=("match_id", "nunique"),
        pass_xt=("xt_added", lambda s: s[moves.loc[s.index, "event_type"] == "Pass"].sum()),
        carry_xt=("xt_added", lambda s: s[moves.loc[s.index, "event_type"] == "Carry"].sum()),
        comp_pct=("is_complete", lambda s: s[moves.loc[s.index, "event_type"] == "Pass"].mean() * 100),
    )
    comp_m["pass_xt_pm"] = comp_m["pass_xt"] / comp_m["matches"]
    comp_m["carry_xt_pm"] = comp_m["carry_xt"] / comp_m["matches"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160)
    fig.patch.set_facecolor(BG)
    fig.suptitle("Competition Tempo Benchmark & Pure Non-Shot VAEP Creators (Excluding Shots)", color=TEXT, fontsize=14, fontweight="bold", y=0.97)
    x = np.arange(len(comp_m))
    ax1.bar(x - 0.16, comp_m["pass_xt_pm"], width=0.32, color=CYAN, label="Pass xT / Match")
    ax1.bar(x + 0.16, comp_m["carry_xt_pm"], width=0.32, color=EMERALD, label="Carry xT / Match")
    for i, r in comp_m.iterrows():
        ax1.text(i - 0.16, r["pass_xt_pm"] + 0.05, f"{r['pass_xt_pm']:.2f}", ha="center", color=CYAN, fontsize=8.5, fontweight="bold")
        ax1.text(i + 0.16, r["carry_xt_pm"] + 0.05, f"{r['carry_xt_pm']:.2f}", ha="center", color=EMERALD, fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{r['competition']}\n({int(r['matches'])} matches)" for _, r in comp_m.iterrows()], color=TEXT, fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("Total Expected Threat Generated per Match")
    ax1.set_ylim(0, max(comp_m["pass_xt_pm"].max(), comp_m["carry_xt_pm"].max()) * 1.22)
    ax1.set_title("Pass vs Carry Threat Generation by Competition", color=CYAN, fontweight="bold")
    ax1.grid(axis="y", ls=":")
    ax1.legend(frameon=False, fontsize=8.5)

    ns = elig.sort_values("vaep_non_shot_p90", ascending=False).head(12).iloc[::-1]
    y2 = np.arange(len(ns))
    ax2.barh(y2, ns["vaep_non_shot_p90"], color=VIOLET, height=0.6)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([f"{r['player_name'].split()[-1]} ({r['team'][:3].upper()})" for _, r in ns.iterrows()], color=TEXT, fontsize=8.5, fontweight="bold")
    for i, v in enumerate(ns["vaep_non_shot_p90"]):
        ax2.text(v + 0.008, i, f"{v:.3f}", va="center", color=TEXT, fontsize=8.2, fontweight="bold")
    ax2.set_xlim(0, ns["vaep_non_shot_p90"].max() * 1.22)
    ax2.set_xlabel("Non-Shot VAEP Added per 90 (Pure Buildup, Passing & Defending)")
    ax2.set_title("Top-12 Non-Shot Value Engines (No Shot/Goal Bias)", color=VIOLET, fontweight="bold")
    ax2.grid(axis="x", ls=":")
    plt.tight_layout(rect=[0, 0.02, 1, 0.91])
    fig.savefig(FIG_DIR / "10_competition_comparison_wc_euro_bl.png", facecolor=BG)
    plt.close(fig)

    print("Saved 4 extra VAEP/xT AMOLED visuals (07..10) -> Total = 10 visuals!")


if __name__ == "__main__":
    main()
