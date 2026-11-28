"""Export compact JSON payload for Live VAEP & Markov xT Pitch Explorer (docs/dashboard_data.json)."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DOCS = ROOT / "docs"
DOCS.mkdir(parents=True, exist_ok=True)


def main():
    m = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    pl = pd.read_csv(OUT / "player_vaep_xt_leaderboard.csv")
    tm = pd.read_csv(OUT / "team_action_value_summary.csv")

    players = []
    for _, r in pl.iterrows():
        players.append({
            "name": str(r["player_name"]),
            "team": str(r["team"]),
            "pos": str(r["position"]),
            "mins": int(r["minutes"]),
            "vaep": round(float(r["vaep_p90"]), 3),
            "v_off": round(float(r["vaep_off_p90"]), 3),
            "v_def": round(float(r["vaep_def_p90"]), 3),
            "v_ns": round(float(r["vaep_non_shot_p90"]), 3),
            "xt": round(float(r["total_xt_p90"]), 3),
            "p_xt": round(float(r["pass_xt_p90"]), 3),
            "c_xt": round(float(r["carry_xt_p90"]), 3),
            "comp": round(float(r["pass_comp_pct"]), 1),
            "diff": round(float(r["avg_pass_difficulty"]), 1),
            "pcoe": round(float(r["pcoe_per_100"]), 2),
        })

    teams = []
    for _, r in tm.iterrows():
        teams.append({
            "team": str(r["team"]),
            "matches": int(r["matches"]),
            "p_xt": round(float(r["pass_xt_pm"]), 3),
            "c_xt": round(float(r["carry_xt_pm"]), 3),
            "tot_xt": round(float(r["total_xt_pm"]), 3),
            "v_off": round(float(r["vaep_off_pm"]), 3),
            "v_def": round(float(r["vaep_def_pm"]), 3),
            "v_tot": round(float(r["vaep_total_pm"]), 3),
        })

    payload = {
        "scale": m["scale"],
        "xt_grid": m["markov_xt"]["xt_grid"],
        "xt_meta": {k: v for k, v in m["markov_xt"].items() if k != "xt_grid"},
        "vaep": {
            "score_auc": m["vaep"]["scoring_models"]["LightGBM VAEP"]["test_roc_auc"],
            "score_brier": m["vaep"]["scoring_models"]["LightGBM VAEP"]["test_brier"],
            "concede_auc": m["vaep"]["conceding_models"]["LightGBM VAEP"]["test_roc_auc"],
            "shap": m["vaep"]["top10_vaep_shap"],
        },
        "xpass": m["xpass"],
        "players": players,
        "teams": teams,
    }
    out_p = DOCS / "dashboard_data.json"
    out_p.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {out_p} ({out_p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
