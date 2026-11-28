import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_vaep_xt_metrics_and_convergence():
    m = json.loads((ROOT / "outputs" / "metrics.json").read_text(encoding="utf-8"))
    assert m["scale"]["matches"] == 149
    assert m["scale"]["total_events"] > 350_000
    assert 0.05 < m["markov_xt"]["max_zone_xt"] < 0.60
    assert m["vaep"]["scoring_models"]["LightGBM VAEP"]["test_roc_auc"] > 0.72
    assert m["xpass"]["lightgbm_test_auc"] > 0.80


def test_leaderboards_and_6_visuals():
    pl = pd.read_csv(ROOT / "outputs" / "player_vaep_xt_leaderboard.csv")
    assert len(pl) >= 250
    assert (pl["minutes"] >= 270).all()
    assert (pl["is_gk"] == 0).all()
    figs = list((ROOT / "outputs" / "figures").glob("*.png"))
    assert len(figs) == 10
    for f in figs:
        assert f.stat().st_size > 25_000
