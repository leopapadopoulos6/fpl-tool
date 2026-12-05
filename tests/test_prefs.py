"""Manager preferences: avoided players are never bought; owned ones are not force-sold."""

from fpl import prefs
from tests.test_milp import cand, run, toy


def test_load_and_match_names(tmp_path, monkeypatch):
    p = tmp_path / "prefs.toml"
    p.write_text('avoid = ["c100", "Nobody"]\n')
    monkeypatch.setenv("FPL_PREFS", str(p))
    pl, _ = toy([cand(100), cand(101)])
    assert prefs.load() == {"avoid": ["c100", "Nobody"]}
    assert prefs.avoided(pl) == {100}  # unknown names are logged, not fatal


def test_missing_file_means_no_prefs(tmp_path, monkeypatch):
    monkeypatch.setenv("FPL_PREFS", str(tmp_path / "none.toml"))
    pl, _ = toy([cand(100)])
    assert prefs.avoided(pl) == set()


def test_avoided_player_is_never_bought(rules):
    pl, xp = toy([cand(100, xp=12.0), cand(101, xp=5.5)])
    assert run(pl, xp, rules=rules).gws[0].buys == [100]
    banned = prefs.avoided(pl, {"avoid": ["c100"]})
    g = run(pl, xp, rules=rules, banned=banned).gws[0]
    assert 100 not in g.buys and g.buys == [101]


def test_avoided_owned_player_is_kept(rules):
    pl, xp = toy([])
    xp.loc[3] = 9.0  # own3, a defender worth keeping
    g = run(pl, xp, rules=rules, banned=prefs.avoided(pl, {"avoid": ["own3"]})).gws[0]
    assert 3 in g.lineup and 3 not in g.sells
