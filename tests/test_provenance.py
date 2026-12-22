from weald import provenance as P
from weald.processes import rates  # noqa: F401  registers the rules
from weald.run import recipe as R
from weald.taxa.library import load


def test_everything_that_runs_has_a_record():
    assert P.missing() == {"rules": [], "components": [], "constants": []}


def test_every_trait_has_a_source_and_status():
    lib = load("british15+riparian")
    bad = [(t, k) for t, d in lib.taxa.items() for k, v in d.items()
           if v.get("method") not in ("sourced", "derived", "prior") or not v.get("src")]
    assert bad == []


def test_tables_cover_the_recipe():
    rec = R.load("forclim-like")
    tabs = P.tables(rec, load("british15"))
    assert "mortality/slow_growth_forclim" in set(tabs["rules"]["name"])
    assert tabs["count"].values.sum() == sum(len(tabs[k]) for k in ("rules", "constants", "traits"))


def test_report_follows_the_configuration_that_ran():
    from weald.bench.common import recipe
    from weald.provenance import tables
    from weald.taxa.library import load

    lib = load()
    base = tables(recipe("bins"), lib)["constants"].set_index("name")
    assert base.loc["config.disturbance_interval", "status"] == "published"
    rec = recipe("bins")
    rec["slots"]["disturbance"] = [{"use": "patch_reset", "interval_yr": 150}]
    other = tables(rec, lib)["constants"].set_index("name")
    assert other.loc["config.disturbance_interval", "status"] == "assumed"
    assert other.loc["config.disturbance_interval", "cite"] == ""


def test_lime_tw_seed_is_fitted():
    from weald.bench.common import recipe
    from weald.provenance import tables
    from weald.taxa.library import load

    t = tables(recipe("bins"), load())["traits"].set_index(["taxon", "trait"])
    assert t.loc[("lime", "tw_seed"), "status"] == "fitted"
