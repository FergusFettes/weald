from weald import provenance as P
from weald.processes import rates  # noqa: F401  registers the rules
from weald.run import recipe as R
from weald.taxa.library import load


def test_everything_that_runs_has_a_record():
    assert not {k: v for k, v in P.missing().items() if v}


def test_the_walk_sees_every_module():
    import pkgutil

    import weald

    names = {m.name.removeprefix("weald.") for m in pkgutil.walk_packages(weald.__path__, "weald.")}
    seen = set(P.MODULES) | set(P.NO_RULES)
    assert not {n for n in names if n not in seen and n.split(".")[0] not in seen and n.rsplit(".", 1)[0] not in seen} - {
        "core", "ground", "observe", "processes", "run", "taxa"}


def test_the_papers_tables_are_the_codes(tmp_path):
    from pathlib import Path

    P.write(tmp_path)
    P.write_recipe(tmp_path, "forclim-like")
    paper = Path(__file__).parents[1] / "paper" / "tables"
    for f in sorted(tmp_path.rglob("*.*")):
        assert f.read_text() == (paper / f.relative_to(tmp_path)).read_text(), f"{f.name}: run `weald provenance paper/tables`"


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


def test_shared_files_are_wolds_copies():
    import hashlib
    from pathlib import Path
    src = Path(__file__).resolve().parents[1] / "src" / "weald"
    copied = {"provenance/walk.py": "99482bd7565cbc79d08968ce579bec30886d6e182c57a01ad418bfd96a3e3f32",  # wold 7b3c355
              "cards.py": "f57a20e732261e2181a67a16e7bdd432c078ae0fd8cc929044e4307b9b788201"}  # wold ad5c640  # fmt: skip
    for name, mark in copied.items():
        assert hashlib.sha256((src / name).read_bytes()).hexdigest() == mark, f"{name}: change it in wold, then copy it"
