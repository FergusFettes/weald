# weald — agent instructions

Read these before changing models, parameters, or tests:
- Canonical protocol: `../wold/docs/protocol.md`
- House style: `../wold/docs/house-style.md`
- Shared cross-repo exposure ledger (maintained outside the public repository)

## Checks & tests

```sh
uv run pytest
uv run ruff check
uv run weald provenance paper/tables    # regenerates paper/tables/ from records.yaml
```

- Keep hard runtime guards intact: `Model._need` (refuse settings missing required ground fields), `weald.run.boxes` config hash and explicit uncertain-end checks, and `checks/data/README.md` licence records.
- Do not silently fall back to default ground or trait values; every non-trivial constant must carry provenance (`sourced`, `derived`, `prior`, or `fitted`).

## Data tiers (check the exposure ledger before opening anything)

- **Tier 1 (`dev-panel`, open & reusable — label results `building`):** Hülsmann reserves build half (25 reserves), UKCEH Scottish pinewoods open 18 woods (17 eligible — report post-1971 commercial spruce exclusions like Glen Orchy/Ardgour alongside raw scores as exploratory sensitivity), 1987 storm stand heights, Bunce 1971 open two-thirds.
- **Tier 2 (`shut-confirmation` — DO NOT open until Tier 1 clears, upstream bugs are fixed, and candidate + analysis are frozen):**
  - Hülsmann test reserves (24 reserves, 101 plots)
  - Lothar storm felling (`checks/c4_5b_felling.py`)
  - Vessers Udde hazel-under-oak (pure overstory forcing may be extracted only if verified not to encode the 87-yr hazel outcome)
  - Fedorov 2023 (birch entry: crown cover by distance over years on old ploughland in a drier, more continental place), Wytham Woods
  - Suchockas 2001 (Lithuania — pine entry shape with distance only; currently the sole kept Scots pine entry judge)
  - NW German unthinned tables & EuMIXFOR (if one is moved to build, keep the other shut)
- **No fair test of entry (stay unopened):**
  - Boulant 2008 (pine, Causse Méjean — same ground as Debain 2007 build pine entry; not independent)
  - Boulant 2009 (pine — model study, not a field count)
  - Ruskule 2012 (birch — no distances from seed trees, plots only where trees already stood)
- **Tier 3 (`sealed-release` — sacred, release-only; never shrink retroactively):**
  - Hülsmann sealed (5 reserves, 16 plots)
  - UKCEH Scottish pinewoods sealed (9 of 27 woods)
  - Bunce 1971 set-aside (1/3)

## Profiles & ceremony

- Develop validated upstream trait/process improvements (`oak_measured`, `crowns_measured`, `graded-drought`, `esc_climate+exposure`) on a named `integration` profile, testing factors individually/factorially before bundling into the pinned release default.
- Single-commit `building` probes during exploration (no binding stop-guillotines); strict two-commit pre-registered forecast → result for Tier-2/3 confirmation and default changes.
- Original verdicts stay verbatim; log revised thresholds/exclusions as exploratory sensitivity until tested prospectively.
