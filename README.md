# weald

Multi-taxon forest dynamics in JAX. A model is a recipe of process implementations over one of two
representations (`bins`: diameter classes; `individuals`: whole trees in patches) that share the
same rate functions. Ground arrives through a declared contract (`weald.ground.contract`); the
built-in `SyntheticGround` provides designed climates, landforms and site-class mosaics, so weald
runs with nothing else. Taxa are data: the first library is `british15`, fifteen British taxa. The model is described in `paper/methods.md`.

## Run

    uv sync
    uv run pytest                 # the suite, ~20 min on efficiency cores
    uv run weald bench            # invariants, convergence, the default gradient; ~70 s
    uv run weald bench --full     # every variant and diagnostic; suites run in parallel (--workers 3 --threads 4)
    uv run weald bench --quick    # smaller domains, with either mode
    uv run weald audit            # recipe check; which (taxon, trait) pairs rest on priors
    uv run weald provenance       # every rule, number and table with its source, status and how it was read (paper/tables/)

`weald bench` writes `out/bench/<date>/`: `results.parquet` (and `.csv`), `gradient.csv`,
`gradient_<variant>.csv` per compared variant, `summary.md` and `summary.html`. Suites are kept in three kinds:

- **invariants** (`weald.bench.invariants`): must hold exactly.
- **convergence** (`weald.bench.convergence`): numerical results against a limit or analytic answer.
- **agreement** (`weald.bench.agreement`): measured differences with seed-to-seed spread, never asserted.

The harness (`weald.bench.harness`) scores the standard observation table
(`weald.observe.table`), never a model object.

`scripts/picture.py` draws a stand, or a box of real ground: `docs/first-picture.md`.

## Results and sources

- `paper/methods.md`: the model description (ODD), every default and the rules left out with their results (section 8.5); `paper/gaps.md`: open questions.
- `paper/tables/`: every function, number and module table of the code with its source, status and how the source was read (wold's walk); `paper/tables/forclim-like/`: the rules, constants and traits that recipe runs. Both rebuilt by `uv run weald provenance paper/tables`; a test fails when they part from the code.
- `src/weald/provenance/records.yaml`: the source records the tables are built from.
- Bench output goes to `out/` (not in git).

## Licence

The code is under Apache-2.0 (`LICENSE`). Data from others keep their own licences: `checks/data/README.md` lists them, with the credits. `checks/data/odbl/` is under the ODbL.

## Not in this copy

- **Old commit marks.** Files and commit messages name commits by the marks they had before this repository was opened; `docs/old-commits.txt` gives the new one for each.
- **`tools/swiss/swiss30.yaml`** is close to a copy of TreeMig's species table, which is under CC BY-SA 4.0. `tools/swiss/build_library.py` makes it from TreeMig's own file (https://doi.org/10.16904/envidat.533); `tools/swiss/` and one arm of `tools/sets_probe.py` need it.
- **Sealed reserves** are left out of `checks/data/odbl/hulsmann2018_plots.csv`. Please leave them shut: they are kept to score a release on.

## Files that are not here

Some scripts read files too large, or not ours, to keep here. Each is named by an environment variable; a script stops, or its test or check is skipped, when one it needs is not set.

| Variable | What it names | Read by |
|---|---|---|
| `PINEWOODS_DIR` | folder with `raw/` (UKCEH's surveys) and `open/`, which `tools/pinewoods/seal.py` writes | `checks/card3.py`, `tools/pinewoods/` |
| `PINEWOODS_INPUTS` | folder with wold's `pinewoods-18-weather.csv` and `pinewoods-18-ground.csv` | `checks/card3.py` |
| `WOLD_GB` | wold's natural store of Britain | `tools/humber.py`, `tests/test_tiles.py` |
| `KALUGA_STEMS` | the trees of Kaluzhskie Zaseki in 1988 and 2018 (Shashkov et al. 2022) | `bench_box/kaluga.py` |
| `CROWN_TABLE` | crown area by trunk thickness, from Tallo | `tests/test_crowns_counted.py` |
| `WOLD_SRC`, `WOLD_EXPERIMENTS`, `WOLD_OUT` | wold's `src/`, `experiments/` and `out/` | `bench_box/` |
| `PALIMPSEST_DIR`, `WIGHTS_DIR` | those packages' folders | `bench_box/` |
| `BENCH_WEATHER`, `GUSTS`, `RANNOCH_GROUND`, `JFIT_CLASSES` | saved weather, gusts, ground and stand classes | `bench_box/` |
| `LANDSIM`, `RUN50`, `BENCH_OUT` | landsim's folder, its water run, where runs are written | `bench_box/` |

## Representations

Use single trees (`individuals`) for boxes and any run starting from a closed wood; use grouped
trees (`bins`) only for national runs or from bare ground. From a closed start, `bins` misses
single-tree self-thinning: under `bin_move: mean` each diameter class moves as one, so no stem
falls behind and stands overfill (closed pine reaches 103 m²/ha at 200 years against 63–83 for
single trees), whereas under the default `bin_move: share` classes split across neighbours and
can thin too heavily (closed pine falls to 28–39 m²/ha); from bare ground the two agree. Single
trees cost about 1.6x as much; `Runner.run` warns when `bins` starts from a closed wood (crown
cover >= 0.5).

## Stem draws

Stem counts move by keyed stochastic rounding (`draws: round`, the default). `draws: binomial` draws
whole stems binomially (and recruits as Poisson): 47-107x slower, with a seed-to-seed spread 1.0-1.9x
wider for basal area and 1.0-3.5x for stems; means do not move. Use `binomial` for questions about
rarity or extinction, where rounding understates the spread.

## Editing a stand between runs

`Runner.clear(state, area, taxa=None)` removes stems over a mask or area fraction per cell (or per
cell and class); `Runner.plant(state, taxon, stems, height)` adds stems per cell (or cell and class),
none on treeless classes. Both return the new state and the stems moved per (cell, class, taxon), so
the ledger stays exact.

## Dead wood

Set `dead_wood=True` when creating the runner to start with empty stocks. The default is off.
After a run, `runner.dead_wood(state)` gives remaining `volume` in m³ per stand and
`fraction_standing` (zero when empty). With representative patches these are patch values.
Multiply volumes by `runner.model.speaks(state["frac"])` on an untiled grid to recover class totals.

The arrays `standing`, `lying` and cumulative `decayed` have two more axes, taxon in library
order and diameter at death (under 10 cm, 10 to under 30 cm, at least 30 cm).
Their sum accounts for the original stem volume, estimated as 0.45 × basal area × height.
Volume is expressed as the equivalent amount of fresh wood. Roots and branches are excluded.

Each year old wood decays, then a share of the surviving standing wood falls.
Wind adds fallen stems. All other recorded deaths add standing stems, including fire kills.
With the pool on, the model records flood deaths when size classes carry stems into water
or when single trees lose all the ground in their class. Their wood stands on the ground
that changed class and starts to decay the following year. With representative patches,
flood deaths still follow the share of ground lost. Compact runs age wood on water
without growing trees there.
Between years, `burn` and `blow` add wood immediately and `clear` removes trees from the site.
The model assumes full stem retention even after fire. Fall and decay rates by kind are
priors (`WOOD_RATES` in `processes/rates.py`). No fire or disease rule reads these stocks yet.

## Speed

Only stands that can hold trees are stepped (`compact`, on by default, whole stems only): a chunk whose
class fractions do not change runs on those stands alone and gives the dense step's results bit for bit.
`dtype: float32` runs the model with 64-bit floats off: 1.3-1.5x faster; basal area moved by under
0.005 m2/ha over 77 gradient sites and 800 years.

## Layout

    core/       model step (bins, individuals), keyed draws, dispersal and tiling
    processes/  rate functions and their registry
    taxa/       trait library (data/british15.yaml, from landsim priors via tools/)
    ground/     contract, synthetic ground
    run/        recipes, runner (chunked scan, checkpoints, vmap batches), null model
    bench/      suites, patterns, harness
    observe/    observation table

## Experiment log

Experiments live in commit messages. A commit that states, settles or withdraws one ends with a block:

    Experiment: short-name            (another repository's: wold:name)
    Verdict: forecast | adopted | off | failed | open | withdrawn
    Finding: one line, with the number and what it is held against
    Relies-on: names                  (optional)
    Replaces: names                   (optional)

Forecast and result go in separate commits, the forecast first. Never edit a pushed commit: a correction is a new commit (`--allow-empty` if no file changes). The latest block is where an experiment stands.
