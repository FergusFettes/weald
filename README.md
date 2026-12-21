# weald

Multi-taxon forest dynamics in JAX. A model is a recipe of process implementations over one of two
representations (`bins`: fixed height classes; `individuals`: whole trees in patches) that share the
same rate functions. Ground arrives through a declared contract (`weald.ground.contract`); the
built-in `SyntheticGround` provides designed climates, landforms and site-class mosaics, so weald
runs with nothing else. Design: `docs/architecture/index.html`.

## Run

    uv run pytest                 # ~30 s
    uv run weald bench            # all suites, ~2 min on a 14-core CPU
    uv run weald bench --quick    # smaller domains, ~40 s
    uv run weald audit            # recipe check; which (taxon, trait) pairs rest on priors

`weald bench` writes `out/bench/<date>/`: `results.parquet` (and `.csv`), `gradient.csv`,
`summary.md` and `summary.html`. Suites are kept in three kinds:

- **invariants** (`weald.bench.invariants`): must hold exactly.
- **convergence** (`weald.bench.convergence`): numerical results against a limit or analytic answer.
- **agreement** (`weald.bench.agreement`): measured differences with seed-to-seed spread, never asserted.

The harness (`weald.bench.harness`) scores the standard observation table
(`weald.observe.table`), never a model object.

## Layout

    core/       model step (bins, individuals), keyed draws, dispersal and tiling
    processes/  rate functions and their registry
    taxa/       trait library (data/british15.yaml, from landsim priors via tools/)
    ground/     contract, synthetic ground
    run/        recipes, runner (chunked scan, checkpoints, vmap batches), null model
    bench/      suites, patterns, harness
    observe/    observation table
