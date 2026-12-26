# What stands between weald and a release

Checked on 26 December 2026 at `9a17471`, over today's files and all 1,048 commits on every branch. Licence pages were read that day. This is a reading, not legal advice. Nothing was rewritten, pushed or published.

## Must be settled first

### 1. TreeMig's species values

- **Holds it:** 71 values in `src/weald/taxa/data/british15.yaml`, 7 in `british_more.yaml`, 5 lines in `riparian.yaml`, and 450 in `tools/swiss/swiss30.yaml`, which is close to a copy of `TreePars2.txt`. Also `paper/tables/forclim-like/traits.csv`.
- **Found:** TreeMig's site gives its Fortran core under CC BY-NC-SA 4.0. The record of the package's code (doi:10.16904/envidat.753) says CC BY-SA. The site also says TreeMig and its example data "can be freely used for your work". None names the species file.
- **Why it matters:** either licence would clash with Apache-2.0 for a copied table. Single facts cited from a source are a weaker case than `swiss30.yaml`, which takes the table whole.
- **Clears it:** a line from WSL on the species file. Or leave `swiss30.yaml` out (only `tools/swiss/` and `tools/sets_probe.py` use it) and take the `british15` values from other sources.

### 2. Hülsmann's reserve plots

- **Holds it:** `checks/data/hulsmann2018_plots.csv` (197 plots) and `hulsmann2018_parts.csv` (54 reserves).
- **Found:** EnviDat doi:10.16904/envidat.27 is under ODbL with the Database Contents License. A table worked out from it is a derivative database, which may only go out under ODbL (4.4). It may lie beside code under another licence as part of a collection (4.5a).
- **So:** it cannot be under Apache-2.0, but can sit in an Apache-2.0 repository if it is marked as ODbL. No such mark exists today: only the checks' `licence` lines say so.
- **Clears it:** a folder of its own with the ODbL notice, the authors and the DOI. Or leave it out and fetch it.

### 3. Rows kept for tests

- **Sealed:** 5 reserves, named in `hulsmann2018_parts.csv`, with 16 plots and all their values in `hulsmann2018_plots.csv`. They are spent once anyone can read them. They entered in `736562e` and are in every commit since.
- **Test:** 24 reserves, 101 plots, in the same files. Checks 2.1 to 2.3 have already been scored on them once (`checks/results/looks.txt`, 24 December).
- **Not quite blind already:** `paper/gaps.md` gives medians over all 197 plots, sealed ones included.
- **Pinewoods:** no survey row and no wood's name from the nine set aside is here. Their numbers are, in `tools/pinewoods/setaside.txt`, `seal.py` and `ids.txt`. Numbers alone spend nothing, for UKCEH's data are public.
- **Clears it:** publish the build rows only, in a file of their own, and take the old files out of the history.

### 4. The history

- **Work address:** every commit on every branch has a work address as author and committer. One old `pyproject.toml` (`0a01a18`, changed in `f77a47c`) has it too.
- **Home folder:** a home folder in `tools/pinewoods/power2.py`, `power3.py` and `seal.py`, from `5171aab` until `a56a4c9`.
- **Private folders:** `~/orchestrator`, `~/worldtree`, `~/wkt` and `~/tmp` in old files, and in the words of 17 or so commits.
- **Inside talk:** some 70 lines of commit messages name the librarian, and as many the orchestrator.
- **Secrets:** none found by pattern: keys, tokens, passwords, private keys, addresses of machines.
- **Large files:** none. The largest is 215 KB.

Two ways out:

| | Keeps | Must strip |
|---|---|---|
| One-commit copy, as wold's `public_copy.py` | today's files on a list | nothing old goes; needs a `public.yaml` for weald |
| Cleaned history, as wold's `clean_history.py` | forecasts dated before results, which is what the experiment log rests on | the address (mailmap and text), `/Users/` and `~` paths in files and messages, every version of the two Hülsmann files, `swiss30.yaml` if item 1 goes badly |

**weald's own cleaner is `scripts/clean_history.py`** (tried on 26 December 2026: 960 commits in, 960 out, four seconds). It copies master to a new folder and changes nothing here:

```
uv run python scripts/clean_history.py ../weald-clean "Name <address>"
```

- **Left out of every commit:** the values of the 16 sealed plots, `swiss30.yaml`, the work address, home folders and private folders. Build and test rows, dates, order and the tag `step3-frozen` stay.
- **Not touched:** the TreeMig values in `british15.yaml` (item 1), the test rows, medians over all 197 plots in `paper/gaps.md`, and commit messages that name the librarian or the orchestrator.
- **It breaks:** `tools/swiss/` and the `swiss30` arm of `tools/sets_probe.py` need the library built again from TreeMig's file. Results of card 2 keep the mark of the plots file as it was.
- **Only master goes.** On that day ten branches held work master lacks. Merge them first or leave them in the old repository.

On the day, as wold did it:

1. Settle items 1, 2 and 6, and merge what should go.
2. `git bundle create ../weald-before-clean.bundle --all`, and `git bundle verify` it.
3. Run the cleaner; it must say "nothing found that must not be shown". Run the tests in the copy.
4. Copy `.git/filter-repo/commit-map` to `docs/old-commits.txt` in the copy and commit it, for files and messages go on naming old marks.
5. Rename the old GitHub repository to `weald-archive` and keep it private. Push the copy to a new `weald`. A force-push over the old one will not do: GitHub goes on serving old commits by their marks.
6. Every other clone must be cloned afresh. One push from an old clone brings the old history back.

## Should be mended

### 5. Forestry Commission figures

- **Holds it:** `bk34_main_crop.csv` (most of Tables 58 and 70 to 72 for four species groups), `carron1968*.csv`, `storm1987_*.csv`.
- **Found:** Crown copyright. Forest Research's archive page for Booklet 34 says "All content is available under the Open Government Licence v3.0, except where otherwise stated." The scanned booklet's own notice could not be read.
- **Clears it:** the OGL credit beside the files, and a look at the first pages of Booklet 34 and Bulletins 45 and 87 for a notice that says otherwise.

### 6. No notice of whose data is here

There is no file that credits sources. A `checks/data/README.md` should give each file its origin, licence and credit. Also owed:

- **UKCEH pinewoods**, OGL v3: "Contains data supplied by UK Centre for Ecology & Hydrology." In `tools/pinewoods/MANIFEST.txt`, not where a reader would look.
- **MeteoSwiss**, CC BY 4.0: "Source: MeteoSwiss", for `tools/swiss/climate.csv`. In `sites.py` only.
- **`tools/humber_squares.csv`:** numbers from wold's store; its sources' credits are in wold's registry and were not traced here.
- **LPJ-GUESS**, MPL 2.0: 73 values in `british15.yaml` come from its European species file. Few and cited, but it should be named.

### 7. Names only we understand

- **Librarian's notes:** some 34 files (`light-by-tree-1.md`, `adult-death-by-growth-1.md` and so on) are cited in `src/`, `paper/` and `docs/`, and a reader cannot open them. Many stand beside the paper they rest on. Where the note is the only source, the claim cannot be checked.
- **`tree-theory 09`:** the source given for crown areas, 55 mentions, mostly in `british15.yaml`, `trait_classes.yaml` and the tables.
- **People and marks:** `shared-reviewer` (36), `orch <mark>`, `tree-round/12-far-tail-rule.md`.
- **Machine folders:** `/work/...` in `bench_box/`, which records runs on one machine. Simplest is to leave `bench_box/` out of the copy.
- **Source text in tables:** mend `records.yaml` and the trait files, then run `uv run weald provenance paper/tables`.

### 8. Stale pages

- **`docs/architecture/index.html`:** last touched before today at `0a01a18`, 952 commits before `9a17471`. It calls itself "sketch v0.3" and tells of landsim's tree model as today's. `README.md` names it as the design. Rewrite it or drop it.
- **`paper/methods.md`:** last touched at `c3d947b`, 504 commits before `9a17471`. The `boxes` preset and what came with it are later. Its tables are current, for a test holds them to the code; its words are not.

## Done on 26 December 2026

- Apache-2.0 `LICENSE`, licence and author in `pyproject.toml`, no address.
- Home folders and private paths are out of today's files. Outside files are named by variables, listed in `README.md`.
- Lint rules, a pre-commit file and a nightly workflow, as wold has them.

## Yours alone

Whether to publish, under which name, and with which history.
