# What stands between weald and a release

Checked on 26 December 2026 at `9a17471`, over today's files and all 1,048 commits on every branch. Licence pages were read that day. This is a reading, not legal advice. Nothing was rewritten, pushed or published.

## Must be settled first

### 1. TreeMig's species values: settled

- **Holds it:** 71 lines in `src/weald/taxa/data/british15.yaml`, 7 in `british_more.yaml`, 5 in `riparian.yaml`, and 450 values in `tools/swiss/swiss30.yaml`, which is close to a copy of `TreePars2.txt`. Also `paper/tables/forclim-like/traits.csv`.
- **Found:** the species file comes with TreeMig's starter kit, doi:10.16904/envidat.533, which is under CC BY-SA 4.0. Only the Fortran core is under CC BY-NC-SA.
- **Decided by Fergus, 26 December 2026:** it is CC BY-SA, and nobody need be asked. Single values stay, with the credit in `checks/data/README.md`. `swiss30.yaml` stays out of the release, as `scripts/clean_history.py` does.

### 2. Hülsmann's reserve plots: settled

- **Holds it:** `checks/data/odbl/`: `hulsmann2018_plots.csv` (197 plots) and `hulsmann2018_parts.csv` (54 reserves).
- **Found:** EnviDat doi:10.16904/envidat.27 is under ODbL with the Database Contents License. A table worked out from it may only go out under ODbL (4.4), and may lie beside code under another licence (4.5a). Fetching it instead changes nothing: scores and figures made from it call for the same (4.4c, 4.6).
- **Done:** a folder of its own with the licence and the credit, and `tools/hulsmann_plots.py`, which rebuilds the plots table from EnviDat's file byte for byte. `paper/methods.md`, section 6, carries the notice (4.3).

### 3. Rows kept for tests

- **Sealed:** 5 reserves, named in `hulsmann2018_parts.csv`, with 16 plots and all their values in `hulsmann2018_plots.csv`. They are spent once anyone can read them. They entered in `736562e` and are in every commit since.
- **Test:** 24 reserves, 101 plots, in the same files. Checks 2.1 to 2.3 have already been scored on them once (`checks/results/looks.txt`, 24 December).
- **Not quite blind already:** `paper/gaps.md` gives medians over all 197 plots, sealed ones included.
- **Pinewoods:** no survey row and no wood's name from the nine set aside is here. Their numbers are, in `tools/pinewoods/setaside.txt`, `seal.py` and `ids.txt`. Numbers alone spend nothing, for UKCEH's data are public.
- **What the cleaner cannot do:** EnviDat's file is open, `hulsmann2018_parts.csv` names the sealed reserves, and `tools/hulsmann_plots.py --sealed` makes their rows. Leaving the rows out keeps them from being read by accident, no more.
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
| Cleaned history, as wold's `clean_history.py` | forecasts dated before results, which is what the experiment log rests on | the address (mailmap and text), `/Users/` and `~` paths in files and messages, the sealed rows of the Hülsmann plots, `swiss30.yaml` |

**weald's own cleaner is `scripts/clean_history.py`** (tried on 26 December 2026: 960 commits in, 960 out, four seconds). It copies master to a new folder and changes nothing here:

```
uv run python scripts/clean_history.py ../weald-clean "Name <address>"
```

- **Left out of every commit:** the values of the 16 sealed plots, `swiss30.yaml`, the work address, home folders and private folders. Build and test rows, dates, order and the tag `step3-frozen` stay.
- **Not touched:** the TreeMig values in `british15.yaml` (item 1), the test rows, medians over all 197 plots in `paper/gaps.md`, and commit messages that name the librarian or the orchestrator.
- **It breaks:** `tools/swiss/` and the `swiss30` arm of `tools/sets_probe.py` need the library built again from TreeMig's file. Results of card 2 keep the mark of the plots file as it was.
- **Only master goes.** The ten branches that held work master lacked were read on 27 December 2026:
  - **merged:** `palimpsest/ground-kept`, `feat/live-pool`, and `palimpsest/soil-food` but for its two failed height rules (`docs/parked.md`, last section);
  - **already in master in a later form:** `feat/candidate-2-preset`, `feat/candidate-5`, `palimpsest/counted-seed`, `palimpsest/fast-britain`;
  - **left behind:** `feat/storm-edge` (no effect, `paper/methods.md`), `palimpsest/near-entry` (scripts with no result written down; its one bench of use came with soil-food), `palimpsest/hill-bands` (hill squares by bands of height: never judged, and the national driver has moved on since).

On the day, as wold did it:

1. Merge what should go (done on 27 December 2026).
2. `git bundle create ../weald-before-clean.bundle --all`, and `git bundle verify` it.
3. Run the cleaner; it must say "nothing found that must not be shown". Run the tests in the copy.
4. Copy `.git/filter-repo/commit-map` to `docs/old-commits.txt` in the copy and commit it, for files and messages go on naming old marks.
5. Rename the old GitHub repository to `weald-archive` and keep it private. Push the copy to a new `weald`. A force-push over the old one will not do: GitHub goes on serving old commits by their marks.
6. Every other clone must be cloned afresh. One push from an old clone brings the old history back.

## Should be mended

### 5. Forestry Commission figures: settled

`bk34_main_crop.csv`, `carron1968*.csv` and `storm1987_*.csv` come from Booklet 34 and Bulletins 45 and 87. All three carry a plain Crown copyright notice and name no one else's rights in the tables used. Forest Research gives them under the OGL v3 and asks for a credit line of its own, which is in `checks/data/README.md`.

### 6. Notice of whose data is here: settled

`checks/data/README.md` gives each file's origin, licence and credit, those in `tools/` and the values taken from LPJ-GUESS and TreeMig among them. The sources of `tools/humber_squares.csv` are read from wold's code of the day, for its store's own list was not at hand.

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
