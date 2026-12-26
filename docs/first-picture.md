# From nothing to a first picture

Needs [uv](https://docs.astral.sh/uv/) on macOS or Linux. From a clone of the repository:

## One stand

```sh
uv sync
uv run --with matplotlib python scripts/picture.py out/rannoch.png --site rannoch
```

Nothing is downloaded but the packages, and no graphics card is needed. It draws a hundred years from bare ground: top height beside Forestry Commission Booklet 34's yield classes, trunk area by kind, how thick the trunks are at the end, and the young trees and crown cover year by year. The bands run between weald's `low` and `high` ends for how well young trees grow in shade.

```sh
uv run --with matplotlib python scripts/picture.py out/oak.png --site lowland-oak --start planted --years 80
uv run --with matplotlib python scripts/picture.py out/deer.png --site mar-lodge --deer 10 --species pine birch --seed 2
```

`--site` is `rannoch`, `mar-lodge` or `lowland-oak`. `--start planted` sets 2,500 trees a hectare of the kind named first; the others come by seed. `--cells 1` is quicker and rougher. Booklet 34's lines are left out if `checks/data/bk34_main_crop.csv` is not there.

## A piece of real ground

This needs a store of ground cut by [wold](https://github.com/FergusFettes/wold), whose own first page tells how to cut one of Britain. Name its folder and a box in metres:

```sh
uv run --with matplotlib --extra tiles python scripts/picture.py out/humber.png --store ../wold/out/humber --bbox 480000 418000 490000 428000 --years 100 --deer 5
```

It maps the leading kind, crown cover, trunk area and young trees at three times, with the height and wetness of the land, trunk area over the years, and trunk area by habitat at the end. `--end high` takes the other end for young trees in shade. Time and memory grow with the box: begin with ten kilometres or less.

With wold beside weald, `--coupled` lets the water answer to the trees, and `--store` may be an address on the web:

```sh
uv run --with matplotlib --with-editable ../wold python scripts/picture.py out/humber.png --store ../wold/out/humber --bbox 480000 418000 490000 428000 --coupled
```

## What not to read into it

- The climate of the named sites, and everywhere the wind, exposure and open grass round about, are guesses. They stand at the top of `scripts/picture.py`.
- It is one run of the dice. Change `--seed` to see how much is luck.
- Planted stands grow too fast when young: check 1.1 scores this, and fails.
- What a store lacks is set to a middling value, and the script says which.
