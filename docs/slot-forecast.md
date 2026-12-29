# Tree slots, building forecast for #57

On synthetic boxes ground, compare 50 years of all raw fields at fixed
3,072 slots with fitting and with pooled storms, seeds 1, 2 and 3.
Expect zero unequal entries in each pair. A wood using about 690 slots
should start at 768 and take about a quarter of the fixed step time
after compilation. Timing is descriptive on a shared CPU.

Keep fitting optional. Give tree draws a fixed class stride matching
the 3,072-slot reference. Expect old tree draws above class zero at
other widths to change. Keep draws for other processes and bins intact.

## How to run it

Pass `fit_slots=True` to `boxes` or the single-tree configuration.
The configured `slots` remains the ceiling. Each run starts small enough
to save work while keeping every occupied slot at its original index.
A full stand in any year makes the runner repeat that chunk at double
width, up to the ceiling. Only the accepted attempt reaches the ground
and checkpoints. Returned states have the configured width. Bins and
merged cohorts keep their usual sizes.

Each new width costs a compilation. Leave fitting off for short runs
where this costs more than the steps it saves. Setting `live_pool`
separately limits storm work to occupied slots when they fit the pool.

## Result, building

The 50-year test in `tests/test_slots.py` found zero unequal raw
entries in each pair, including storms with `live_pool=0.5`. A second
test forced one member of a batch to fill one stand in the middle
year. The whole chunk ran at 192, 384 and finally 768 slots.

For timing, repeat the two synthetic stands eight times with
`wood(True, patches=8)`. Start each pair with 692 and 50 trees at
12 m. Time one 50-year `_run_chunk` with forcing ready, blocking on
the result. Warm each width with seed 0. Run fixed then fitted for
each seed. All raw fields matched here too.

| Seed | 3,072 slots, ms/year | 768 slots, ms/year | Saved, ms/year |
| --- | ---: | ---: | ---: |
| 1 | 11.09 | 3.02 | 8.07 |
| 2 | 10.16 | 2.87 | 7.28 |
| 3 | 10.23 | 3.23 | 7.01 |

These are 64-bit CPU times with other tests stopped. With tests
running alongside, the savings were 12.68, 12.23 and 13.50 ms/year.
Neither measures compilation, state resizing or ground exchange.

The new tree keys reproduce the former 3,072-slot stream. At other
widths, previous runs can differ for classes after the first even
with fitting off. Above 3,072 the extra slots also have new keys.
