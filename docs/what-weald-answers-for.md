# What weald answers for

weald is a forest gap model. Its cards (`weald cards`, checks/cards.yaml) score only what trees alone decide.

## Weald alone

| Question | Card | Data |
|---|---|---|
| Growth of closed stands: top height and mean diameter by age | 1.1, 1.2 | FC Booklet 34 (Hamilton & Christie 1971) |
| Self-thinning: stems falling as stands grow | 1.2 (stems), 2.1 | Booklet 34; Hülsmann et al. 2018 reserves |
| Reserve stands: stems, quadratic mean diameter, share of small stems | 2.1-2.3 | Hülsmann et al. 2018, 54 Swiss and German reserves |
| Deaths in unmanaged stands | 2.x (planned), the mortality rates | Hülsmann et al. 2018 |
| Unmanaged basal area over fifty years | 3.1 | UKCEH Scots pine woods, 1971 and 2018-22 |
| Storm falls | 4.5b | FC Bulletins 45, 87; Booklet 34 |
| Sorting by drought and wet ground | parked: no card yet | |

## Only with wold, wights and fire

These are run and shown each time, never tuned to, and never a mark for weald alone. Each needs climate, ground, browsing or burning from another package:

- hazel in Breckland in the early Holocene;
- oak in grazed woods;
- pine under deer;
- tree shares at 6,000 BP;
- pollen against the joined run (palimpsest holds the reader and the cards);
- Mesolithic fire and grazing: not weald's to answer alone.

## How the cards are kept

- Runner and provenance walk are wold's, copied byte for byte (`tests/test_provenance.py` holds the checksums).
- Places are dealt 45/45/10 build, test and sealed. Anything looked at before the cards counts as build.
- A check whose data also set a number in weald says so in its `expected`.
