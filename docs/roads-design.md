# Road design notes

Why the roads are drawn the way they are, what was tried, and what to change
if the map gets messy again. The README says what the code does; this says why.
Numbers are from the posters of December 2026: 49 packages on the main map,
52 on HPC4EI.

## The problem

A dependency graph drawn as a map fails in one of three ways.

- **One line per dependency** is honest but a tangle. After removing implied
  dependencies the main map still has 68 roads, 38 of them between regions.
- **A shared network laid out first** (a spanning tree per region, one
  highway per pair of neighbouring regions, every dependency routed over it)
  has no crossings but lies: the map showed MadNLP reaching MadIPM by way of
  Argos. Rejected.
- **Merge trees and crossroads** (the second version: roads to one town join
  like tributaries, a signposted crossroads where a group of towns needs the
  same few towns) kept the promise but looked laid, not grown: a third of the
  road length ran beside another road, half of it ruler-straight, and the
  longest road crossed half the poster. Roads from one town could never share,
  so ExaModelsPower sent a road and a footpath side by side for 590 mm.

The third version, described here, came out of the review "Road design
strategy: an organically grown network" (December 2026).

## The contract

> You can travel from town A to town B along the roads, always onward and
> never doubling back at a junction, exactly when A depends on B.

A route that uses a footpath anywhere promises only an optional dependency.
"Depends" is transitive: reaching C from A by way of B is correct when A needs
B and B needs C.

## The sharing rule

> A stretch of road may carry several dependencies when every town that can
> reach the stretch depends on every town the stretch leads to.

Merge trees (several towns behind, one ahead) and crossroads (several behind,
several ahead) are cases of it. Three shapes are new:

- **Stem.** A town's roads to several places leave as one road and fork later.
- **Spur.** An optional dependency rides a road and leaves it as a footpath
  for the last leg.
- **Trunk.** A group of towns sharing a group of dependencies join, run
  together and part again.

A fork in open country gets a signpost; a join gets none. By a town the town
itself is the junction, so no signpost is drawn within about 30 mm of one.

**How the rule is kept.** Pairwise checks are not enough: if A shares with B
and B later shares with C, A's traffic may reach C's destination. So the
network keeps, for every node, the set of towns that can reach it and the set
it leads to (over any road, and over roads alone), as bit masks. A traveller
may join a node only if its own town depends on everything the node leads to
and everything that reaches the node depends on its destination. That check
cannot see a chain that only closes further on, so after every traveller is
laid the whole network is walked; if some town now reaches something it does
not need, the traveller is laid again without the junctions it used (after
three tries, without any). Because the network only ever changes by one valid
traveller at a time, it stays valid.

**The check.** `Network.check` walks the drawn network from every town and
compares what it reaches with the dependency data, by road and by any way. A
false or a missing route raises, and the render stops. The first network
(rejected for routes through unrelated towns) had no such check.

## Roads are grown, not laid

Every dependency is a traveller, routed with A* on a 2.5 mm grid, four times
over in a fixed order; each time its track is pulled up and laid again, now
that the others are known. Trunks form where the traffic wants to go, not
where the first road happened to lie.

- **A track it may share** costs `MERGE` (0.6) of the land, so a side road
  joins at about 50 degrees, early, instead of sliding in at a tangent.
- **A track it may not share** is dear to walk beside. The cost per mm is the
  structure tensor of nearby tracks seen along the direction of the move:
  `APART` = 2.2 per mm when exactly parallel on top of it, falling off as a
  Gaussian of 16 mm (about 40 mm of reach), and zero when crossing squarely.
  Each cell touching such a track costs `CROSS` (20 mm), so a crossing is
  cheap only when square and short.
- **A track it may share but does not join** costs `BESIDE` (1.2 per mm,
  9 mm): join it or keep clear; do not run beside it.
- **Doors.** Within `DOOR` (18 mm, more for big icons) of its own towns a
  traveller is free of all that: all roads of a town meet at its door. No
  junction may lie closer than that to any town, so a junction never reads as
  a road through a town. Its own icon costs three times the land and its own
  label four, so roads come to the door, not over the roof.

The drawn line is the walked track, smoothed with a Gaussian of 6 mm (the
ends held), not pulled taut. If smoothing cuts into a town it is redone at
half and a quarter of that.

## Land that explains the roads

`render.relief` makes the land after the layout, around the straight-line
skeleton of the roads:

- hills at 70 to 130 mm in each region's character (ranges in the Misty
  Iterates, volcanic hills in the Forges, downs and dunes in the Barrow-fields,
  woods in the Wilds);
- the land kept low within about 10 to 55 mm of the skeleton, so roads have
  valleys, and the hills fill the open fields;
- a ridge on the line halfway between two skeleton roads that may not share;
- up to three rivers, from the highest ground well inland, down the dales to
  the sea or into another river.

Roads pay `RELIEF_COST` for hills (1.6 per mm at height 1), woods (0.25) and
river cells (6, so they cross rivers squarely). Mountains, hills, dunes and
trees are drawn from the same height and woods fields, so a road visibly goes
around a hill.

## Layout

Town positions decide most of what the router can do, so they are searched
for. Routing is too slow to sit inside the search, so layouts are scored on
straight lines between towns and only the twelve finalists are routed.

- **Which region takes which slot** is searched over all 720 assignments,
  annealed side by side in one numpy batch and thinned in rounds.
- **Footprints grow** from 30% to full size; **swap moves** exchange two towns
  of a region.
- **Costs** (`crossings.COST`): a crossing costs 2; length costs 0.003 per mm
  and more than proportionally (`LONG` = 600 mm doubles it); two straight
  roads that may not share pay 0.005 per mm they run within `NEAR` (40 mm)
  and parallel; two that may share earn 0.002 per mm, which pulls them into a
  trunk. A crossing between two roads that may share counts 0.15, since the
  routed roads join and part there instead.
- **Crossroads stand in for trunks during the search.** When several towns
  need the same two or three towns, the search draws them through one
  crossroads (|S| + |D| straight lines instead of |S| x |D|). The router
  ignores the crossroads and grows the trunk itself; without the stand-in the
  K(7,2) block of towns that need MadNLP and CuMadNLP drew a dense mesh of
  crossing straight lines and the search optimised the wrong thing.
- **Finalists are judged on the routed result** by every measure: bridges,
  footpath crossings, roads through towns, region or subregion names written
  over a town, side-by-side running within 14 and 32 mm, ruler-straight length
  and the longest single road.
- **Subregions** must sit off the middle of their region with no other town
  of the region beyond them, or the ruins marsh ends up an enclave.

## Measures

`tools/metrics.py` prints these on every render. A road counts as side by
side where another runs within the distance, heading within 20 degrees, for
20 mm or more; stretches meeting at a common end, a town's door or a junction
do not count there.

| Measure | Main, before | Main, now | HPC4EI, before | HPC4EI, now |
|---|---|---|---|---|
| Bridges | 6 | 4 | 10 | 8 |
| Side by side within 14 mm | 20% | 1% | 21% | 6% |
| Side by side within 32 mm | 43% | 28% | 37% | 28% |
| Ruler-straight (bend radius over 300 mm) | 47% | 17% | 44% | 18% |
| Median detour over the straight line | 6% | 25% | 12% | 27% |
| Longest stretch carrying one dependency | 568 mm | 315 mm | 522 mm | 556 mm |
| False or missing routes | not checked | 0 | not checked | 0 |

"Before" is the second version, re-measured with the same code.

What did not reach the review's targets, and why:

- **Median detour** (25% and 27%) is above the 8 to 15% target. Sharing is the cause, not
  the land: on flat land with no spacing it is still 22%, because a traveller
  takes up to 1/`MERGE` longer to ride a trunk. That is the price of shared
  roads; raise `MERGE` toward 0.75 to trade trunks for directness.
- **Within 32 mm** stays near 28% (target under 10%). About half of it is roads
  that may share but run 15 to 30 mm apart without joining; the rest is
  unrelated roads squeezed between towns that stand close together.
- **HPC4EI** keeps more bridges and more side-by-side running than the main map: ShiftedKKT sits in linear
  algebra and its one user in the Frontier, and the two private process models
  add six roads into the busiest towns.

## Tried and dropped

- **Parallel tempering** over the finalists: no gain over plain annealing with
  swap moves.
- **Starting the HPC4EI map from the main map's layout**: 21 bridges against
  10 from a cold start.
- **Making roads swing wide of their own town's label**: no gain.
- **Counting a footpath crossing like a road crossing**: footpaths weigh half
  in the search and get no bridge.
- **The review's full layout prices** (length 0.016 per mm, so a crossing is
  worth 125 mm of road; side by side 0.02 per mm): straight-line crossings
  went from 6 to 15 up to 30 to 60 and the routed maps had 14 to 23 bridges,
  without less side-by-side running than the moderate prices. The router does
  most of the spacing; the layout only has to not fight it.
- **Dropping crossroads from the search** (see Layout): 11 to 28 bridges.
- **A narrow door (18 mm) for every town**: roads into MadNLP crossed each
  other just outside its big icon, and those counted as bridges.
- **Stronger spacing** (`APART` 2.2/16 against 1.6/13) costs a few bridges and
  buys a few points of side-by-side running; weaker spacing the reverse. On
  flat land with no spacing at all, side by side within 14 mm goes back to
  17%: spacing is what removes the twin roads.

## Knobs

| Where | Name | What it does |
|---|---|---|
| `tools/roads.py` | `MERGE` | Cost factor on a track the traveller may share. Lower makes more and longer trunks and longer detours. |
| | `CROSS` | Cost of each cell touching a track it may not share. Higher means fewer bridges, more side-by-side running. |
| | `APART` | Strength and reach of the push away from tracks it may not share, when parallel. |
| | `BESIDE` | The same for tracks it may share but does not join. |
| | `DOOR` | Radius around a town where its roads meet freely and no junction may be. |
| | `SMOOTH` | How much the walked track is smoothed when drawn. |
| | `WALL` | Cost of entering a town the road does not serve. |
| `tools/render.py` | `RELIEF`, `RELIEF_COST` | Hill height, woods and hill size per terrain; what a road pays for hills, woods and rivers. |
| `tools/crossings.py` | `COST`, `LONG`, `NEAR` | Weights of the layout cost. |
| | `SWAP` | Share of moves that swap two towns. |
| `tools/render.py` | `PICK` | Extra weight on crossings when choosing which layouts to route. |
| `ecosystem.yaml` | `layout_seed` | Re-rolls the search. Bridges move by several with it: HPC4EI had 16 with seed 1 and uses 3. |

## If it gets messy again

The render prints bridges, footpath crossings, roads through a town they do
not serve (must be 0), forks and the measures above; `ROADS_DEBUG=1` lists
every crossing with the dependencies on each side. A road with many crossings
is usually one long dependency across the map: look for a town whose
dependencies all lie in another region (it probably belongs there). A render
that stops on the contract check is a bug in the sharing rule, not in the data.
A layout takes about 6 minutes and each finalist about 40 seconds to route;
`--layout build/layout.json` re-routes a saved layout without the search.
