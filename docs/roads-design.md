# Road design notes

Why the roads are drawn the way they are, what was tried, and what to change
if the map gets messy again. The README says what the code does; this says why.
Numbers are from the main map of December 2026: 49 packages.

## The problem

A dependency graph drawn as a map fails in one of two ways.

- **One line per dependency** is honest but a tangle. After removing implied
  dependencies the main map still has 68 roads, 38 of them between regions,
  and a layout tuned for it drew about 60 crossings.
- **A shared network** (the first version: a spanning tree per region, one
  highway per pair of neighbouring regions, every dependency routed over it)
  has no crossings but lies. A route passes through towns that have nothing
  to do with it, so the map showed MadNLP reaching MadIPM by way of Argos. A
  reader cannot tell a real dependency from a shared stretch of road.

## The contract

> You can travel from town A to town B along the roads, always onward and
> never doubling back at a junction, exactly when A depends on B.

Everything else follows from keeping that sentence true while drawing as few
lines as possible. "Depends" is transitive: reaching C from A by way of B is
correct when A needs B and B needs C.

## How each rule serves it

**Transitive reduction, weak-aware.** A dependency that a longer route already
implies gets no road. A hard dependency may only be dropped for a route made
of hard ones, or the map would show a hard dependency as optional. An optional
one may be dropped for any route.

**Merge trees.** Sharing road is what makes a map legible, and it is safe in
exactly one direction: roads to the *same destination* may join, since
everyone on the shared stretch is going to that town. Roads from the same
source must not share, or the fork would let traffic from elsewhere turn off
toward something it does not depend on. So every destination owns a tree, and
junctions only merge. A road may not join on the first stretch out of a town
(22 mm, or 30% of the road), or the junction sits at that town's door and
reads as a road through it.

**Crossroads.** Merge trees cannot help when several towns S all depend on the
same few towns D: that is a complete bipartite block and draws as a mesh. A
crossroads replaces the |S| x |D| roads by |S| + |D|, and the contract holds
because every town of S really does depend on every town of D. A town only
joins if it reaches each of D directly or through hard dependencies. D is kept
to two or three towns that do not depend on each other. The main map has one:
seven packages that need both MadNLP and CuMadNLP.

**Banners for outside ecosystems.** Almost every town uses JuMP, the
JuliaSmoothOptimizers packages or JuliaGPU. As roads to harbors those were the
longest lines on the map and said the least. A banner on the town says the
same thing with no line. Mount Doom of Enzyme keeps its road because it is a
landmark on land with a single user.

**Bridges.** The graph is not planar, so zero crossings is not available:
bench, modeling, solvers, linear algebra and power all depend on each other
across regions, which is a K5 between regions. A crossing drawn as a bridge
says "these do not meet", which a plain crossing leaves open.

## Layout

Town positions decide the bridge count, so they are searched for. Routing is
too slow to sit inside the search, so layouts are scored on straight lines
between towns and only the finalists are routed.

- **Which region takes which slot** decides most crossings and no cheap proxy
  predicted it, so all 720 assignments are annealed side by side in one numpy
  batch and thinned in rounds.
- **Footprints grow.** Icons and labels fill nearly all of a region. Annealed
  at full size the towns jam before the roads untangle (45 to 60 crossings);
  starting at 30% and growing gave 11 to 18.
- **Swap moves.** In a full region a town cannot move because every spot is
  taken. Swapping two towns of a region is the move that untangles it.
- **A crossing costs 2.** At 1 the search traded crossings for tidiness and
  the routed maps had 7 to 15 bridges; at 2 they had 3 to 6.
- **The twelve best are routed.** Straight-line crossings predict bridges
  poorly, since the router bends roads around towns: the twelve finalists of
  one run had 6 to 15 straight-line crossings and came out at 6 to 13 bridges,
  in no matching order. So the choice is made on the routed result.
- **Subregions** must sit off the middle of their region with no other town
  of the region beyond them. Without that term the ruins marsh ends up as an
  enclave.

## Tried and dropped

- **Parallel tempering** over the finalists: no gain over plain annealing with
  swap moves.
- **Starting the HPC4EI map from the main map's layout**, to keep the same
  geography: 21 bridges against 10 from a cold start. ShiftedKKT sits in
  linear algebra and its one user in the Frontier, and the main map's
  arrangement has no good place for that road.
- **Making roads swing wide of their own town's label**: no gain. Bridges
  went up on two of four test layouts and down on one.
- **Counting a footpath crossing like a road crossing**: footpaths are thin
  and dotted, so they weigh half in the search and do not get a bridge.

## Knobs

| Where | Name | What it does |
|---|---|---|
| `tools/roads.py` | `MERGE` | Discount for running along a road to the same destination. Lower merges earlier and at a sharper angle. |
| | `CROSS` | Cost of touching a road to elsewhere. |
| | `KIN` | The same for a road sharing a town with this one. Keeps a town's own roads from crossing each other. |
| | `WALL` | Cost of entering a town the road does not serve. |
| `tools/crossings.py` | `COST` | Weights of the layout cost: crossings, length, forks, roads through towns, region and subregion shape, overlaps. |
| | `SWAP` | Share of moves that swap two towns. |
| `tools/render.py` | `PICK` | Extra weight on crossings when choosing which layouts to route. |
| `ecosystem.yaml` | `layout_seed` | Re-rolls the search. The bridge count moves by a few with it. |

## If it gets messy again

The render prints bridges, footpath crossings and roads through a town they
do not serve; the last must be 0. `ROADS_DEBUG=1` lists every crossing. When
bridges climb after the ecosystem changes, look first for a town whose
dependencies all lie in another region (it probably belongs there), then for
a new block of towns sharing dependencies that could take a crossroads.
