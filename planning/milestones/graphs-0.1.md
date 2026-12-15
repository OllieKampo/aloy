# Milestone: aloy-graphs 0.1

**Status:** Planned

Shortest paths and structure, on grids, on graphs that are never built
and on stored graphs. [`docs/graphs.md`](../../docs/graphs.md) has the
calls and the reasoning. `GridGraph` is the centrepiece, because a grid
search runs wholly in Rust.

## Goals

| Id | Goal | Done when | Status |
| --- | --- | --- | --- |
| G1 | `GridGraph` with `shortest_path` | Paths agree with a reference search, corners are never cut, and it runs at least 2x faster than NetworkX on the same grid. The comparison with pyastar2d is reported | To do |
| G2 | `GridGraph.distances_from` | One call gives the cost to a goal from every cell, checked against per-cell searches | To do |
| G3 | `shortest_path` over an implicit graph, with `SearchResult` | Results agree with a reference search, `max_expanded` stops a runaway search, and ties break the same way every run. It is written in Rust only if that doubles its speed | To do |
| G4 | `Graph` and `DiGraph` with shortest paths | Any hashable value is a node, edges add their nodes, and shortest paths run at least 2x faster than NetworkX. The comparison with rustworkx is reported | To do |
| G5 | The structure calls | Components, cycle finding, topological order and minimum spanning tree agree with NetworkX on random graphs | To do |
| G6 | Conversion to and from NetworkX | A graph survives the round trip unchanged | To do |
| G7 | An agent can use the package unaided | The `first-use-tester` agent passes every task in `tests/agent_tasks.md` on its first attempt | To do |
| G8 | Released | `aloy-graphs` 0.1.0 is on PyPI and in the `aloy` bundle | To do |

## Not in this milestone

- Centrality, flows, matching, colouring, communities and isomorphism.
  NetworkX and rustworkx do these, and one call converts.
- Grids in three dimensions and hexagonal grids.

## Outcome

_Not released yet._
