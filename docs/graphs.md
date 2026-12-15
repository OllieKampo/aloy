# aloy-graphs: design

The agreed design of `aloy-graphs`, with the reasoning behind it. It is the reference for building the package. [`design.md`](design.md) holds the rules every package shares.

`aloy-graphs` finds paths and answers questions about structure: what is reachable, the shortest way there, what is connected to what, whether there is a cycle, a valid order, and a cheapest tree. It works on grids, on graphs that are never built, and on stored graphs whose nodes are your own values.

## What it holds

| Name | What it is |
| --- | --- |
| `GridGraph` | A 2D grid with blocked cells and a cost per cell, searched entirely in Rust |
| `shortest_path` | A search over an implicit graph, whose neighbours come from a function |
| `Graph`, `DiGraph` | Stored graphs, undirected and directed, with any hashable value as a node |
| `SearchResult` | What a search returns: whether a path was found, the path, its cost, and how many states were expanded |

## In use

```python
from aloy.graphs import GridGraph

grid = GridGraph(width=200, height=120, diagonal=True)
grid.block_many(wall_cells)                        # cells that cannot be entered
grid.set_cost((10, 4), 5.0)                        # mud: costs more to enter

result = grid.shortest_path((0, 0), (199, 119))
result.path, result.cost, result.expanded

field = grid.distances_from((199, 119))            # cost to the goal from every cell
```

```python
from aloy.graphs import shortest_path

def moves(state):                                  # yields (next_state, step_cost)
    ...

result = shortest_path(start, goal, neighbours=moves, heuristic=tiles_out_of_place,
                       max_expanded=1_000_000)
result.found, result.path, result.cost, result.expanded
```

```python
from aloy.graphs import DiGraph, Graph

tasks = DiGraph()
tasks.add_edge_many([("compile", "link"), ("link", "test"), ("lint", "test")])
tasks.topological_order()                          # ["compile", "lint", "link", "test"]
tasks.find_cycle()                                 # None

roads = Graph()
roads.add_edge("a", "b", weight=4.0)
roads.shortest_path("a", "z")
roads.components()
```

## Where Rust helps

| Kind of graph | Where the time goes | What Rust gains | Maintained rivals |
| --- | --- | --- | --- |
| Grid | Entirely inside the library | A great deal | [pyastar2d](https://pypi.org/project/pyastar2d/1.0.2/), a C++ core for 2D grids that needs NumPy |
| Stored graph | Entirely inside the library | Speed over NetworkX, parity with rustworkx at best | [rustworkx](https://github.com/Qiskit/rustworkx), and NetworkX itself |
| Implicit | Mostly in the caller's own Python functions | Only the bookkeeping around them | [astar](https://pypi.org/project/astar), in pure Python |

`GridGraph` is the centrepiece, because it is the one place this package can be the best choice with no dependencies. Implicit search earns its place on correctness and convenience, not speed: under the usual rule it is written in plain Python inside the package unless Rust doubles its speed.

## What a stored graph answers

| Call | Returns |
| --- | --- |
| `shortest_path(start, goal)` | A `SearchResult` |
| `distances_from(start)` | The cost to every node that can be reached |
| `components()` | A list of sets, for an undirected graph |
| `strong_components()`, `weak_components()` | The same, for a directed graph |
| `topological_order()` | A list of nodes. A cyclic graph raises `graphlib.CycleError` with the cycle attached |
| `find_cycle()` | The nodes of one cycle, or `None` |
| `minimum_spanning_tree()` | A list of `(u, v, weight)` edges, which is a spanning forest when the graph is disconnected |
| `to_networkx()`, `from_networkx()` | The same graph in NetworkX, and back |

## Why it is designed this way

- **Paths and structure are in, and analytics are out.** Reachability, shortest paths, components, cycles, ordering and spanning trees are what someone holding a graph expects it to answer. Centrality, flows, matching, colouring, communities and isomorphism belong to NetworkX and rustworkx, and one line converts.
- **The structure calls are here for completeness.** They are small, they would be missed, and nobody should have to convert a graph to ask whether it has a cycle. They are not claimed to beat rustworkx.
- **One `shortest_path` for implicit graphs.** With a heuristic it runs A*, and without one it runs Dijkstra's algorithm. The docstring names both, so either search term finds it.
- **A failed search is a result, not an exception.** `found` is false, and `expanded` says how much work was done. A search has several answers at once, which is why this package has a result type where geometry has none.
- **Neighbour functions yield `(state, cost)` pairs,** and a state is any hashable value.
- **Searches are bounded and repeatable.** `max_expanded` stops a search that is running away, and equal costs are broken first in, first out, so the same search gives the same path on every run.
- **A grid cannot be searched wrongly.** Cells are `(x, y)` integer pairs. Moves go in four or eight directions and never cut a corner between two blocked cells. The heuristic is chosen to suit the grid, so the caller cannot pick an inadmissible one.
- **`distances_from` serves many agents with one search.** It gives the cost to a goal from every cell, so any number of agents read their next step from the same field.
- **Nodes are your own values.** A stored graph takes any hashable value as a node, as NetworkX does. rustworkx identifies nodes by integer index, which adds a lookup table to everyday code.
- **Edges add their nodes.** `add_edge` adds either end that is new, as `DisjointSet.merge` does. A read, such as `shortest_path`, raises `KeyError` for a node that is not in the graph.
- **Answers come in a fixed order.** Results follow the order in which nodes were added, so the same graph always gives the same answer.
- **Errors are the standard library's.** `topological_order` raises `graphlib.CycleError`, so handlers written for `graphlib` already work.

The rivals were checked on 13 December 2026. rustworkx is maintained, with 0.18.1 released on 30 July 2026. [rustnx](https://pypi.org/project/rustnx/), a Rust backend that plugs into NetworkX, is an alpha at 0.1.0a3 from 3 October 2026 and already ships free-threaded wheels, which shows where stored-graph speed is heading.
