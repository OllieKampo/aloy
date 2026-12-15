# aloy-graphs

Shortest paths and structure, on grids, implicit graphs and stored graphs.

> **Status: skeleton.** No public API yet. `GridGraph`, `shortest_path`,
> `Graph` and `DiGraph` are planned for 0.1.

## Use it when

- You are finding paths on a grid, for one agent or for many at once.
- You are searching a graph too large to build, from a function that
  gives each state's neighbours.
- Your nodes are ordinary Python values (strings, tuples, your own
  classes) and you want shortest paths, components, a cycle, a
  topological order or a spanning tree without mapping them to integers.

## Not when

- You need centrality, flows, matching, colouring or community
  detection: use NetworkX. An aloy graph converts to it in one call.
- Your nodes are already integer indices and the graph is huge: use
  rustworkx.

## Install

```sh
pip install aloy-graphs
```

Python 3.12 or later, including free-threaded builds. No dependencies.

## Example

```python
import aloy.graphs

print(aloy.graphs.__version__)
```

[Why it is designed this way](../../docs/graphs.md). Every public name is
listed in [`API.txt`](API.txt). Changes are in the
[changelog](CHANGELOG.md).
