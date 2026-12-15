# aloy-geometry

Vectors, rotations and shapes to measure and query, with Rust cores.

> **Status: skeleton.** No public API yet. Vectors, rotations, transforms,
> segments, polylines, `Polygon`, `Polyhedron` and a spatial index are
> planned for 0.1.

## Use it when

- You need a vector, a rotation or a rigid transform as a small,
  immutable value, with one documented convention.
- You want to measure or query a path, polygon or polyhedron: length,
  area, volume, centroid, bounds, containment, nearest points.
- You want that with no dependencies, on free-threaded Python too.

## Not when

- Shapes must be combined (union, intersection, difference) or buffered:
  use Shapely. A `Polygon` converts to it in one call.
- You need mesh files, repair or mesh Booleans: use trimesh.
- You need general array maths: use NumPy. Every aloy shape exposes its
  buffer, so NumPy views it without copying.

## Install

```sh
pip install aloy-geometry
```

Python 3.12 or later, including free-threaded builds. No dependencies.

## Example

```python
import aloy.geometry

print(aloy.geometry.__version__)
```

[Why it is designed this way](../../docs/geometry.md), and how it works
with NumPy, Shapely, SciPy and trimesh. Every public name is listed in
[`API.txt`](API.txt). Changes are in the [changelog](CHANGELOG.md).
