# Milestone: aloy-geometry 0.1

**Status:** Planned

Small geometric values and shapes to measure and query, with no
dependencies. [`docs/geometry.md`](../../docs/geometry.md) has the
reasoning and the conventions. It is built in three stages: values, then
flat shapes, then solids.

## Goals

| Id | Goal | Done when | Status |
| --- | --- | --- | --- |
| G1 | Vectors and rotations: `Vec2`, `Vec3`, `Rotation`, `Vec2Array`, `Vec3Array`, `RotationArray` | Single values run at least 2x faster than a pure-Python class, and every convention has a test | To do |
| G2 | `Transform2`, `Transform3`, `Segment2`, `Segment3` | Results agree with the matrix form, and points and directions each have a `to_parent` and a `to_child` form | To do |
| G3 | `Polyline2`, `Polyline3` and `Polygon` with holes, with `Box2` | Measures agree with Shapely's on a shared test corpus, at least 2x faster than pure Python | To do |
| G4 | `SpatialIndex` | Nearest and radius queries agree with a brute-force search and beat it by 2x at 10,000 points. The comparison with SciPy's `KDTree` is reported | To do |
| G5 | `Polyhedron`, with `Box3` | Volume, area and containment agree with trimesh's on a shared test corpus | To do |
| G6 | One-line hand-offs | A tested example converts to and from NumPy, Shapely, SciPy and trimesh | To do |
| G7 | An agent can use the package unaided | The `first-use-tester` agent passes every task in `tests/agent_tasks.md` on its first attempt | To do |
| G8 | Released | `aloy-geometry` 0.1.0 is on PyPI and in the `aloy` bundle | To do |

## Not in this milestone

- Combining shapes: union, intersection, difference and offsetting. Use
  Shapely.
- Mesh files, repair and mesh Booleans. Use trimesh.
- Circle, sphere, plane, triangle and ray types. They are candidates for a
  later stage, each on a concrete need.
- Exponential maps, twists and Jacobians for transforms. SciPy's
  `RigidTransform` has them.
- A public quaternion type and arithmetic on raw quaternions. `Rotation`
  gives its components through `to_xyzw()` and `to_wxyz()`.

## Outcome

_Not released yet._
