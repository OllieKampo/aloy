# aloy-geometry: design

The agreed design of `aloy-geometry`, with the reasoning behind it. It is the reference for building the package. [`design.md`](design.md) holds the rules every package shares.

`aloy-geometry` holds small geometric values and shapes that are cheap to store, fast to query and safe to share between threads. It measures and queries shapes. It does not combine them, and it hands over to the established libraries in one line when a job needs more.

## What it holds

| Type | Stores | Answers |
| --- | --- | --- |
| `Vec2`, `Vec3` | Two or three 64-bit floats | Arithmetic, dot and cross products, length, angle, interpolation |
| `Rotation` | A rotation in 3D, held as a quaternion that is always unit length | Compose, invert, rotate a vector, slerp; to and from axis-angle, Euler angles, matrices and quaternion components |
| `Transform2`, `Transform3` | A rotation and a translation: a rigid transform, which also describes a pose. In 2D the rotation is a plain angle in radians | Compose, invert, take a point or a direction to the parent frame or to the child frame, interpolate; to and from a matrix, and a rotation with a translation |
| `Segment2`, `Segment3` | Two end points | Length, midpoint, the point a fraction along, closest point and distance to a point, intersection with another segment (closest approach in 3D) |
| `Vec2Array`, `Vec3Array`, `RotationArray` | Many values in one buffer | The same operations over the whole batch |
| `Polyline2`, `Polyline3` | One flat buffer of points in order: an open path | Length, bounds, the point a distance along, even resampling, closest point and how far along it lies, simplification |
| `Polygon` | One flat buffer of `x, y` pairs, with ring offsets for holes | Area, perimeter, centroid, bounds, orientation, convexity, point containment, distance to a point, convex hull, triangulation |
| `Polyhedron` | Vertices, and triangles as 32-bit index triples | Volume, surface area, centroid, bounds, closedness, convexity, point containment, face normals |
| `SpatialIndex` | Points in 2D or 3D, arranged for fast search | The nearest points to a position, and every point within a radius or a box |
| `Box2`, `Box3` | Axis-aligned bounds | Containment and overlap tests |

Point tests have a batch form, `contains_many`. `transformed(transform)` returns a new shape placed by a `Transform2` or `Transform3`, and `scaled(factor)` returns one resized. A polygon's boundary reads as a closed `Polyline2`.

## In use

Four short programs show the types at work: placing what a camera sees, testing a zone with a hole, measuring progress along a route, and finding what is nearby.

```python
from math import radians
from aloy.geometry import Rotation, Transform3, Vec3

world_to_body = Transform3(Rotation.from_yaw_pitch_roll(radians(90), 0.0, 0.0), Vec3(2.0, 1.0, 0.0))
body_to_camera = Transform3(Rotation.from_axis_angle(Vec3(0, 1, 0), radians(15)), Vec3(0.3, 0.0, 0.5))

world_to_camera = world_to_body * body_to_camera               # a route, read left to right

target = world_to_camera.to_parent(Vec3(0.0, 0.0, 4.0))        # a camera point, in world coordinates
seen = world_to_camera.to_child(landmark)                      # a world point, in camera coordinates
facing = world_to_camera.direction_to_parent(Vec3(0, 0, 1))    # a direction: rotated, never moved
camera_to_world = world_to_camera.inverse()
```

```python
from aloy.geometry import Polygon, Transform2, Vec2

zone = Polygon([(0, 0), (10, 0), (10, 8), (0, 8)],
               holes=[[(4, 3), (6, 3), (6, 5), (4, 5)]])

zone.area                               # 76.0
zone.contains(Vec2(5, 4))               # False: inside the hole
zone.distance(Vec2(12, 4))              # 2.0
zone.contains_many(points)              # one answer per point, in one call
placed = zone.transformed(Transform2(radians(30), Vec2(100, 50)))
```

```python
from aloy.geometry import Polyline2

route = Polyline2(waypoints)
route.length
route.point_at(12.5)                    # the point 12.5 along the route
route.distance_along(robot_position)    # how far along the nearest point lies
route.distance(robot_position)          # how far off the route the robot is
dense = route.resampled(spacing=0.5)
light = route.simplified(tolerance=0.05)
```

```python
from aloy.geometry import SpatialIndex

stations = SpatialIndex(station_positions)
nearest = stations.nearest(robot_position, k=3)     # positions in the original list
in_range = stations.within(robot_position, radius=50.0)
names = [station_names[i] for i in nearest]
```

## Stages

The package is built in four stages, and the first three make up the 0.1 release.

| Stage | Adds | Standing |
| --- | --- | --- |
| 1 | `Vec2`, `Vec3`, `Rotation`, `Transform2`, `Transform3`, `Segment2`, `Segment3`, `Vec2Array`, `Vec3Array`, `RotationArray` | Planned for 0.1 |
| 2 | `Polyline2`, `Polyline3`, `Polygon`, `Box2`, `SpatialIndex` | Planned for 0.1 |
| 3 | `Polyhedron`, `Box3` | Planned for 0.1 |
| 4 | Circle, sphere, plane, triangle and ray types, with the same kind of measures and point, distance and intersection queries | Candidates only. Each joins when a user brings a concrete need and it passes its benchmark |

Stage 4 would complete the set of basic shapes within this scope. It would also take the package from 17 public types to about 24, close to the cap of about 25, so nothing beyond it is planned.

## Why it is designed this way

- **It fills a gap; it does not rival anything.** Python has no built-in vector, rotation or polygon type. NumPy does array maths well, but a three-element array is slow to create and carries no meaning. The specialist libraries are excellent and bring their own weight: a C or C++ engine, a NumPy requirement, or a field's vocabulary. `aloy-geometry` is the light end: no dependencies and plain Python names.
- **It measures and queries, and stops there.** Combining shapes (union, intersection, difference, offsetting) is where geometry gets hard, because results can split into pieces, grow holes or collapse into slivers. [Shapely](https://pypi.org/project/shapely/) does that on GEOS, an engine hardened by decades of GIS use. Aloy leaves that work to it on purpose, which keeps this package small and its answers predictable.
- **Shapes are flat buffers.** A polygon vertex costs 16 bytes, against roughly 110 in a Python list of tuples, and a polyhedron stores each shared vertex once. Every query is one loop over contiguous memory in Rust.
- **Everything is immutable.** Values and shapes need no locks on free-threaded Python, they hash and so work as dictionary keys, and derived answers such as bounds and area are computed once and kept.
- **One convention, hard to get wrong.** Hamilton quaternions, right-handed axes, active rotations, radians, and counter-clockwise outer rings. A rotation is built by a named constructor, never from four numbers by position, because libraries disagree on component order: [SciPy reads scalar-last by default](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.from_quat.html), and many others read scalar-first.
- **Transforms are rigid, and named plainly.** `Transform2` and `Transform3` hold a rotation and a translation and nothing else. With no scale or shear, the inverse is exact and composing two always gives another. They are named for what they do, not as SE(2) and SE(3). The Lie-group tools (exponential and log maps, twists, adjoints, Jacobians) stay out; [SciPy's `RigidTransform`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.RigidTransform.html) and the robotics libraries provide them.
- **The usual transform mistakes are designed out.** A transform named `a_to_b` is the step from frame A, its parent, to frame B, its child. Chains read left to right, as in `world_to_camera = world_to_body * body_to_camera`, because `a * b` applies `b` first and then `a`, the same order as SciPy and matrix multiplication. Applying a transform to a point is where people go wrong, so each direction has its own name: `to_child` takes a point given in the parent frame and gives it in the child frame, and `to_parent` goes the other way. A direction is rotated but never moved, so it has its own pair, `direction_to_child` and `direction_to_parent`.
- **A segment, not a line.** The two-point type is `Segment2` or `Segment3`, because "line" can mean an infinite line, a ray or a finite piece, and a reader should never have to guess. Infinite lines and rays are left out.
- **Paths work in 3D.** Shapely is planar, so it has no true 3D path length or closest point. `Polyline3` answers both, and `Polyline2` shares `Polygon`'s storage and its route to Shapely.
- **New types meet a bar.** A type joins when everything else builds on it, or when it is a container with queries people routinely write by hand. Circles, spheres, planes, triangles and rays are the candidates for a fourth stage, and each still has to meet this bar and its benchmark before it joins.
- **Decided once, up front.** Polygons support holes from the first release, since area and containment are wrong without them. Polyhedra store triangles only, and split polygonal faces as they come in, so storage is uniform and every query stays simple.
- **A rotation, not a quaternion.** `Rotation` is stored as a quaternion, but there is no public quaternion type. A rotation is always unit length, so it can never scale what it rotates. The quaternions q and −q are one rotation, and `Rotation` compares and hashes them as equal. Arithmetic on raw quaternions is specialist work and is left out, and `to_xyzw()` and `to_wxyz()` give the components to code that needs them.
- **No gimbal lock, and safe to accumulate.** Composing, inverting and interpolating never pass through Euler angles, so they cannot lock. Each product is corrected back to unit length, so a rotation built from a million steps is still a valid rotation. Only reading out yaw, pitch and roll at a pitch of exactly 90° is ambiguous, and there roll is reported as zero.
- **Euler angles come two ways.** `from_yaw_pitch_roll` has one stated meaning and no letters to get wrong. `from_euler("zyx", ...)` follows SciPy's rule exactly, including its distinction between lower and upper case, so the two libraries agree.
- **Measures are properties, and queries are methods.** `area`, `length` and `bounds` are computed once and kept. Anything that takes an argument is a method and returns a plain value: `closest_point`, `distance` and `distance_along` are separate calls, so there are no result objects to learn.
- **Batch answers are `array.array`.** Many numbers come back in the standard library's own array type, which NumPy wraps without copying. Many points come back as a `Vec2Array` or `Vec3Array`.
- **A point on the boundary is inside.** `contains` is true for a point on an edge or a vertex, of the outer ring or of a hole.
- **`==` is exact, and `is_close` compares loosely.** Exact equality is what lets values work as dictionary keys. `is_close(other, tolerance)` is for the results of arithmetic.
- **Shapes are built from any sequence of pairs or any buffer,** a NumPy array included.
- **`SpatialIndex` answers with positions in the original list.** The caller maps them to their own objects. The index is built once and not changed.

## Working with other libraries

Start in aloy for the everyday case, and move to a specialist in one line when the job outgrows it.

| Library | Reach for it when | How `aloy-geometry` connects |
| --- | --- | --- |
| NumPy | You need general array maths | Every array and shape exposes its buffer, so `np.asarray(shape.vertices)` is a view with no copy. Constructors accept any buffer, and a transform converts to and from a 4x4 or 3x3 matrix. NumPy is never required |
| [Shapely](https://pypi.org/project/shapely/) | Shapes must be combined, buffered or handled as GIS data | `Polygon` and `Polyline2` implement `__geo_interface__`, so `shapely.geometry.shape(polygon)` converts either one, to a Shapely `Polygon` or `LineString`, and both convert back the same way |
| SciPy | You need its spatial algorithms, batch rotations or Lie-group tools | `to_xyzw()` and `from_xyzw()` match the component order of SciPy's `Rotation`. A `Transform3` passes to [`RigidTransform`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.RigidTransform.html) as a matrix or as a rotation with a translation, and composes in the same order |
| [trimesh](https://pypi.org/project/trimesh/) and Manifold3D | You need mesh files, repair or mesh Booleans | `Polyhedron` keeps vertices and faces in the layout `trimesh.Trimesh(vertices=..., faces=...)` takes, and a `Transform3` gives the 4x4 matrix trimesh applies to a mesh |
| [PyGLM](https://pypi.org/project/PyGLM) | You are feeding a graphics pipeline | Buffers pass both ways |

The benchmark that admits each piece uses these libraries as its reference: single values must run 2x faster than a pure-Python class, and polygon measures must agree with Shapely's on a shared test corpus.

`SpatialIndex` is the one type here with a dominant rival, SciPy's `KDTree`, which is maintained and fast. Its case is that it needs neither SciPy nor NumPy and works directly with aloy's own types. The comparison with `KDTree` is reported whatever it shows, and the type is the first in this package to be cut if it cannot justify itself.
