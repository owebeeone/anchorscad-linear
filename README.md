# anchorscad-linear

A linear algebra library designed specifically for 3D geometric transformations in AnchorSCAD. This library provides specialized matrix and vector operations optimized for working with OpenSCAD's multmatrix transform function.

## Key Features

- Specialized 4x4 matrix operations for 3D transformations (GMatrix)
- 3D/4D vector operations (GVector) 
- Rotation, translation, and scaling transformations
- Angle handling in degrees, radians, or sin/cos pairs
- Plane and line intersection calculations

## Core Classes

### GVector

A 3D vector class that internally uses homogeneous coordinates (4D with last element always 1).

```python
from anchorscad_lib.linear import GVector, X_AXIS, Y_AXIS, Z_AXIS

# Create vectors
v1 = GVector([1, 2, 3]) # Creates [1, 2, 3, 1]
v2 = GVector([1, 2, 3, 1]) # Same as above

# Vector operations
v3 = v1 + v2 # Addition
v4 = v1 - v2 # Subtraction
v5 = v1 *2 # Scalar multiplication
v6 = v1 / 2 # Scalar division

# Vector methods
length = v1.length() # Vector length
normalized = v1.N # Normalized vector
dot = v1.dot3D(v2) # Dot product
cross = v1.cross3D(v2) # Cross product
```

### GMatrix

A 4x4 matrix class specialized for 3D transformations. The last row is always maintained as [0, 0, 0, 1].

```python
from anchorscad_lib.linear import GMatrix, GVector
v1 = GVector([1, 2, 3])
# Create matrices
m1 = GMatrix([
    [1, 0, 0, 0], # 4x4 matrix
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1]])
# Matrix operations
m2 = m1 * m1 # Matrix multiplication
m3 = ~m1 # Matrix inverse (same as m1.I)
v2 = m1 * v1 # Transform vector
```

#### Reading matrix output

Printing a rigid transform or inspecting it inside an anchor shows a compact
equivalent expression. Multiplication applies the rightmost operation first.

```python
from anchorscad_lib.linear import rotX, rotY, rotZ, tranY, tranZ

print(tranY(5) * rotZ(30))          # tranY(5) * rotZ(30)
print(rotX(30) * tranZ(5) * rotY(25))  # rotX(30) * tranZ(5) * rotY(25)
```

Linear tries named rotation orders, axis-angle rotation and different translation
positions. It chooses a short expression whose reconstructed entries are within
an absolute tolerance of `1e-9`. This is a display approximation. The original
operation sequence may differ. Scale, shear, reflections and transforms without
a verified shorthand retain the full matrix display. Use `matrix.L` for the
full list or `matrix.A` for the NumPy array when storing numerical data.

### Angle

The `Angle` class and `angle` function are used to represent and manipulate angles in different units. This can be used to avoid transforming angles say from (sin, cos) to degrees and then back to (sin, cos) to use in a transformation matrix.

```python
from anchorscad_lib.linear import angle, GVector
v1 = GVector([1, 2, 3])

# Create angles
a1 = angle(45) # 45 degrees
a2 = angle(radians=3.14159) # π radians
a3 = angle(sinr_cosr=(0, 1)) # Using sin/cos pair

# Angle operations
a4 = a1 + a2 # Addition
a5 = a1 - a2 # Subtraction
a6 = -a1 # Negation

# Rotations
a7 = a1.rotX # Rotate around X axis (also rotY and rotZ)
a8 = a1.rotV(v1) # Rotate around vector v1

# Sweep
a9 = a1.sweepRadians(positive_dir=True, non_zero=True) # Sweep angle in the positive direction
a10 = a1.sweepRadians(positive_dir=False, non_zero=True) # Sweep angle in the negative direction
```
## Transformation Functions

### Basic Transformations

```python
from anchorscad_lib.linear import (
    translate, tranX, tranY, tranZ, scale, rotX, rotY, rotZ, rotV, rotVSinCos,
)
v1 = (1, 2, 3)
sinr, cosr = 1, 0
# Translation
t1 = translate([1, 2, 3]) # Translate by vector
t2 = tranX(5) # Translate along X axis
t3 = tranY(5) # Translate along Y axis
t4 = tranZ(5) # Translate along Z axis

# Scaling
s1 = scale([2, 2, 2]) # Scale by vector
s2 = scale(2) # Uniform scale

# Rotation
r1 = rotX(90) # Rotate 90° around X axis
r2 = rotY(45) # Rotate 45° around Y axis
r3 = rotZ(30) # Rotate 30° around Z axis
r4 = rotV(v1) # Rotate around vector v1
r5 = rotVSinCos(v1, sinr, cosr) # Rotate around vector v1 with sin/cos pair
```

### Advanced Transformations

```python
from anchorscad_lib.linear import X_AXIS, Z_AXIS, rot_to_V, rotAlign, mirror

flip = rot_to_V(X_AXIS, -X_AXIS)
assert (flip * X_AXIS).is_approx_equal(-X_AXIS)

# Preserve Z while rolling X into the plane with normal X.
roll = rotAlign(Z_AXIS, X_AXIS, X_AXIS)
assert (roll * Z_AXIS).is_approx_equal(Z_AXIS)
assert abs((roll * X_AXIS).x) < 1e-12

reflection = mirror(X_AXIS)
```

## Points, lines and planes as oriented frames

A single `GMatrix` can describe all three. Think of a small coordinate frame
attached to an anchor. Its origin locates the anchor and its axes give the
orientation of anything attached there. The function you call determines which
part of that frame it uses.

| Interpretation | Geometry in local coordinates | Geometry in world coordinates |
| --- | --- | --- |
| Oriented point | Origin `(0, 0, 0)` | `frame.get_translation()` gives the position. The frame retains all three axes. |
| Line | Z axis `(0, 0, t)` | An infinite line through the origin of the frame along its local Z direction. |
| Plane | XY plane `(u, v, 0)` | An infinite plane through the origin of the frame, spanned by its local X and Y directions. |

In a rigid frame, local Z is also the plane normal. With scale or shear,
the intersection functions use the normal perpendicular to the transformed
X and Y directions. They use the transformed Z direction for a line.
For a rigid frame, apply the rotation alone to get a direction without
adding the translation.

```python
from anchorscad_lib.linear import GVector, Z_AXIS, rotY, translate

frame = translate([2, 3, 5]) * rotY(90)
origin = frame.get_translation()
direction = frame.get_rotation() * Z_AXIS
assert origin.is_approx_equal(GVector([2, 3, 5]))
assert direction.is_approx_equal(GVector([1, 0, 0]))

# The local Z line runs along world X. The local XY plane is x = 2.
assert (frame * GVector([0, 0, 4])).is_approx_equal(GVector([6, 3, 5]))
assert (frame * GVector([1, 2, 0])).is_approx_equal(GVector([2, 5, 4]))
```

### Find a line from two planes, then a point from a third

Imagine two vertical walls at **x = 2** and **y = 3**. Their intersection is
a vertical line. A shelf at **z = 5** meets that line at **(2, 3, 5)**.

1. `plane_intersect(plane_a, plane_b)` returns a frame with its origin on
   both planes and its local Z axis along their intersection. Either direction
   along the line describes the same geometry.
2. `plane_line_intersect(plane, line)` moves the line frame's origin to the
   intersection and preserves its orientation. You can use that frame directly
   as an anchor, or extract just the position with `get_translation()`.

```python
from anchorscad_lib.linear import (
    GVector, distance_between, distance_between_point_plane,
    plane_intersect, plane_line_intersect, rotX, rotY, tranX, tranY, tranZ,
)

wall_x = tranX(2) * rotY(90)
wall_y = tranY(3) * rotX(-90)
shelf = tranZ(5)

edge = plane_intersect(wall_x, wall_y)
assert edge is not None
corner = plane_line_intersect(shelf, edge)
assert corner is not None
assert corner.get_translation().is_approx_equal(GVector([2, 3, 5]))
assert corner.get_rotation().is_approx_equal(edge.get_rotation())

# Distances between points use the frame origins, regardless of orientation.
assert abs(distance_between(corner, shelf) - 13 ** 0.5) < 1e-12
for plane in (wall_x, wall_y, shelf):
    assert abs(distance_between_point_plane(corner, plane)) < 1e-12
```

### When there is no unique intersection

The functions treat directions as parallel when the absolute sine of the
angle between the two planes, or between the line and the plane, is at most
`1e-12`. This cutoff is independent of distance units. Just above it, small
input errors can still move an intersection a long way. Use finite frames
with independent axes. Numerically collapsed plane frames and zero line
directions raise `MatrixInvalidError`.

Check for `None` before using a result. Parallel planes have either no common
line or infinitely many. Likewise, a line parallel to a plane misses it or
lies entirely in it. A point-to-plane distance is **signed**. It is positive
on the local +Z side and negative on the opposite side. Use `abs` for clearance.

```python
from anchorscad_lib.linear import (
    IDENTITY, distance_between_point_plane, plane_intersect,
    plane_line_intersect, rotY, tranZ,
)

floor = IDENTITY
shelf = tranZ(5)
horizontal = rotY(90)
assert plane_intersect(floor, shelf) is None
assert plane_intersect(floor, floor) is None
assert plane_line_intersect(shelf, horizontal) is None
assert plane_line_intersect(floor, horizontal) is None
assert distance_between_point_plane(floor, shelf) == -5
assert distance_between_point_plane(shelf, floor) == 5
```

### Distance conventions

`distance_between(a, b)` measures the straight-line distance between the
two frame origins. `distance_between_point_plane(point, plane)` measures
the signed perpendicular displacement in world units. It subtracts the
origins before projecting, so a large shared translation does not obscure
a small gap. Axis lengths do not set the units of the result.

Both functions report zero for magnitudes below `1e-20` world units.
Use finite coordinates. An undefined plane normal or a distance outside
the finite floating-point range raises `MatrixInvalidError`.

## Constants

- `IDENTITY`: Identity matrix
- `X_AXIS`, `Y_AXIS`, `Z_AXIS`: Standard basis vectors
- `ZERO_VEC`: Zero vector
- `MIRROR_X`, `MIRROR_Y`, `MIRROR_Z`: Mirror matrices
- `ROTX_90`, `ROTY_90`, `ROTZ_90`: 90° rotation matrices
- `ROTX_180`, `ROTY_180`, `ROTZ_180`: 180° rotation matrices
- `ROTX_270`, `ROTY_270`, `ROTZ_270`: 270° rotation matrices

## Installation

```bash
pip install anchorscad-linear
```


## Usage Example

```python
from anchorscad_lib.linear import *

# Create transformation matrix
transform = (translate([1, 2, 3])   # Translate last
             * rotZ(45)             # Then rotate 45° around Z
             * scale(2))            # Scale first

# Transform a vector
v1 = GVector([1, 0, 0])
v2 = transform * v1

# Chain transformations
result = transform * transform.I * v1 # Should equal v1
assert result.is_approx_equal(v1)
```

## License

This project is licensed under the LGPLv2.1 license. See the LICENSE file for details.
