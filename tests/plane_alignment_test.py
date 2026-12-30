"""Plane alignment must preserve the span even when a cross product vanishes."""

import numpy as np
import pytest
import anchorscad_lib.linear as l


def check_rotation(frame):
    np.testing.assert_allclose(frame.A.T @ frame.A, np.eye(4), atol=1e-12)
    assert np.linalg.det(frame.A) == pytest.approx(1)


@pytest.mark.parametrize("direction", [
    l.Z_AXIS, -l.Z_AXIS, l.GVector([1e-15, 0, -1]), l.GVector([2, 3, 4]), l.X_AXIS,
])
def test_rotate_to_plane(direction):
    frame = l.rotToPlane(direction, l.Z_AXIS)
    check_rotation(frame)
    assert (frame * direction).z == pytest.approx(0, abs=1e-12)
    if direction.z == 0:
        assert frame == l.IDENTITY


@pytest.mark.parametrize("normal", [
    l.Z_AXIS, -l.Z_AXIS, l.X_AXIS, -l.X_AXIS, l.Y_AXIS,
    l.GVector([1e-15, 0, 1]), l.GVector([1, 1e-15, 0]), l.GVector([3, 4, 5]),
])
def test_roll_about_oblique_span(normal):
    basis = l.rotV([2, -3, 7], 31)
    span, axis, plane = (basis * v for v in (l.Z_AXIS, l.X_AXIS, normal))
    frame = l.rotAlign(span, axis, plane)
    check_rotation(frame)
    np.testing.assert_allclose((frame * span).A, span.A, atol=1e-12)
    assert (frame * axis).dot3D(plane) == pytest.approx(0, abs=1e-12)
    if normal.x == 0:
        assert frame == l.IDENTITY
    if normal == l.X_AXIS or normal == -l.X_AXIS:
        np.testing.assert_allclose((frame * axis).A, (basis * l.Y_AXIS).A, atol=1e-12)


def test_no_roll_when_alignment_axis_is_along_span_and_already_in_plane():
    assert l.rotAlign(l.Z_AXIS, l.Z_AXIS, l.X_AXIS) == l.IDENTITY


@pytest.mark.parametrize("call", [
    lambda: l.rotAlign(l.ZERO_VEC, l.X_AXIS, l.Y_AXIS),
    lambda: l.rotToPlane(l.Z_AXIS, l.ZERO_VEC),
    lambda: l.rotToPlane(l.ZERO_VEC, l.X_AXIS),
])
def test_zero_direction_is_invalid(call):
    with pytest.raises(l.VectorInvalidError):
        call()
