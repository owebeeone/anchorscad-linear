"""Distances are measured in world units between frame origins and XY planes."""

from math import hypot, sqrt

import numpy as np
import pytest

import anchorscad_lib.linear as l


def test_point_distance_ignores_orientation_and_preserves_inputs():
    a = l.translate([2, 3, 4]) * l.rotX(87)
    b = l.translate([5, 7, 16]) * l.MIRROR_Z
    before = a.A.copy(), b.A.copy()
    assert l.distance_between(pointA=a, pointB=b) == 13
    assert l.distance_between(b, a) == 13
    assert l.distance_between(a, a) == 0
    for frame, saved in zip((a, b), before):
        np.testing.assert_array_equal(frame.A, saved)


def test_point_distance_avoids_intermediate_overflow():
    assert l.distance_between(l.IDENTITY, l.translate([3e200, -4e200, 0])) == pytest.approx(5e200)


@pytest.mark.parametrize("offset", [0., 1e12, 1e15])
def test_subtract_origins_before_projecting(offset):
    plane = l.translate([offset] * 3) * l.rotY(45)
    point = l.translate([offset, offset, offset + 1])
    assert l.distance_between_point_plane(point, plane) == pytest.approx(sqrt(.5), abs=1e-14)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("scale", [1e-200, 1., 1e200])
def test_signed_distance_is_independent_of_axis_lengths(sign, scale):
    plane = l.tranZ(5) * l.scale([scale, -scale, sign * scale])
    before = plane.A.copy()
    assert l.distance_between_point_plane(l.tranZ(8), plane) == sign * 3
    assert l.distance_between_point_plane(l.tranZ(4), plane) == -sign
    np.testing.assert_array_equal(plane.A, before)


def test_signed_distance_keeps_small_normal_component_of_large_displacement():
    plane = l.IDENTITY.copy()
    plane.A[:3, 0] = [1, -1, 0]
    plane.A[:3, 1] = [0, 1, -1]
    point = l.translate([1e17, 1, -1e17])
    assert l.distance_between_point_plane(point, plane) == pytest.approx(1 / sqrt(3))
    assert l.distance_between_point_plane(l.translate([1e17, 0, -1e17]), plane) == 0


def test_distances_keep_existing_zero_cleanup():
    for distance, expected in [(1e-21, 0), (1e-20, 1e-20), (2e-20, 2e-20)]:
        point = l.tranZ(-distance)
        assert l.distance_between(point, l.IDENTITY) == expected
        assert l.distance_between_point_plane(point, l.IDENTITY) == -expected


def test_signed_distance_against_inverse_plane_equation():
    rng = np.random.default_rng(99)
    for _ in range(100):
        plane = (l.translate(rng.normal(size=3)) * l.rotV(rng.normal(size=3), rng.uniform(-180, 180))
                 * l.scale(rng.uniform(.1, 5, size=3)) * l.rotY(50))
        p = l.translate(rng.normal(size=3))
        equation = np.linalg.inv(plane.A)[2]
        expected = (equation @ p.A[:, 3]) / hypot(*equation[:3])
        assert l.distance_between_point_plane(p, plane) == pytest.approx(expected, abs=1e-12)


def test_invalid_distances():
    with pytest.raises(l.MatrixInvalidError):
        l.distance_between_point_plane(l.IDENTITY, l.scale([1, 0, 1]))
    with pytest.raises(l.MatrixInvalidError):
        l.distance_between(l.IDENTITY, l.tranY(np.nan))
    with pytest.raises(l.MatrixInvalidError):
        l.distance_between_point_plane(l.tranY(np.inf), l.IDENTITY)


def test_large_integer_origins_are_subtracted_before_conversion():
    point, plane = (np.eye(4, dtype=np.int64) for _ in range(2))
    plane[2, 3] = 2**60
    point[2, 3] = 2**60 + 1
    a, b = l.GMatrix(point), l.GMatrix(plane)
    assert l.distance_between(a, b) == 1
    assert l.distance_between_point_plane(a, b) == 1


def test_world_offsets_can_overflow_but_still_have_finite_projection():
    plane = l.tranX(1e308)
    point = l.translate([-1e308, 0, -7])
    assert l.distance_between_point_plane(point, plane) == -7
    with pytest.raises(l.MatrixInvalidError):
        l.distance_between(point, plane)


def test_mixed_integer_float_distance_is_symmetric():
    m = np.eye(4, dtype=np.int64)
    m[2, 3] = 2**60 + 1
    a, b = l.GMatrix(m), l.tranZ(float(2**60))
    assert l.distance_between(a, b) == l.distance_between(b, a) == 1
    assert l.distance_between_point_plane(a, b) == 1
    assert l.distance_between_point_plane(b, a) == -1


@pytest.mark.parametrize("s, height", [(1.4e308, 3), (1.5e308, 4)])
def test_finite_axes_with_unrepresentable_length(s, height):
    frame = np.eye(4)
    frame[:2, :2] = [[s, -s], [s, s]]
    assert l.distance_between_point_plane(l.tranZ(height), l.GMatrix(frame)) == height


@pytest.mark.parametrize("width, tilt", [(1e308, 1e-17), (1e200, 1e-125)])
def test_tilt_smaller_than_normalized_float_range(width, tilt):
    frame = np.eye(4)
    frame[0, 0], frame[2, 0] = width, tilt
    distance = l.distance_between_point_plane(l.tranX(1e308), l.GMatrix(frame))
    assert distance == pytest.approx(-1e-17, rel=1e-14, abs=0)
