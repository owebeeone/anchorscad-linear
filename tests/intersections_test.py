"""Intersection contracts for oriented frames, independently checked by incidence."""

import numpy as np
import pytest

import anchorscad_lib.linear as l


def test_frame_conventions_and_non_unique_intersections():
    a = l.tranX(2) * l.rotY(90)
    b = l.tranY(3) * l.rotX(-90)
    line = l.plane_intersect(a, b)
    np.testing.assert_allclose(line.A, [[0, -1, 0, 2], [-1, 0, 0, 3],
                                        [0, 0, -1, 0], [0, 0, 0, 1]], atol=1e-14)
    for flip in (l.IDENTITY, l.rotX(180)):
        assert l.plane_intersect(a, a * flip) is None
        assert l.plane_intersect(a, a * l.tranZ(4) * flip) is None
        assert l.plane_line_intersect(a, line * flip) is None
        assert l.plane_line_intersect(a, l.tranX(4) * line * flip) is None


def test_small_offset_does_not_disappear():
    # The old squared-length threshold dropped the offset and returned x = 0.
    angle = 1e-6
    b = l.tranZ(1e-5) * l.rotY(radians=angle)
    line = l.plane_intersect(l.IDENTITY, b)
    assert line.A[0, 3] == pytest.approx(1e-5 / np.tan(angle), rel=1e-12)
    assert line.A[2, 3] == pytest.approx(0)


@pytest.mark.parametrize("scale", [1e-120, 1., 1e120])
def test_parallel_cutoff_is_angular(scale):
    plane = l.scale(scale)
    for slope, parallel in [(1e-13, True), (1e-10, False)]:
        tilted = l.tranZ(1) * l.rotY(radians=slope) * l.scale(scale)
        line = l.plane_intersect(plane, tilted)
        hit = l.plane_line_intersect(plane, tilted * l.rotY(90))
        assert (line is None) == parallel
        assert (hit is None) == parallel
        if not parallel:
            assert line.A[0, 3] == pytest.approx(1 / np.tan(slope), rel=1e-10)
            assert hit.A[0, 3] == pytest.approx(line.A[0, 3], rel=1e-10)


def test_line_direction_and_fractional_result():
    line = l.scale([2, 1, 1]) * l.rotY(45)
    hit = l.plane_line_intersect(l.tranZ(3), line)
    np.testing.assert_allclose(hit.A[:3, 3], [6, 0, 3], atol=1e-12)
    np.testing.assert_array_equal(hit.A[:, :3], line.A[:, :3])
    integer = l.GMatrix(np.eye(4, dtype=int))
    hit = l.plane_line_intersect(l.tranZ(.25), integer)
    assert hit.A[2, 3] == .25
    np.testing.assert_array_equal(integer.A, np.eye(4))


def test_random_affine_intersections_against_independent_linear_system():
    rng = np.random.default_rng(101)

    def pose():
        return (l.translate(rng.normal(size=3)) * l.rotV(rng.normal(size=3), rng.uniform(-180, 180))
                * l.scale(rng.uniform(.3, 3, size=3)) * l.rotX(23))

    for i in range(100):
        a, b, c = pose(), pose(), pose()
        if i % 2:
            a = a * l.MIRROR_X
        originals = [m.A.copy() for m in (a, b, c)]
        # Each inverse frame's third row is a plane equation in world space.
        equations = np.stack([np.linalg.inv(m)[2] for m in originals])
        expected = np.linalg.solve(equations[:, :3], -equations[:, 3])
        line = l.plane_intersect(a, b)
        hit = l.plane_line_intersect(c, line)
        np.testing.assert_allclose(hit.A[:3, 3], expected, rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(hit.A[:, :3], line.A[:, :3])
        basis = line.A[:3, :3]
        np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
        assert np.sign(np.linalg.det(basis)) == np.sign(np.linalg.det(a.A))
        np.testing.assert_allclose(equations[:2] @ line.A[:, 2:], 0, atol=1e-11)
        assert abs((line.A[:3, 3] - a.A[:3, 3]) @ basis[:, 2]) < 1e-11
        for frame, original in zip((a, b, c), originals):
            np.testing.assert_array_equal(frame.A, original)


@pytest.mark.parametrize("bad", [l.scale([1, 0, 1]), l.scale([1, 1, 0]), l.tranZ(np.nan)])
def test_invalid_plane_frames(bad):
    with pytest.raises(l.MatrixInvalidError):
        l.plane_intersect(bad, l.IDENTITY)
    with pytest.raises(l.MatrixInvalidError):
        l.plane_line_intersect(bad, l.IDENTITY)


def test_oblique_near_parallel_line_is_orthogonal_to_both_normals():
    a = l.rotV([1, 2, 3], 31)
    b = a * l.tranZ(1e-8) * l.rotY(radians=1e-8)
    line = l.plane_intersect(a, b)
    for frame in (a, b):
        assert abs(frame.A[:3, 2] @ line.A[:3, 2]) < 1e-14
    np.testing.assert_allclose(line.A[:3, 3], a.A[:3, 0], atol=5e-8)


def test_overflow_never_returns_an_invalid_frame():
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(l.MatrixInvalidError):
            l.plane_intersect(l.IDENTITY, l.tranZ(1e308) * l.rotY(1))
        with pytest.raises(l.MatrixInvalidError):
            l.plane_line_intersect(l.IDENTITY, l.tranZ(1e308) * l.rotY(89))


@pytest.mark.parametrize("sign", [1, -1])
def test_shear_does_not_invent_an_intersection(sign):
    v = np.array([1., 2., 3.])
    plane, line, parallel = l.IDENTITY.copy(), l.tranZ(1), l.tranZ(1)
    plane.A[:3, 0] = line.A[:3, 2] = parallel.A[:3, 0] = v
    plane.A[:3, 1] = sign * (7636 * v + [0, 1, 0])
    assert l.plane_line_intersect(plane, line) is None
    assert l.plane_intersect(plane, parallel) is None


def test_nearly_collinear_tangents_preserve_incidence():
    x = np.array([1000000., 1000001., 1000002.])
    plane, line = l.IDENTITY.copy(), l.tranZ(1)
    plane.A[:3, 0] = line.A[:3, 2] = x
    plane.A[:3, 1] = x + [0, 1, 1]
    assert l.plane_line_intersect(plane, line) is None
    plane.A[:3, 2] = x
    with pytest.raises(l.MatrixInvalidError):
        l.plane_line_intersect(plane, l.IDENTITY)
