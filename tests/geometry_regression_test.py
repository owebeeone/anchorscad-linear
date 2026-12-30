"""Regression cases from the Linear 0.1.1 dependency review."""

import numpy as np
import pytest

import anchorscad_lib.linear as l


@pytest.mark.parametrize("axis", [l.X_AXIS, l.Y_AXIS, l.Z_AXIS, l.GVector([2, -3, 4])])
def test_opposite_alignment(axis):
    rotation = l.rot_to_V(axis, -axis * 2)
    np.testing.assert_allclose((rotation * axis).A, (-axis).A, atol=1e-13)
    np.testing.assert_allclose(rotation.A.T @ rotation.A, np.eye(4), atol=1e-13)
    assert np.linalg.det(rotation.A) == pytest.approx(1)
    assert l.rot_to_V(axis, axis * 3) == l.IDENTITY


@pytest.mark.parametrize("mirror", [l.IDENTITY, l.MIRROR_X])
def test_descale_preserves_rotated_frame(mirror):
    rotation = l.rotZ(45) * l.rotY(17) * mirror
    translation = l.translate([3, 5, -2])
    scale = l.scale([2, 1, 4])
    for basis in (rotation * scale, scale * rotation):
        result = (translation * basis).N
        np.testing.assert_allclose(result.A, (translation * rotation).A, atol=1e-13)
        np.testing.assert_allclose(result.descale().A, result.A, atol=1e-13)


@pytest.mark.parametrize("sign", [1, -1])
def test_distance_uses_transformed_xy_plane(sign):
    plane = l.tranZ(7) * l.rotY(45) * l.scale([2, 1, sign]) * l.rotY(45)
    point = plane * l.translate([1, 3, 0])
    assert l.distance_between_point_plane(point, plane) == pytest.approx(0)
    normal = np.cross(plane.A[:3, 0], plane.A[:3, 1])
    normal = sign * normal / np.linalg.norm(normal)
    for offset in (-2, 3):
        shifted = l.translate(normal * offset) * point
        assert l.distance_between_point_plane(shifted, plane) == pytest.approx(offset)


def test_angle_keys_are_unit_independent_and_preserve_turns():
    keys = {l.angle(90): "quarter", l.angle(0): "zero", l.angle(360): "turn"}
    assert keys[l.angle(radians=np.pi / 2)] == "quarter"
    assert keys[l.angle(sinr_cosr=(1, 0))] == "quarter"
    assert keys[l.angle(sinr_cosr=(0, 1))] == "zero"
    assert l.angle(sinr_cosr=(0, 1)) != l.angle(360)
    assert keys[l.angle(radians=2 * np.pi)] == "turn"
    assert l.angle(0) != None  # noqa: E711


def test_angle_key_owns_its_sine_and_cosine():
    source = np.array([1., 0.])
    view = source.view()
    view.flags.writeable = False
    key = l.angle(sinr_cosr=view)
    lookup = {key: "quarter"}
    source[:] = (0., 1.)
    assert lookup[l.angle(90)] == "quarter"


def test_collapsed_axis_has_no_unique_rotation():
    with pytest.raises(l.MatrixInvalidError):
        l.scale([1, 0, 1]).descale()


def test_degree_keys_match_radian_conversion_across_full_turns():
    keys = {l.angle(i): i for i in range(-360, 361)}
    for i in range(-360, 361):
        assert keys[l.angle(radians=np.deg2rad(i))] == i


def test_pair_key_stays_immutable_after_serialization():
    import pickle

    original = l.angle(sinr_cosr=(1., 0.))
    for key in (original, pickle.loads(pickle.dumps(original))):
        lookup = {key: 1}
        with pytest.raises(ValueError):
            key.sinr_cosr()[:] = (0, 1)
        with pytest.raises(ValueError):
            key.sinr_cosr().setflags(write=True)
        assert lookup[key] == lookup[l.angle(90)] == 1


def test_numerical_rank_is_relative_to_scale():
    dependent = np.eye(4)
    dependent[:2, :2] = 1
    rotated = l.rotY(45) * l.scale([1, 1, 0]) * l.rotY(45)
    for frame in (l.GMatrix(dependent), rotated):
        with pytest.raises(l.MatrixInvalidError):
            frame.descale()
    assert l.scale([1e-20] * 3).N == l.IDENTITY


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_pair_array_metadata_cannot_change_angle_keys():
    import pickle

    original = l.angle(sinr_cosr=(1., 0.))
    for key in (original, pickle.loads(pickle.dumps(original))):
        lookup = {key: 1}
        for name, value in (("shape", (1, 2)), ("dtype", np.float32)):
            pair = key.sinr_cosr()
            assert pair is not key.sinr_cosr()
            setattr(pair, name, value)
            assert lookup[key] == lookup[l.angle(90)] == 1
