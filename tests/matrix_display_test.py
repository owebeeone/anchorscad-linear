"""Rebuild displayed expressions to test the numbers and the multiplication order."""

import numpy as np
import pytest

import anchorscad_lib.linear as l


@pytest.mark.parametrize(("matrix", "expected"), [
    (l.IDENTITY, "IDENTITY"),
    (l.rotZ(30), "rotZ(30)"),
    (l.rotX(-30.5), "rotX(-30.5)"),
    (l.rotX(30) * l.rotY(25), "rotX(30) * rotY(25)"),
    (l.rotZ(120) * l.rotX(-135), "rotZ(120) * rotX(-135)"),
    (l.rotV([1, 2, 3], 30), "rotV([1, 2, 3], 30)"),
    (l.translate([1.2, -3.4, 0]), "translate([1.2, -3.4, 0])"),
    (l.tranY(5) * l.rotZ(30), "tranY(5) * rotZ(30)"),
    (l.rotZ(30) * l.tranX(30), "rotZ(30) * tranX(30)"),
    (l.rotX(30) * l.tranZ(5) * l.rotY(25), "rotX(30) * tranZ(5) * rotY(25)"),
])
def test_shorthand(matrix, expected):
    # Construct from raw values so no operation history can be used.
    copied = l.GMatrix(matrix.A)
    assert str(copied) == repr(copied) == expected
    assert repr({"post": copied}) == "{'post': " + expected + "}"
    np.testing.assert_array_equal(copied.A, matrix.A)


@pytest.mark.parametrize("matrix", [
    l.scale(2), l.MIRROR_X, l.scale([1, 1, 1.000001]),
    l.GMatrix([[1, .5, 0, 0], [0, 1, 0, 2], [0, 0, 1, 0]]),
])
def test_nonrigid_fallback(matrix):
    assert repr(matrix) == f"GMatrix({str(matrix)})"
    assert str(matrix).startswith("[\n")


def test_cache_follows_matrix_values():
    m = l.tranZ(1)
    assert repr(m) == "tranZ(1)"
    m.A[2, 3] = -2
    assert repr(m) == "tranZ(-2)"
    m.A[2, 3] = np.inf
    assert repr(m).startswith("GMatrix(")


def test_display_round_trip():
    rng = np.random.default_rng(591)
    cases = [l.rotX(30) * l.rotY(90) * l.rotZ(20),
             l.rotV([2, -3, 4], 180), l.rotV([1, 1, 1], .00001),
             l.rotZ(31.23456789) * l.tranY(2e7)]
    for _ in range(50):
        cases.append(l.rotV(rng.normal(size=3), rng.uniform(-180, 180))
                     * l.translate(rng.normal(size=3)))
    names = {name: getattr(l, name) for name in (
        "IDENTITY", "rotX", "rotY", "rotZ", "rotV", "tranX", "tranY", "tranZ", "translate")}
    for matrix in cases:
        expression = repr(matrix)
        # Only evaluate the formatter's output for the fixed fixtures above.
        rebuilt = eval(expression, {"__builtins__": {}}, names)
        np.testing.assert_allclose(rebuilt.A, matrix.A, atol=1e-9, rtol=0)
