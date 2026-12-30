"""Readable rigid transforms derived from the current matrix, without history."""

from functools import lru_cache
from itertools import permutations
from math import degrees

import numpy as np
from transforms3d.axangles import mat2axangle
from transforms3d.euler import mat2euler

from . import linear as l


_EPS = 1e-9
_ROTATE = dict(x=l.rotX, y=l.rotY, z=l.rotZ)


def _number(value):
    """Short decimal with a little headroom for composing rounded operations."""
    value = float(value)
    for places in range(12):
        rounded = round(value, places)
        if abs(value - rounded) < _EPS / 20:
            return int(rounded) if rounded.is_integer() else rounded
    return value


def _translation(vector):
    values = [_number(x) for x in vector]
    active = [i for i, x in enumerate(values) if x]
    if not active:
        return '', np.eye(4)
    if len(active) == 1:
        i = active[0]
        text = f'tran{"XYZ"[i]}({values[i]})'
    else:
        text = f'translate({values})'
    return text, l.translate(values).A


def _rotations(rotation):
    """Yield named rotations in multiplication order, then an axis-angle form."""
    if np.max(np.abs(rotation - np.eye(3))) <= _EPS:
        yield []
        return
    seen = set()
    for axes in permutations('xyz'):
        angles = mat2euler(rotation, 'r' + ''.join(axes))
        terms = tuple((axis, _number(degrees(a))) for axis, a in zip(axes, angles)
                      if abs(a) > _EPS / 20)
        if terms not in seen:
            seen.add(terms)
            yield [(f'rot{axis.upper()}({angle})', _ROTATE[axis](angle).A)
                   for axis, angle in terms]

    axis, radians = mat2axangle(rotation)
    # Fix the arbitrary eigenvector sign and try small integer directions.
    pivot = axis[np.argmax(np.abs(axis))]
    direction = axis / pivot
    angle = _number(degrees(radians) * np.sign(pivot))
    for factor in range(1, 13):
        scaled = direction * factor
        if np.max(np.abs(scaled - np.rint(scaled))) < _EPS / 10:
            direction = np.rint(scaled)
            break
    vector = [_number(x) for x in direction]
    yield [(f'rotV({vector}, {angle})', l.rotV(vector, angle).A)]


def _score(text):
    # Long decimals already cost characters. Prefer fewer operations on ties.
    return len(text), text.count(' * '), text


@lru_cache(maxsize=512)
def _format(entries):
    matrix = np.array(entries).reshape(4, 4)
    rotation = matrix[:3, :3]
    if (np.max(np.abs(rotation)) > 1 + _EPS
            or np.max(np.abs(rotation.T @ rotation - np.eye(3))) > _EPS
            or np.linalg.det(rotation) < 0):
        return None

    candidates = []
    for terms in _rotations(rotation):
        # In P * translate(v) * S the world translation is P.rotation @ v.
        prefix = np.eye(4)
        for i in range(len(terms) + 1):
            move, translation = _translation(prefix[:3, :3].T @ matrix[:3, 3])
            rebuilt = prefix @ translation
            for _, op in terms[i:]:
                rebuilt = rebuilt @ op
            if np.max(np.abs(rebuilt - matrix)) <= _EPS:
                parts = [name for name, _ in terms]
                if move:
                    parts.insert(i, move)
                candidates.append(' * '.join(parts) or 'IDENTITY')
            if not matrix[:3, 3].any():
                break
            if i < len(terms):
                prefix = prefix @ terms[i][1]
    return min(candidates, key=_score, default=None)


def shorthand(matrix):
    """Return a verified expression or None to retain the full matrix display."""
    if matrix.dtype.kind not in 'fiu' or not np.isfinite(matrix).all():
        return None
    try:
        # Cache by value because a GMatrix can be modified in place.
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            return _format(tuple(matrix.astype(float).ravel()))
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        return None
