"""Public geometry annotations resolve for callers inspecting the installed API."""

from inspect import signature
from typing import get_type_hints

import anchorscad_lib.linear as linear


def test_geometry_signatures():
    for function in (linear.normalize, linear.scale, linear.rotToPlane,
                     linear.rotXSinCos, linear.rotYSinCos, linear.rotZSinCos):
        check_signature(function)

    for cls in (linear.GVector, linear.GMatrix):
        for name, member in vars(cls).items():
            if name.startswith("_") and name != "__init__":
                continue
            if isinstance(member, property):
                member = member.fget
            elif isinstance(member, classmethod):
                member = member.__func__
            if callable(member):
                check_signature(member)


def check_signature(function):
    hints = get_type_hints(function)
    required = set(signature(function).parameters) - {"self", "cls"}
    assert hints.keys() == required | {"return"}, function.__qualname__
