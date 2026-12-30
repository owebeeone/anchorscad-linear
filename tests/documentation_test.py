"""Run each Python example as a reader copying an individual block would."""

from importlib import metadata
from pathlib import Path
import re

import pytest

import anchorscad_lib.linear as linear


README = Path(__file__).resolve().parents[1] / "README.md"
EXAMPLES = re.findall(r"^```python\n(.*?)^```", README.read_text(encoding="utf-8"), re.M | re.S)


@pytest.mark.parametrize("index", range(len(EXAMPLES)))
def test_readme_example(index):
    exec(compile(EXAMPLES[index], f"README.md example {index + 1}", "exec"), {})


def test_distribution_version():
    assert linear.__version__ == metadata.version("anchorscad-linear")
