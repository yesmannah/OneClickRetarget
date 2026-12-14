import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(ROOT, "samples")
sys.path.insert(0, ROOT)


@pytest.fixture(scope="session", autouse=True)
def sample_rigs():
    """The sample rigs are generated files; make them when they are missing."""
    if not all(os.path.isfile(os.path.join(SAMPLES, name)) for name in ("alpha.glb", "beta.glb", "gamma.bvh")):
        subprocess.check_call([sys.executable, os.path.join(ROOT, "tools", "make_sample_rigs.py")])
    return SAMPLES


def sample(name: str) -> str:
    return os.path.join(SAMPLES, name)
