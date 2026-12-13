import numpy as np

from agymolden.rmsd_align import kabsch_align


def test_kabsch_align_exact_for_rigid_transform():
    rng = np.random.default_rng(42)
    target = rng.normal(size=(12, 3))
    theta = 0.7
    rot = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    mobile = (target @ rot.T) + np.array([3.5, -2.0, 1.2])
    aligned, rmsd = kabsch_align(mobile, target)
    assert rmsd < 1e-12
    assert np.allclose(aligned, target, atol=1e-11)
