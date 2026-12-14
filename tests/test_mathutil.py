import numpy as np

from oneclickretarget.mathutil import (
    angle_between, decompose_matrix, qangle, qbetween, qfrom_axis_angle, qfrom_euler, qfrom_matrix, qinv, qmul, qrot, qslerp,
    qto_euler_zxy, qto_matrix,
)


def random_quats(count, seed=1):
    q = np.random.default_rng(seed).normal(size=(count, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def test_rotation_matches_matrix():
    q = random_quats(20)
    v = np.random.default_rng(2).normal(size=(20, 3))
    assert np.allclose(qrot(q, v), np.einsum("nij,nj->ni", qto_matrix(q), v))


def test_product_order():
    a, b = random_quats(2)
    v = np.array([0.3, -1.0, 2.0])
    assert np.allclose(qrot(qmul(a, b), v), qrot(a, qrot(b, v)))
    assert np.allclose(qrot(qmul(a, qinv(a)), v), v)


def test_matrix_round_trip():
    for q in random_quats(30, seed=3):
        assert qangle(qfrom_matrix(qto_matrix(q)), q) < 1e-5


def test_between_turns_a_onto_b():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(50, 3))
    b = rng.normal(size=(50, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    assert np.allclose(qrot(qbetween(a, b), a), b, atol=1e-9)
    # opposite vectors need a half turn around some perpendicular axis
    assert np.allclose(qrot(qbetween(a[0], -a[0]), a[0]), -a[0], atol=1e-9)


def test_angles():
    assert np.isclose(angle_between(np.array([1.0, 0, 0]), np.array([0, 1.0, 0])), 90.0)
    assert np.isclose(qangle(qfrom_axis_angle([0, 1, 0], 10.0), qfrom_axis_angle([0, 1, 0], 35.0)), 25.0)


def test_slerp_halfway():
    a = qfrom_axis_angle([0, 0, 1], 0.0)
    b = qfrom_axis_angle([0, 0, 1], 80.0)
    assert qangle(qslerp(a, b, 0.5), qfrom_axis_angle([0, 0, 1], 40.0)) < 1e-6


def test_euler_round_trip():
    angles = np.random.default_rng(5).uniform(-80, 80, size=(40, 3))
    q = qfrom_euler(angles, "ZXY")
    assert np.allclose(qto_euler_zxy(q), angles, atol=1e-6)


def test_decompose():
    q = random_quats(1, seed=6)[0]
    m = np.eye(4)
    m[:3, :3] = qto_matrix(q) * np.array([2.0, 2.0, 2.0])
    m[:3, 3] = [1, 2, 3]
    t, r, s = decompose_matrix(m)
    assert np.allclose(t, [1, 2, 3]) and np.allclose(s, 2.0) and qangle(r, q) < 1e-5
