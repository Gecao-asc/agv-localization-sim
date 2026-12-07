"""D6 验收测试：重采样 resampling（规划书 §6.6 / 每日清单 D6）。

口径：ESS = 1 / sum(w**2)；低方差重采样按每日清单 D6 伪代码
（单个随机起点 r ~ U(0, 1/N)，等距指针 u = r + m/N 扫过累积权重）。
"""
import numpy as np

from src.localization.resampling import effective_sample_size, low_variance_resample


def test_ess_uniform_weights_is_n():
    # 均匀权重 ESS = N 是第一断言（每日清单 D6 第 1 步）
    for n in (5, 100, 500):
        w = np.full(n, 1.0 / n)
        assert abs(effective_sample_size(w) - n) < 1e-9  # 浮点求和有误差，不能用 ==


def test_ess_single_particle_is_one():
    w = np.zeros(10)
    w[3] = 1.0
    assert abs(effective_sample_size(w) - 1.0) < 1e-9


def test_ess_two_equal_particles_is_two():
    w = np.array([0.5, 0.5, 0.0, 0.0])
    assert abs(effective_sample_size(w) - 2.0) < 1e-9


def test_resample_returns_n_valid_indices():
    rng = np.random.default_rng(0)
    w = np.array([0.1, 0.2, 0.3, 0.4])
    idx = low_variance_resample(w, rng)
    assert isinstance(idx, np.ndarray)
    assert idx.shape == (4,)
    assert idx.dtype.kind == "i"  # 整数索引
    assert np.all((idx >= 0) & (idx < 4))


def test_resample_uniform_weights_is_permutation():
    # 均匀权重时每个粒子恰好被抽中一次（等距指针每格落一个）
    rng = np.random.default_rng(7)
    n = 50
    idx = low_variance_resample(np.full(n, 1.0 / n), rng)
    assert sorted(idx.tolist()) == list(range(n))


def test_resample_degenerate_weights_all_same_index():
    rng = np.random.default_rng(0)
    w = np.array([1.0, 0.0, 0.0, 0.0])
    idx = low_variance_resample(w, rng)
    assert np.all(idx == 0)


def test_resample_same_seed_same_result():
    w = np.array([0.05, 0.15, 0.3, 0.5])
    a = low_variance_resample(w, np.random.default_rng(42))
    b = low_variance_resample(w, np.random.default_rng(42))
    assert np.array_equal(a, b)


def test_resample_high_weight_particle_copied_most():
    # N=300，0 号粒子权重 0.9，应占约 270 份；其余 299 个粒子分剩下的约 30 份
    w = np.zeros(300)
    w[0] = 0.9
    w[1:] = 0.1 / 299
    idx = low_variance_resample(w, np.random.default_rng(0))
    counts = np.bincount(idx, minlength=300)
    assert counts[0] > 250
    assert counts[1:].sum() < 50
    assert counts.sum() == 300


def test_resample_does_not_modify_weights():
    w = np.array([0.1, 0.2, 0.3, 0.4])
    before = w.copy()
    low_variance_resample(w, np.random.default_rng(1))
    assert np.array_equal(w, before)
