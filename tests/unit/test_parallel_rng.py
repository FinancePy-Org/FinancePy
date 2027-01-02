# Copyright (C) 2018-2026 Dominic O'Kane

import numba
import numpy as np
import pytest
from numba import njit, prange

from financepy.models.parallel_rng import (
    PARALLEL_BLOCK_SIZE,
    block_seed,
    get_gaussian_parallel,
)

########################################################################################


MASK_32 = 0xFFFFFFFF


def _fmix32(x):
    x ^= x >> 16
    x = (x * 0x85EBCA6B) & MASK_32
    x ^= x >> 13
    x = (x * 0xC2B2AE35) & MASK_32
    x ^= x >> 16
    return x


def _fmix32_inverse(x):
    x ^= x >> 16
    x = (x * pow(0xC2B2AE35, -1, 2**32)) & MASK_32
    x ^= (x >> 13) ^ (x >> 26)
    x = (x * pow(0x85EBCA6B, -1, 2**32)) & MASK_32
    x ^= x >> 16
    return x


def _first_key(seed):
    return _fmix32((seed * 0x9E3779B1) & MASK_32)


def _block_seed_reference(seed, block_idx):
    """block_seed in pure Python integers, modulo 2**32"""
    k1 = _first_key(seed)
    k2 = _fmix32(k1 ^ 0x68E31DA4)
    return _fmix32((_fmix32((block_idx & MASK_32) ^ k1) + k2) & MASK_32)


def _seed_with_first_key(k1):
    """The seed whose first key is k1"""
    return (_fmix32_inverse(k1) * pow(0x9E3779B1, -1, 2**32)) & MASK_32


def _thread_counts():
    max_threads = numba.get_num_threads()
    return sorted({1, min(2, max_threads), max_threads})


########################################################################################


@pytest.mark.parametrize("seed", [0, 1, 42, 2**31, 2**32 - 1])
def test_block_seed_matches_pure_python_reference(seed):
    for block_idx in (0, 1, 2, 1000, 2**31, 2**32 - 1):
        value = block_seed(seed, block_idx)
        assert value == _block_seed_reference(seed, block_idx)
        assert 0 <= value < 2**32


def test_block_seeds_of_a_run_are_unique():
    for seed in (0, 42, 43, 2**32 - 1):
        seeds = {block_seed(seed, b) for b in range(100_000)}
        assert len(seeds) == 100_000


def test_fmix32_inverse():
    for x in (0, 1, 12345, 2**31, 2**32 - 1):
        assert _fmix32_inverse(_fmix32(x)) == x
        assert _first_key(_seed_with_first_key(x)) == x


def test_seeds_do_not_share_permuted_block_seeds():
    """Seeds 0 and 244002641 gave the block seeds [0, 1364076727] and
    [1364076727, 0] for two blocks (8,192 paths) when the block number was
    XORed with seed * 0x9E3779B1 before the mixing, so their values were the
    same up to rounding."""

    a = [block_seed(0, b) for b in range(64)]
    b = [block_seed(244002641, b) for b in range(64)]
    assert not set(a) & set(b)


@pytest.mark.parametrize("seed", [0, 1, 42, 2**31, 2**32 - 1])
def test_seeds_with_related_keys_share_no_block_seed(seed):
    """Seeds whose keys differ only in their low bits are the pairs that an
    XOR of the block number and a key maps to the same block seeds in another
    order: if the keys differ by d, block b of one seed is block b ^ d of the
    other. Check both the keys of the old scheme (seed * 0x9E3779B1) and the
    first key k1 of block_seed."""

    num_blocks = 256
    own = {block_seed(seed, b) for b in range(num_blocks)}
    for d in range(1, num_blocks):
        old_partner = (((seed * 0x9E3779B1) & MASK_32) ^ d) * pow(
            0x9E3779B1, -1, 2**32
        ) & MASK_32
        k1_partner = _seed_with_first_key(_first_key(seed) ^ d)
        for partner in (old_partner, k1_partner):
            assert partner != seed
            other = {block_seed(partner, b) for b in range(num_blocks)}
            assert not own & other


@pytest.mark.parametrize(
    "num_paths",
    [
        1,
        2,
        PARALLEL_BLOCK_SIZE - 1,
        PARALLEL_BLOCK_SIZE,
        PARALLEL_BLOCK_SIZE + 1,
        3 * PARALLEL_BLOCK_SIZE + 17,
    ],
)
@pytest.mark.parametrize("num_dims", [1, 3])
def test_draws_are_the_same_for_any_thread_count(num_paths, num_dims):
    orig_threads = numba.get_num_threads()
    try:
        draws = []
        for num_threads in _thread_counts():
            numba.set_num_threads(num_threads)
            draws.append(get_gaussian_parallel(num_paths, num_dims, 42))
            draws.append(get_gaussian_parallel(num_paths, num_dims, 42))
    finally:
        numba.set_num_threads(orig_threads)

    assert draws[0].shape == (num_paths, num_dims)
    for draw in draws[1:]:
        np.testing.assert_array_equal(draws[0], draw)


def test_blocks_are_numpy_legacy_draws_of_the_block_seeds():
    """Block b holds the draws of np.random.RandomState(block_seed(seed, b)),
    path by path, which gives a reference outside Numba."""

    seed, num_dims = 7, 3
    num_paths = 2 * PARALLEL_BLOCK_SIZE + 5
    g = get_gaussian_parallel(num_paths, num_dims, seed)
    for b in range(3):
        rows = g[b * PARALLEL_BLOCK_SIZE : (b + 1) * PARALLEL_BLOCK_SIZE]
        rs = np.random.RandomState(block_seed(seed, b))
        expected = rs.standard_normal(rows.size).reshape(rows.shape)
        np.testing.assert_allclose(rows, expected, rtol=1e-12, atol=1e-15)


def test_different_seeds_give_different_draws():
    a = get_gaussian_parallel(1000, 1, 42)
    b = get_gaussian_parallel(1000, 1, 43)
    assert not np.any(a == b)


def test_blocks_are_uncorrelated_and_standard_normal():
    """The blocks of one seed and the first blocks of nearby seeds have no
    correlation beyond sampling noise, and the draws are N(0, 1)."""

    num_blocks = 64
    g = get_gaussian_parallel(num_blocks * PARALLEL_BLOCK_SIZE, 1, 123)[:, 0]
    blocks = g.reshape(num_blocks, PARALLEL_BLOCK_SIZE)
    nearby = np.array(
        [get_gaussian_parallel(PARALLEL_BLOCK_SIZE, 1, s)[:, 0] for s in range(64)]
    )

    # Under independence sqrt(n) * rho is close to N(0, 1). The largest of the
    # 2,016 pairs of each set is typically about 3.5, and 5.5 is exceeded with
    # probability below 1e-4
    bound = 5.5 / np.sqrt(PARALLEL_BLOCK_SIZE)
    for sample in (blocks, nearby):
        rho = np.corrcoef(sample)
        off_diagonal = rho[np.triu_indices(num_blocks, 1)]
        assert np.max(np.abs(off_diagonal)) < bound

    assert abs(g.mean()) < 5.0 / np.sqrt(g.size)
    assert abs(g.var() - 1.0) < 5.0 * np.sqrt(2.0 / g.size)


@njit(parallel=True)
def _sum_of_squares_by_row(num_paths, seed):
    g = get_gaussian_parallel(num_paths, 4, seed)
    out = np.empty(num_paths)
    for i in prange(num_paths):
        out[i] = np.sum(g[i] ** 2)
    return out


def test_callable_from_a_parallel_compiled_function():
    out = _sum_of_squares_by_row(3 * PARALLEL_BLOCK_SIZE, 5)
    g = get_gaussian_parallel(3 * PARALLEL_BLOCK_SIZE, 4, 5)
    np.testing.assert_allclose(out, np.sum(g**2, axis=1), rtol=1e-12)
