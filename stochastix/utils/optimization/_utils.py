"""General utilities for optimization workflows."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def discounted_returns(rewards: jax.Array, GAMMA: float = 0.9) -> jax.Array:
    """Calculate the discounted returns for a sequence of rewards.

    Supports 1D reward sequences of shape ``(T,)`` as well as multi-dimensional
    reward arrays of shape ``(T, ...)`` discounted along axis 0.

    Args:
        rewards: Array of rewards with time along axis 0.
        GAMMA: The discount factor.

    Returns:
        Array of discounted returns with the same shape as ``rewards``, where
        each element represents the cumulative discounted return from that point
        forward.
    """
    rewards = jnp.asarray(rewards)
    dtype = jnp.result_type(rewards, float)
    rewards = rewards.astype(dtype)
    gamma = jnp.asarray(GAMMA, dtype=dtype)

    def discounting_add(
        carry: jax.Array, reward: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        new_carry = gamma * carry + reward
        return new_carry, new_carry

    init_carry = jnp.zeros(rewards.shape[1:], dtype=dtype)
    _, returns = jax.lax.scan(discounting_add, init_carry, rewards, reverse=True)
    return returns


def dataloader(
    key: jax.Array,
    arrays: list[jax.Array],
    batch_size: int,
):
    """Create a generator function that yields batches of data.

    This function creates an infinite generator that repeatedly yields batches
    of data from the provided arrays.

    Args:
        key: A JAX random key for shuffling the data.
        arrays: A non-empty list of arrays, each with the same size in the first dimension.
        batch_size: The size of each batch (must satisfy ``0 < batch_size <= dataset_size``).

    Yields:
        A tuple of batched arrays.

    Raises:
        ValueError: If ``arrays`` is empty, arrays do not share the same first
            dimension size, or ``batch_size`` is not in ``[1, dataset_size]``.
    """
    if not arrays:
        raise ValueError('arrays must be a non-empty sequence.')

    dataset_size = arrays[0].shape[0]

    if not all(array.shape[0] == dataset_size for array in arrays):
        sizes = [array.shape[0] for array in arrays]
        raise ValueError(
            f'All arrays must have the same first dimension size. Got sizes: {sizes}, expected all to be {dataset_size}'
        )

    if batch_size <= 0:
        raise ValueError(f'batch_size must be positive, got {batch_size}.')
    if batch_size > dataset_size:
        raise ValueError(
            f'batch_size ({batch_size}) cannot exceed dataset size ({dataset_size}).'
        )

    indices = jnp.arange(dataset_size)

    while True:
        key, subkey = jax.random.split(key)
        perm = jax.random.permutation(subkey, indices)
        start = 0
        end = batch_size
        while end <= dataset_size:
            batch_perm = perm[start:end]
            yield tuple(array[batch_perm] for array in arrays)
            start = end
            end = start + batch_size
