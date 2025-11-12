from typing import Sequence, Any
import numpy as np
import gymnasium as gym


# ---- mixed-radix helpers -----------------------------------------------------

def encode_mixed_radix_zero_based(digits0: Sequence[int], radices: Sequence[int]) -> int:
    """
    Little-endian mixed-radix encoding of zero-based digits:
        code = d0 + r0 * (d1 + r1 * (d2 + ...)), with 0 <= dk < rk.
    """
    code = 0
    factor = 1
    for d, r in zip(digits0, radices):
        d0 = int(d); r0 = int(r)
        if not (0 <= d0 < r0):
            raise ValueError(f"digit {d0} out of range for radix {r0}")
        code += d0 * factor
        factor *= r0
    return int(code)


def decode_mixed_radix_zero_based(code: int, radices: Sequence[int]) -> list[int]:
    """
    Inverse of encode_mixed_radix_zero_based. Returns zero-based digits.
    """
    out: list[int] = []
    c = int(code)
    for r in radices:
        r0 = int(r)
        out.append(c % r0)
        c //= r0
    return out


# ---- observation-space augmentation -----------------------------------------

def build_augmented_space(base_space: gym.Space, radices: Sequence[int]) -> gym.Space:
    """
    Given a base observation space and per-monitor radices (|Sᵢ|), return the
    augmented space that appends k digits for Box, or multiplies the size for Discrete.
    """
    k = int(len(radices))
    if k == 0:
        return base_space

    if isinstance(base_space, gym.spaces.Discrete):
        n_base = int(base_space.n)
        mon_product = int(np.prod(np.asarray(radices, dtype=np.int64))) if k > 0 else 1
        return gym.spaces.Discrete(n_base * mon_product)

    if isinstance(base_space, gym.spaces.Box):
        if len(base_space.shape) != 1:
            raise NotImplementedError("Augmentation supports only 1D Box observations.")
        n = int(base_space.shape[0])

        base_low = np.array(base_space.low, dtype=np.float32).reshape(-1)
        base_high = np.array(base_space.high, dtype=np.float32).reshape(-1)
        if base_low.shape == ():
            base_low = np.full((n,), float(base_low), dtype=np.float32)
        if base_high.shape == ():
            base_high = np.full((n,), float(base_high), dtype=np.float32)

        append_low = np.zeros((k,), dtype=np.float32)
        append_high = (np.asarray(radices, dtype=np.int64) - 1).astype(np.float32)

        low = np.concatenate([base_low, append_low], axis=0)
        high = np.concatenate([base_high, append_high], axis=0)
        dtype = np.result_type(base_space.dtype, np.float32)
        return gym.spaces.Box(low=low, high=high, dtype=dtype)

    raise NotImplementedError(f"Unsupported observation space: {type(base_space)}")


def augment_obs(base_space: gym.Space, base_obs: Any,
                digits_zero_based: Sequence[int], radices: Sequence[int]) -> Any:
    """
    Produce the augmented observation from the base observation and the current
    per-monitor digits (zero-based).
    """
    if len(radices) == 0:
        return base_obs

    if isinstance(base_space, gym.spaces.Discrete):
        base_val = int(base_obs)          # 0..n_base-1
        n_base = int(base_space.n)
        code = encode_mixed_radix_zero_based(digits_zero_based, radices)  # 0..Π|Sᵢ|-1
        return base_val + n_base * code

    if isinstance(base_space, gym.spaces.Box):
        if len(base_space.shape) != 1:
            raise NotImplementedError("Only 1D Box supported for augmentation.")
        digits = np.asarray(digits_zero_based, dtype=np.float32)
        base_vec = np.asarray(base_obs, dtype=np.float32).reshape(-1)
        return np.concatenate([base_vec, digits], axis=0)

    raise NotImplementedError(f"Unsupported observation space at runtime: {type(base_space)}")