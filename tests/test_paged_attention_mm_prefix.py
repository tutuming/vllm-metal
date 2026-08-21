# SPDX-License-Identifier: Apache-2.0
"""PrefixLM bidirectional-range parity for the paged attention kernel.

Gemma 4 declares ``use_bidirectional_attention="vision"``: every token inside
one image block may attend to every other token of the same block, overriding
the causal frontier.  The Metal kernels carry ``use_mm_prefix`` (function
constant 120) and read an int32 ``[num_seqs, max_mm_ranges, 2]`` table of
inclusive ``[start, end]`` KV-position pairs at buffer 28; a pair with
``start >= end`` is a padding slot.  Semantics are a port of upstream vLLM's
``compute_kv_seq_mask`` (Triton): ``(causal AND sliding_window) OR mm_range``,
and with ``mm_prefix_clamp_sw`` (Gemma 4) the override must stay inside the
sliding window — HF's ``(causal OR blockwise) AND sliding_window``.

The oracle is a plain fp32 softmax-attention with the same mask built in
Python, so every case is checked against explicit reference semantics rather
than another kernel.  Three kernel paths apply the mask and each is covered:

- tiled prefill (half/bfloat16 multi-token batches) — the production Gemma 4
  prefill path, including the removed causal early-break past the frontier.
- per-token fallback (float32 prefill) — also the decode path.
- decode (single query row past the ranges) — must be bit-for-bit unaffected.

Deterministic, no model load.

Run with:
    python -m pytest tests/test_paged_attention_mm_prefix.py -v
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from vllm_metal.metal import get_ops

BLOCK_SIZE = 16

# Matched to the repo's existing paged-attention parity tolerances.
_TOLERANCES = {
    mx.bfloat16: (3e-2, 2e-2),
    mx.float16: (1.5e-2, 2e-2),
    mx.float32: (1e-3, 1e-3),
}


def _reference(
    query: mx.array,  # [q_len, num_q_heads, head]
    keys: mx.array,  # [kv_len, num_kv_heads, head]
    values: mx.array,  # [kv_len, num_kv_heads, head]
    scale: float,
    context_len: int,
    sliding_window: int,
    ranges: list[tuple[int, int]],
    clamp_sw: bool,
) -> mx.array:
    """fp32 attention with the documented mask, built element-wise."""
    q_len, num_q_heads, _ = query.shape
    kv_len, num_kv_heads, _ = keys.shape
    group = num_q_heads // num_kv_heads

    q_abs = mx.arange(q_len)[:, None] + context_len  # [q, 1]
    kv_pos = mx.arange(kv_len)[None, :]  # [1, kv]
    allowed = kv_pos <= q_abs
    if sliding_window >= 0:
        allowed = mx.logical_and(allowed, (q_abs - kv_pos) < sliding_window)
    for start, end in ranges:
        if start >= end:
            continue
        inside = mx.logical_and(
            mx.logical_and(q_abs >= start, q_abs <= end),
            mx.logical_and(kv_pos >= start, kv_pos <= end),
        )
        if clamp_sw and sliding_window >= 0:
            inside = mx.logical_and(inside, (q_abs - kv_pos) < sliding_window)
        allowed = mx.logical_or(allowed, inside)

    q32 = query.astype(mx.float32)
    k32 = mx.repeat(keys.astype(mx.float32), group, axis=1)
    v32 = mx.repeat(values.astype(mx.float32), group, axis=1)
    scores = mx.einsum("qhd,khd->hqk", q32, k32) * scale
    scores = mx.where(allowed[None], scores, mx.array(-mx.inf))
    probs = mx.softmax(scores, axis=-1)
    out = mx.einsum("hqk,khd->qhd", probs, v32)
    mx.eval(out)
    return out


def _run_kernel(
    query: mx.array,
    key_cache: mx.array,
    value_cache: mx.array,
    num_kv_heads: int,
    scale: float,
    kv_len: int,
    sliding_window: int,
    mm_prefix_ranges: mx.array | None,
    clamp_sw: bool,
) -> mx.array:
    blocks = key_cache.shape[0]
    q_len = query.shape[0]
    out = mx.array(0)
    get_ops().paged_attention_primitive(
        query,
        key_cache,
        value_cache,
        num_kv_heads,
        scale,
        0.0,
        mx.array([list(range(blocks))], dtype=mx.int32),
        mx.array([kv_len], dtype=mx.int32),
        mx.array([0, q_len], dtype=mx.int32),
        BLOCK_SIZE,
        kv_len,
        sliding_window,
        out,
        mm_prefix_ranges=mm_prefix_ranges,
        mm_prefix_clamp_sw=1 if clamp_sw else 0,
    )
    mx.eval(out)
    return out.reshape(q_len, query.shape[1], query.shape[2])


def _case(
    *,
    ctx: int,
    q_len: int,
    ranges: list[tuple[int, int]],
    dtype: mx.Dtype,
    sliding_window: int = -1,
    clamp_sw: bool = True,
    num_q_heads: int = 8,
    num_kv_heads: int = 2,
    head_size: int = 128,
    pad_slots: int = 0,
    seed: int = 0,
) -> tuple[mx.array, mx.array]:
    """Build one single-sequence case; return (kernel_out, reference_out)."""
    mx.random.seed(seed)
    kv_len = ctx + q_len
    blocks = (kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    key_cache = mx.random.normal(
        shape=(blocks, BLOCK_SIZE, num_kv_heads, head_size)
    ).astype(dtype)
    value_cache = mx.random.normal(
        shape=(blocks, BLOCK_SIZE, num_kv_heads, head_size)
    ).astype(dtype)
    query = mx.random.normal(shape=(q_len, num_q_heads, head_size)).astype(dtype)
    mx.eval(key_cache, value_cache, query)

    table = list(ranges) + [(0, 0)] * pad_slots
    mm = (
        mx.array([table], dtype=mx.int32)  # [1, R, 2]
        if table
        else None
    )
    scale = head_size**-0.5
    out = _run_kernel(
        query,
        key_cache,
        value_cache,
        num_kv_heads,
        scale,
        kv_len,
        sliding_window,
        mm,
        clamp_sw,
    )
    flat_k = key_cache.reshape(-1, num_kv_heads, head_size)[:kv_len]
    flat_v = value_cache.reshape(-1, num_kv_heads, head_size)[:kv_len]
    ref = _reference(
        query, flat_k, flat_v, scale, ctx, sliding_window, ranges, clamp_sw
    )
    return out, ref


def _assert_close(out: mx.array, ref: mx.array, dtype: mx.Dtype) -> None:
    rtol, atol = _TOLERANCES[dtype]
    diff = mx.abs(out.astype(mx.float32) - ref).max()
    bound = atol + rtol * float(mx.abs(ref).max())
    assert float(diff) <= bound, f"max diff {float(diff)} > {bound}"


class TestTiledPrefill:
    """half/bfloat16 multi-token prefill routes to the tiled kernel."""

    @pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
    def test_range_in_middle_of_prompt(self, dtype):
        # Queries 8..40 sit inside the block: early rows must see KV past
        # their causal frontier (the removed early-break).
        out, ref = _case(ctx=0, q_len=64, ranges=[(8, 40)], dtype=dtype)
        _assert_close(out, ref, dtype)

    def test_differs_from_causal(self):
        # The overlay must actually change the output, or this file proves
        # nothing.  Same inputs, mask on vs off.
        on, _ = _case(ctx=0, q_len=64, ranges=[(8, 40)], dtype=mx.float16)
        off, _ = _case(ctx=0, q_len=64, ranges=[], dtype=mx.float16)
        assert float(mx.abs(on - off).max()) > 1e-3

    @pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
    def test_multiple_ranges_and_padding_slots(self, dtype):
        out, ref = _case(
            ctx=0,
            q_len=96,
            ranges=[(4, 20), (40, 70)],
            pad_slots=3,
            dtype=dtype,
        )
        _assert_close(out, ref, dtype)

    @pytest.mark.parametrize("clamp_sw", [True, False])
    def test_sliding_window_composition(self, clamp_sw):
        # Range wider than the window: clamp keeps the override inside the
        # window (Gemma 4 / HF), no-clamp lets it punch through (upstream
        # default).  Both must match the reference built the same way.
        out, ref = _case(
            ctx=0,
            q_len=96,
            ranges=[(8, 88)],
            sliding_window=32,
            clamp_sw=clamp_sw,
            dtype=mx.float16,
        )
        _assert_close(out, ref, mx.float16)

    @pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
    def test_chunked_prefill_with_cached_prefix(self, dtype):
        # Second chunk of a chunked prefill: 32 cached tokens, the image
        # block straddles the chunk boundary in absolute KV coordinates.
        out, ref = _case(ctx=32, q_len=48, ranges=[(16, 60)], dtype=dtype)
        _assert_close(out, ref, dtype)

    def test_all_padding_table_matches_causal(self):
        # A table with only padding slots must be exactly causal.
        on, _ = _case(ctx=0, q_len=64, ranges=[(0, 0)], pad_slots=2, dtype=mx.float16)
        off, _ = _case(ctx=0, q_len=64, ranges=[], dtype=mx.float16)
        assert float(mx.abs(on - off).max()) == 0.0


class TestPerTokenFallback:
    """float32 prefill falls back to the per-token kernel (dtype gate)."""

    def test_range_in_middle_of_prompt_fp32(self):
        out, ref = _case(ctx=0, q_len=48, ranges=[(8, 40)], dtype=mx.float32)
        _assert_close(out, ref, mx.float32)

    def test_sliding_window_clamp_fp32(self):
        out, ref = _case(
            ctx=0,
            q_len=64,
            ranges=[(4, 60)],
            sliding_window=24,
            dtype=mx.float32,
        )
        _assert_close(out, ref, mx.float32)


class TestDecode:
    """A decode row past every range must be unaffected by the table."""

    @pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
    def test_decode_after_image_matches_causal(self, dtype):
        mx.random.seed(3)
        ctx, head_size, num_q, num_kv = 96, 128, 8, 2
        blocks = (ctx + BLOCK_SIZE - 1) // BLOCK_SIZE
        key_cache = mx.random.normal(
            shape=(blocks, BLOCK_SIZE, num_kv, head_size)
        ).astype(dtype)
        value_cache = mx.random.normal(
            shape=(blocks, BLOCK_SIZE, num_kv, head_size)
        ).astype(dtype)
        query = mx.random.normal(shape=(1, num_q, head_size)).astype(dtype)
        mx.eval(key_cache, value_cache, query)
        scale = head_size**-0.5
        mm = mx.array([[(8, 40)]], dtype=mx.int32)
        with_table = _run_kernel(
            query, key_cache, value_cache, num_kv, scale, ctx, -1, mm, True
        )
        without = _run_kernel(
            query, key_cache, value_cache, num_kv, scale, ctx, -1, None, True
        )
        # The query (position ctx-1 = 95) is outside [8, 40]: the overlay
        # may not perturb decode at all.
        assert float(mx.abs(with_table - without).max()) == 0.0


class TestValidation:
    """The binding rejects malformed tables loudly."""

    def _dispatch(self, mm):
        mx.random.seed(0)
        query = mx.random.normal(shape=(1, 8, 128)).astype(mx.float32)
        cache = mx.random.normal(shape=(1, BLOCK_SIZE, 2, 128)).astype(mx.float32)
        out = mx.array(0)
        get_ops().paged_attention_primitive(
            query,
            cache,
            cache,
            2,
            0.1,
            0.0,
            mx.array([[0]], dtype=mx.int32),
            mx.array([1], dtype=mx.int32),
            mx.array([0, 1], dtype=mx.int32),
            BLOCK_SIZE,
            1,
            -1,
            out,
            mm_prefix_ranges=mm,
        )
        mx.eval(out)

    def test_rejects_wrong_dtype(self):
        with pytest.raises(ValueError, match="int32"):
            self._dispatch(mx.zeros((1, 1, 2), dtype=mx.int64))

    def test_rejects_wrong_shape(self):
        with pytest.raises(ValueError, match="num_seqs, max_mm_ranges, 2"):
            self._dispatch(mx.zeros((1, 4), dtype=mx.int32))

    def test_rejects_seq_count_mismatch(self):
        with pytest.raises(ValueError, match="segment count"):
            self._dispatch(mx.zeros((3, 1, 2), dtype=mx.int32))
