# SPDX-License-Identifier: Apache-2.0
"""Gemma4 multimodal adapter exports."""

from __future__ import annotations

from vllm_metal.multimodal.gemma4.adapter import (
    Gemma4MultimodalAdapter,
    Gemma4VisionEncodeResult,
)

__all__ = ["Gemma4MultimodalAdapter", "Gemma4VisionEncodeResult"]
