"""Paper-specific Decision logic built on Transformers Qwen2."""

from transformers import Qwen2Config

from .configuration_kikka_unified import KikkaUnifiedConfig
from .modeling_kikka_unified import KikkaUnifiedForConditionalGeneration

__all__ = ["KikkaUnifiedConfig", "KikkaUnifiedForConditionalGeneration"]
