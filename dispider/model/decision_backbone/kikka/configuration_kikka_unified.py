from typing import Any, Literal
from huggingface_hub.dataclasses import strict
from transformers.modeling_rope_utils import RopeParameters
from transformers.configuration_utils import PreTrainedConfig
from transformers.utils import logging

logger = logging.get_logger(__name__)


@strict
class KikkaUnifiedAudioConfig(PreTrainedConfig):
    model_type = "kikka_unified_audio"
    pooling_kernel_size: int = 3
    audio_embed_dim: int = 640
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    mm_hidden_size: int = 3840
    mm_intermediate_size: int = 15360

    @property
    def hidden_size(self):
        """
        Used by the MultimodalEmbedder to determine the input projection size.
        """
        return self.audio_embed_dim

    @property
    def output_proj_dims(self):
        """
        Output projection dimension (matches `hidden_size`).
        """
        return self.audio_embed_dim

    @property
    def audio_samples_per_token(self):
        """
        Number of raw audio samples per output soft token. At 16 kHz this equals 40ms
        of audio per token (16000 / 25 fps = 640). Same as `audio_embed_dim`
        """
        return self.audio_embed_dim

    # Setters are setting the `audio_embed_dim` in each case as it's shared across
    @hidden_size.setter
    def hidden_size(self, value):
        self.audio_embed_dim = value

    @output_proj_dims.setter
    def output_proj_dims(self, value):
        self.audio_embed_dim = value

    @audio_samples_per_token.setter
    def audio_samples_per_token(self, value):
        self.audio_embed_dim = value


@strict
class KikkaUnifiedTextConfig(PreTrainedConfig):
    model_type = "kikka_unified_text"
    keys_to_ignore_at_inference = ["past_key_values"]

    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.q_layernorm": "replicated_with_grad_allreduce",
        "layers.*.self_attn.k_layernorm": "replicated_with_grad_allreduce",
        "layers.*.self_attn.out_proj": "rowwise",

        "layers.*.feed_forward.w1": "colwise",
        "layers.*.feed_forward.w3": "colwise",
        "layers.*.feed_forward.w2": "rowwise",
    }
    base_model_ep_plan = None  # No MoE
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    vocab_size: int = 65548
    hidden_size: int = 2304
    intermediate_size: int = 9216
    num_hidden_layers: int = 30
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    hidden_activation: str = "gelu_pytorch_tanh"
    max_position_embeddings: int = 262_144
    initializer_range: float = 0.02
    rms_norm_eps: float = 0.00001
    norm_eps: float = 0.00001
    use_cache: bool = True
    pad_token_id: int | None = 0
    eos_token_id: int | list[int] | None = 1
    bos_token_id: int | None = 2
    tie_word_embeddings: bool = True
    rope_parameters: RopeParameters | dict | None = None
    conv_bias: bool = False
    conv_L_cache: int = 3
    attention_bias: bool = False
    attention_dropout: int | float | None = 0.0
    block_multiple_of: int = 256
    block_ffn_dim_multiplier: float | int = 1.0
    block_auto_adjust_ff_dim: bool = True

    sliding_window: int = 1024
    layer_types: list[str] | None = None
    final_logit_softcapping: float | None = None
    use_bidirectional_attention: Literal["all", "vision"] | None = "vision"
    num_global_key_value_heads: int | None = None
    use_double_wide_mlp: bool = False
    full_attn_idxs: list[int] | None = None

    def __post_init__(self, **kwargs):
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "default", "rope_theta": 1000000.0}
        
        if self.use_bidirectional_attention == "all":
            self.is_causal = False
            self.sliding_window = (self.sliding_window // 2) + 1  # due to fa we set exclusive bounds

        if self.layer_types is None:
            self.full_attn_idxs = (
                self.full_attn_idxs if self.full_attn_idxs is not None else list(range(self.num_hidden_layers))
            )
            self.layer_types = [
                "full_attention" if i in self.full_attn_idxs else "conv" for i in range(self.num_hidden_layers)
            ]
        else: 
            if len(self.layer_types) != self.num_hidden_layers:
                raise ValueError(
                    f"layer_types length ({len(self.layer_types)}) "
                    f"!= num_hidden_layers ({self.num_hidden_layers})"
                )
            
        super().__post_init__(**kwargs)

    def convert_rope_params_to_dict(self, **kwargs):
        # No need to handle BC for new models, because they have no old-format `rope_scaling`
        return kwargs


@strict
class KikkaUnifiedVisionConfig(PreTrainedConfig):
    model_type = "kikka_unified_vision"

    vocab_size: int = 65548
    patch_size: int = 16
    pooling_kernel_size: int = 3
    mm_embed_dim: int = 3840
    mm_posemb_size: int = 1120
    rms_norm_eps: float = 1e-6
    output_proj_dims: int = 3840
    initializer_range: float = 0.02
    mm_hidden_size: int = 3840
    mm_intermediate_size: int = 15360

    @property
    def model_patch_size(self):
        """
        Size of the merged model patches in pixels. Each merged patch has `model_patch_size² * 3`
        raw pixel channels.
        """
        return self.patch_size * self.pooling_kernel_size

    @model_patch_size.setter
    def model_patch_size(self, value):
        if value != self.patch_size * self.pooling_kernel_size:
            raise ValueError(
                f"`model_patch_size` needs to be equal to {self.patch_size = } * {self.pooling_kernel_size = }"
            )


@strict
class KikkaUnifiedConfig(PreTrainedConfig):
    model_type = "kikka_unified"
    sub_configs = {
        "text_config": KikkaUnifiedTextConfig,
        "vision_config": KikkaUnifiedVisionConfig,
        "audio_config": KikkaUnifiedAudioConfig,
    }

    text_config: KikkaUnifiedTextConfig | dict[str, Any] | None = None
    vision_config: KikkaUnifiedVisionConfig | dict[str, Any] | None = None
    audio_config: KikkaUnifiedAudioConfig | dict[str, Any] | None = None
    vocab_size: int = 65548
    boi_token_id: int | None = 498
    eoi_token_id: int | None = 499
    image_token_id: int | None = 64405
    video_token_id: int | None = 64406
    boa_token_id: int | None = 128
    eoa_token_index: int | None = 64403
    audio_token_id: int | None = 64402
    initializer_range: float | None = 0.02
    tie_word_embeddings: bool = True
    layer_types: list[str] | None = None

    def __post_init__(self, **kwargs):
        if self.text_config is None:
            self.text_config = KikkaUnifiedTextConfig()
            logger.info("text_config is None. Using default KikkaUnifiedTextConfig.")
        elif isinstance(self.text_config, dict):
            self.text_config = KikkaUnifiedTextConfig(**self.text_config)

        if self.vision_config is None:
            logger.info("vision_config is None. KikkaUnifiedModel.vision_tower will not be initialized.")
        if isinstance(self.vision_config, dict):
            self.vision_config = KikkaUnifiedVisionConfig(**self.vision_config)

        if self.audio_config is None:
            logger.info("audio_config is None. KikkaUnifiedModel.audio_tower will not be initialized.")
        if isinstance(self.audio_config, dict):
            self.audio_config = KikkaUnifiedAudioConfig(**self.audio_config)

        super().__post_init__(**kwargs)


__all__ = ["KikkaUnifiedAudioConfig", "KikkaUnifiedConfig", "KikkaUnifiedTextConfig", "KikkaUnifiedVisionConfig"]
