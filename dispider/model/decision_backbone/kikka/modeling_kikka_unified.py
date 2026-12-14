from collections.abc import Callable

import torch
from torch import nn
from torch.nn import init
import torch.nn.functional as F

from transformers import Qwen2RMSNorm

from transformers.integrations.accelerate import force_accelerate_hooks
from transformers.integrations import use_kernelized_func
from transformers.utils.import_utils import is_causal_conv1d_available, is_torchdynamo_compiling
from transformers.cache_utils import Cache, DynamicCache
from transformers.configuration_utils import PreTrainedConfig
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask, create_chunked_causal_mask, create_recurrent_attention_mask, _preprocess_mask_arguments, maybe_pad_block_sequence_ids
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import (
    TransformersKwargs,
    can_return_tuple,
    torch_compilable_check,
)
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs
from transformers.models.gemma4_unified.modeling_gemma4_unified import (
    Gemma4UnifiedAudioModelOutput,
    Gemma4UnifiedVisionModelOutput,
    Gemma4UnifiedCausalLMOutputWithPast,
    Gemma4UnifiedModelOutputWithPast,
    Gemma4UnifiedRMSNorm,
    Gemma4UnifiedTextScaledWordEmbedding,
    Gemma4UnifiedTextModelOutputWithPast,
    Gemma4UnifiedRMSNorm
)
from transformers.models.lfm2.modeling_lfm2 import Lfm2RMSNorm, Lfm2MLP, repeat_kv, apply_rotary_pos_emb, apply_mask_to_padding_states, Lfm2Attention, Lfm2RotaryEmbedding
from transformers.models.lfm2.configuration_lfm2 import Lfm2Config
from .configuration_kikka_unified import (
    KikkaUnifiedAudioConfig,
    KikkaUnifiedConfig,
    KikkaUnifiedTextConfig,
    KikkaUnifiedVisionConfig,
)

if is_causal_conv1d_available():
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update # type: ignore
else:
    causal_conv1d_fn, causal_conv1d_update = None, None

LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING = {
    "full_attention": create_causal_mask,
    "conv": create_recurrent_attention_mask,
    "sliding_attention": create_sliding_window_causal_mask,
    "chunked_attention": create_chunked_causal_mask,
    "compressed_sparse_attention": create_sliding_window_causal_mask,
    "heavily_compressed_attention": create_sliding_window_causal_mask,
    "deepseek_sparse_attention": create_causal_mask,
}
    

def create_masks_for_generate(
    config: PreTrainedConfig,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    past_key_values: Cache | None,
    position_ids: torch.Tensor | None = None,
    or_mask_function: Callable | None = None,
    and_mask_function: Callable | None = None,
    block_sequence_ids: torch.Tensor | None = None,
    **kwargs,
):
    effective_config = config.get_text_config()
    mask_kwargs = {
        "config": effective_config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "past_key_values": past_key_values,
        "position_ids": position_ids,
        "or_mask_function": or_mask_function,
        "and_mask_function": and_mask_function,
        "block_sequence_ids": block_sequence_ids,
    }
    if hasattr(effective_config, "layer_types"):
        layer_patterns = set(effective_config.layer_types)
        if len(layer_patterns) == 1:
            return LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING[next(iter(layer_patterns))](**mask_kwargs)
        causal_masks = {}
        for layer_pattern in layer_patterns:
            causal_masks[layer_pattern] = LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING[layer_pattern](**mask_kwargs)
        return causal_masks
    elif getattr(effective_config, "sliding_window", None) is not None:
        return create_sliding_window_causal_mask(**mask_kwargs)
    elif getattr(effective_config, "attention_chunk_size", None) is not None:
        return create_chunked_causal_mask(**mask_kwargs)
    return create_causal_mask(**mask_kwargs)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float | int = 0.0,
    scaling: float | None = None,
    softcap: float | None = None,
    **kwargs: Unpack[TransformersKwargs],
) -> tuple[torch.Tensor, torch.Tensor]:
    if scaling is None:
        scaling = module.head_dim**-0.5

    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling

    if softcap is not None:
        attn_weights = attn_weights / softcap
        attn_weights = torch.tanh(attn_weights)
        attn_weights = attn_weights * softcap
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    # upcast attention to fp32
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


kernel_modules = (causal_conv1d_fn, causal_conv1d_update)
is_fast_path_available = all(kernel_modules)


class Lfm2ShortConv(nn.Module):
    def __init__(self, config: Lfm2Config, layer_idx: int,):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.L_cache = config.conv_L_cache
        self.bias = config.conv_bias

        self.conv = nn.Conv1d(
            in_channels=config.hidden_size,
            out_channels=config.hidden_size,
            kernel_size=self.L_cache,
            groups=config.hidden_size,
            bias=self.bias,
            padding=self.L_cache - 1,
        )
        self.in_proj = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=self.bias)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=self.bias)
        self.layer_type = config.layer_types[layer_idx]

    def cuda_kernels_forward(
        self,
        x: torch.Tensor,
        past_key_values: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        seq_idx: torch.IntTensor | None = None,
    ):
        x = apply_mask_to_padding_states(x, attention_mask)
        BCx = self.in_proj(x).transpose(-1, -2)
        B, C, x = BCx.chunk(3, dim=-2)

        Bx = B * x

        conv_weights = self.conv.weight.view(self.conv.weight.size(0), self.conv.weight.size(2))
        if past_key_values is not None and past_key_values.has_previous_state(self.layer_idx):
            conv_out = causal_conv1d_update(
                Bx.squeeze(-1),
                past_key_values.layers[self.layer_idx].conv_states,
                conv_weights,
                self.conv.bias,
                None,
            )
            conv_out = conv_out.unsqueeze(-1)
        else:
            if past_key_values is not None:
                conv_state = nn.functional.pad(Bx, (self.L_cache - Bx.shape[-1], 0))
                conv_state = past_key_values.update_conv_state(conv_state, self.layer_idx)

            # `seq_idx` resets conv state at packed-sample boundaries; None = previous behaviour.
            conv_out = causal_conv1d_fn(Bx, conv_weights, self.conv.bias, activation=None, seq_idx=seq_idx)

        y = C * conv_out
        y = self.out_proj(y.transpose(-1, -2).contiguous())
        return y

    def slow_forward(
        self,
        x: torch.Tensor,
        past_key_values: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        seq_idx: torch.IntTensor | None = None,
    ):
        seqlen = x.shape[1]

        x = apply_mask_to_padding_states(x, attention_mask)
        BCx = self.in_proj(x).transpose(-1, -2)
        B, C, x = BCx.chunk(3, dim=-2)

        Bx = B * x #torch.Size([1, 2048, 19])

        if past_key_values is not None and past_key_values.has_previous_state(self.layer_idx):
            conv_state = past_key_values.update_conv_state(Bx, self.layer_idx) #torch.Size([1, 2048, 3])
            conv_out = torch.sum(conv_state.to(Bx.device) * self.conv.weight[:, 0, :], dim=-1) #weight torch.Size([2048, 1, 3])
            if self.bias:
                conv_out += self.conv.bias
            conv_out = conv_out.unsqueeze(-1)

        elif seq_idx is not None and x.shape[0] == 1:
            # Per-segment conv so the receptive field cannot cross packed-sample boundaries.
            if past_key_values is not None:
                conv_state = nn.functional.pad(Bx, (self.L_cache - Bx.shape[-1], 0))
                conv_state = past_key_values.update_conv_state(conv_state, self.layer_idx)

            si = seq_idx[0]
            change = (si[1:] != si[:-1]).nonzero(as_tuple=True)[0] + 1
            bounds = torch.cat([change.new_zeros(1), change, change.new_full((1,), si.numel())]).tolist()
            parts = []

            for i in range(len(bounds) - 1):
                s, e = bounds[i], bounds[i + 1]
                if e > s:
                    parts.append(self.conv(Bx[:, :, s:e])[..., : e - s])
            conv_out = torch.cat(parts, dim=-1)
        else:
            if past_key_values is not None:
                conv_state = nn.functional.pad(Bx, (self.L_cache - Bx.shape[-1], 0))
                conv_state = past_key_values.update_conv_state(conv_state, self.layer_idx)

            conv_out = self.conv(Bx)[..., :seqlen]

        y = C * conv_out
        y = y.transpose(-1, -2).contiguous()
        y = self.out_proj(y) 
        return y

    @force_accelerate_hooks("conv")
    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_values: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        seq_idx: torch.IntTensor | None = None,
    ):
        if is_fast_path_available and "cuda" in hidden_states.device.type and not is_torchdynamo_compiling():
            return self.cuda_kernels_forward(hidden_states, past_key_values, attention_mask, seq_idx=seq_idx)
        return self.slow_forward(hidden_states, past_key_values, attention_mask, seq_idx=seq_idx)


@use_kernelized_func(apply_rotary_pos_emb)
class KikkaUnifiledAttention(nn.Module):
    """
    Slim attention
    """
    def __init__(self, config: KikkaUnifiedTextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_hidden_layers = config.num_hidden_layers
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = True
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_layernorm = Lfm2RMSNorm(self.head_dim, eps=config.norm_eps)
        self.k_layernorm = Lfm2RMSNorm(self.head_dim, eps=config.norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor, 
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None, 
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_layernorm(self.q_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        key_states = self.k_layernorm(self.k_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(*hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        attn_output, _ = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        output = self.out_proj(attn_output)
        return output


class KikkaUnifiedDecoderLayer(GradientCheckpointingLayer):
    """
    Gemma4UnifiledDecoderLayerをLfm2.5ライクの処理に一部書き換え
    attentionと畳み込みを交互に通すことで計算負荷を減らす
    """
    def __init__(self, config: KikkaUnifiedTextConfig | KikkaUnifiedVisionConfig, layer_idx: int):
        super().__init__()
        # full attention and shortconv
        self.is_attention_layer = config.layer_types[layer_idx] == "full_attention"
        if self.is_attention_layer:
            self.self_attn = KikkaUnifiledAttention(config, layer_idx)
        else:
            self.conv = Lfm2ShortConv(config, layer_idx)

        self.feed_forward = Lfm2MLP(config)
        self.operator_norm = Lfm2RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ffn_norm = Lfm2RMSNorm(config.hidden_size, eps=config.norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states

        if self.is_attention_layer:
            hidden_states = self.self_attn(
                hidden_states=self.operator_norm(hidden_states),
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                **kwargs,
            )
        else:
            hidden_states = self.conv(
                hidden_states=self.operator_norm(hidden_states),
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                seq_idx=kwargs.get("seq_idx"),
            )
        hidden_states = hidden_states + residual
        hidden_states = hidden_states + self.feed_forward(self.ffn_norm(hidden_states))
        return hidden_states


class KikkaUnifiedPreTrainedModel(PreTrainedModel):
    config: KikkaUnifiedConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["KikkaUnifiedDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = None  # override
    input_modalities = ("image", "text", "video", "audio")
    _is_stateful = True

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Gemma4UnifiedTextScaledWordEmbedding):
            init.constant_(module.embed_scale, module.scalar_embed_scale)
        # elif isinstance(module, KikkaUnifiedDecoderLayer):
            # init.ones_(module.layer_scalar)
        elif isinstance(module, KikkaUnifiedVisionEmbedder):
            init.normal_(module.pos_embedding, mean=0.0, std=self.config.vision_config.initializer_range)


class KikkaUnifiedCache(DynamicCache):
    """
    Cache class for KikkaUnified(Gemma4 unified + LFM2.5)
    manage a DynamicCache for Attention, and conv_states for conv.
    """
    def __init__(self, config: KikkaUnifiedConfig, num_hidden_layers: int | None = None):
        super().__init__()
        self.conv_states: dict[int, torch.Tensor] = {}
        self.slim_trans_matrices: dict[int, torch.Tensor] = {}
        
        if config is not None:
            self._num_hidden_layers = getattr(config, "num_hidden_layers", None)
            if self._num_hidden_layers is None and hasattr(config, "get_text_config"):
                self._num_hidden_layers = config.get_text_config().num_hidden_layers
        else:
            self._num_hidden_layers = num_hidden_layers

    def update_conv_state(self, conv_states: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """
        Get and update the conv_states
        Args:
            conv_states (torch.Tensor): 
                - Prefill時: 通過させた系列全体のテンソル [B, C, L]
                - Decode時:  最新の 1 トークンのテンソル [B, C, 1]
            layer_idx (int): layer index
        Returns:
            torch.Tensor: 更新後の conv_states (直近 L_cache トークン分の状態)
        """
        # [1, B, C] or [B, L, C] の場合
        if conv_states.dim() == 3:
            if conv_states.shape[0] == 1 and conv_states.shape[2] != 1 and conv_states.shape[1] != 1:
                conv_states = conv_states.permute(1, 2, 0) # 1 が先頭に来ている場合は [B, C, 1] に並び替え
            elif conv_states.shape[1] < conv_states.shape[2] and conv_states.shape[1] != conv_states.shape[0]:
                conv_states = conv_states.transpose(-1, -2) # [B, L, C] の場合は [B, C, L] に転置

        if layer_idx not in self.conv_states:
            self.conv_states[layer_idx] = conv_states
        else:
            # Decode時: キャッシュを1ステップ左スライドし、末尾(dim=-1)に最新トークンを結合
            prev_state = self.conv_states[layer_idx]
            new_token = conv_states[..., -1:] 
            # スライド結合: [B, C, L_cache - 1] + [B, C, 1] -> [B, C, L_cache]
            self.conv_states[layer_idx] = torch.cat([prev_state[..., 1:], new_token], dim=-1)
        return self.conv_states[layer_idx]

    def has_previous_state(self, layer_idx: int | None = None) -> bool:
        """指定したレイヤーに過去のキャッシュが存在するか確認"""
        if layer_idx is None:
            return bool(self.conv_states)
        return layer_idx in self.conv_states

    def reset(self):
        super().reset()
        self.conv_states.clear()


class KikkaUnifiedTextModel(KikkaUnifiedPreTrainedModel):
    """attention_maskの作成プロセスを変更"""
    config: KikkaUnifiedTextConfig
    input_modalities = ("text",)
    _can_record_outputs = {
        "hidden_states": KikkaUnifiedDecoderLayer,
        "attentions": Lfm2Attention,
    }

    def __init__(self, config: KikkaUnifiedTextConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [KikkaUnifiedDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.rotary_emb = Lfm2RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.embedding_norm = Lfm2RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.post_init()
 
    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Gemma4UnifiedTextModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if input_ids is not None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = KikkaUnifiedCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "conv": create_recurrent_attention_mask(**mask_kwargs),
            }

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_ids=position_ids,
                past_key_values=past_key_values,
                **kwargs,
            )

        hidden_states = self.embedding_norm(hidden_states)

        return Gemma4UnifiedTextModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


class MultimodalToTextProjector(nn.Module):
    """
    multimodal to text projection-layer
    multimodal(gemma4): hidden_size=3840, intermediate_size=15360
    text(lfm2.5): hidden_size=2048, intermediate_size=12288
    """
    def __init__(
        self,
        text_config: KikkaUnifiedTextConfig,
        multimodal_config: KikkaUnifiedAudioConfig | KikkaUnifiedVisionConfig,
    ):
        super().__init__()
        self.mm_hidden_size = multimodal_config.mm_hidden_size
        self.text_hidden_size = text_config.hidden_size
        self.linear_1  = nn.Linear(self.mm_hidden_size, self.text_hidden_size, bias=True)
        self.linear_2  = nn.Linear(self.text_hidden_size, self.text_hidden_size, bias=True)
        self.act = nn.GELU()

    def init_portal_identity(self):
        nn.init.eye_(self.linear_2.weight)
        nn.init.zeros_(self.linear_2.bias)
        
    def forward(self, x: torch.Tensor):
        hidden_states = self.linear_1(x)
        hidden_states = self.act(hidden_states)
        hidden_states = self.linear_2(hidden_states)
        return hidden_states


class KikkaUnifiedVisionEmbedder(nn.Module):
    """
    オリジナルから変更無し
    """
    def __init__(self, vision_config: KikkaUnifiedVisionConfig, text_config: KikkaUnifiedTextConfig, use_conv:str):
        super().__init__()
        patch_dim = vision_config.model_patch_size**2 * 3  # 48*48*3 = 6912
        mm_embed_dim = vision_config.mm_embed_dim
        self.patch_ln1 = nn.LayerNorm(patch_dim)
        self.patch_ln2 = nn.LayerNorm(mm_embed_dim)
        self.pos_norm = nn.LayerNorm(mm_embed_dim)
        self.patch_dense = nn.Linear(patch_dim, mm_embed_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(vision_config.mm_posemb_size, 2, mm_embed_dim))
        self.multimodal_embedder = KikkaUnifiedMultimodalEmbedder(vision_config, text_config, use_conv=use_conv)

    def forward(
        self,
        pixel_values: torch.Tensor,
        image_position_ids: torch.Tensor,
        return_pre_projector: bool = False
    ) -> torch.Tensor:
        # Step 1: Patch embedding (LN → Dense → LN)
        hidden_states = self.patch_ln1(pixel_values.to(self.patch_dense.weight.dtype))
        hidden_states = self.patch_dense(hidden_states)
        hidden_states = self.patch_ln2(hidden_states)

        # Step 2: Add factorized positional embeddings + LN
        clamped = image_position_ids.clamp(min=0).long()
        valid = (image_position_ids != -1).to(self.pos_embedding.dtype).unsqueeze(-1)
        axes = torch.arange(2, device=image_position_ids.device)
        pos_embs = (self.pos_embedding[clamped, axes] * valid).sum(-2)
        hidden_states = hidden_states + pos_embs
        hidden_states = self.pos_norm(hidden_states)

        # Step 3: Base multimodal embedder (RMSNorm → Dense)
        out, width, height = self.multimodal_embedder(hidden_states, image_position_ids, return_pre_projector=return_pre_projector)
        return out, width, height


class KikkaUnifiedMultimodalEmbedder(nn.Module):
    """
    Conv2Dによる画像・映像トークン圧縮を追加
    image_grid_size(H, W)はpatch embedding後の2D patch gridサイズと一致させること
    
    Image: [B, H*W, D] -> [B, H/2 * W/2, D]
    Audio: [B, T, D]   -> [B, T/2, D]
    """
    def __init__(
        self,
        multimodal_config: KikkaUnifiedAudioConfig | KikkaUnifiedVisionConfig,
        text_config: KikkaUnifiedTextConfig,
        use_conv: str,
    ):
        super().__init__()
        self.use_conv = use_conv
        self.eps = multimodal_config.rms_norm_eps
        self.pooling_kernel_size = multimodal_config.pooling_kernel_size

        self.multimodal_hidden_size = multimodal_config.output_proj_dims
        self.text_hidden_size = multimodal_config.mm_hidden_size

        # (3840, 3840)
        self.embedding_projection = nn.Linear(self.multimodal_hidden_size, self.text_hidden_size, bias=False)
        self.embedding_pre_projection_norm = Gemma4UnifiedRMSNorm(self.multimodal_hidden_size, eps=self.eps, with_scale=False)
        self.projector = MultimodalToTextProjector(text_config=text_config, multimodal_config=multimodal_config)

        # conv settings
        if self.use_conv == "image" or self.use_conv == "video":
            self.image_conv = nn.Sequential(
                # depthwise spatial mixing
                nn.Conv2d(self.multimodal_hidden_size, self.multimodal_hidden_size, kernel_size=3, stride=1, padding=1, groups=self.multimodal_hidden_size, bias=False,),
                nn.GELU(),
                # pointwise channel mixing
                nn.Conv2d(self.multimodal_hidden_size, self.multimodal_hidden_size, kernel_size=1, stride=1, padding=0, bias=False,),
                nn.GELU(),
                # spatial downsampling
                nn.Conv2d(self.multimodal_hidden_size, self.multimodal_hidden_size, kernel_size=2, stride=2, padding=0, groups=self.multimodal_hidden_size, bias=False,)
            )
            self.image_conv_output_norm = nn.RMSNorm(
                self.multimodal_hidden_size,
                eps=1e-6,
            )
        elif self.use_conv == "audio":
            self.audio_conv = nn.Sequential(
                nn.Conv1d(self.multimodal_hidden_size, self.multimodal_hidden_size, kernel_size=3, stride=1, padding=1, groups=self.multimodal_hidden_size, bias=False),
                nn.GELU(),
                nn.Conv1d(self.multimodal_hidden_size, self.multimodal_hidden_size, kernel_size=1, stride=1, padding=0, bias=False),
                nn.GELU(),
                nn.Conv1d(self.multimodal_hidden_size, self.multimodal_hidden_size, kernel_size=2, stride=2, padding=0, groups=self.multimodal_hidden_size, bias=False,)
            )
            self.audio_conv_output_norm = nn.RMSNorm(
                self.multimodal_hidden_size,
                eps=1e-6,
            )

    def _build_image_grid_batch(self, x: torch.Tensor, positions: torch.Tensor,):
        B, _, D = x.shape
        valid = (positions != -1).all(dim=-1)

        # batch内最大gridサイズ
        ys = positions[..., 1].clamp(min=0).long()
        xs = positions[..., 0].clamp(min=0).long()
        height = int(ys.max().item()) + 1
        width = int(xs.max().item()) + 1

        # [B, H, W, D]
        grid = x.new_zeros(B, height * width, D)

        # 2D position -> flat index
        flat_idx = ys * width + xs

        # invalid tokenは0にする
        x_masked = x * valid.unsqueeze(-1).to(x.dtype)

        # [B, L, D] -> [B, H*W, D]
        grid.scatter_add_(
            1,
            flat_idx.unsqueeze(-1).expand(-1, -1, D),
            x_masked,
        )
        # [B, H*W, D] -> [B, D, H, W]
        grid = grid.view(B, height, width, D)
        grid = grid.permute(0, 3, 1, 2).contiguous()
        return grid, width, height

    def build_image_valid_mask(self, grid_sizes: torch.Tensor, out_h: torch.Tensor, out_w: torch.Tensor, device):
        """
        grid_sizes: image_convに入力する前の各画像のグリッドサイズ
        """
        batch_size = len(grid_sizes)
        mask = torch.zeros(batch_size, out_h//2, out_w//2, dtype=torch.bool, device=device,)
        
        # for i, grid_tensor in enumerate(grid_sizes):
        for i in range(grid_sizes.shape[0]):
            valid_h = grid_sizes.shape[2] // 2
            valid_w = grid_sizes.shape[3] // 2
            mask[i, :valid_h, :valid_w] = True
        return mask.flatten(1)

    def forward(
        self,
        inputs_embeds:torch.Tensor,
        image_position_ids: torch.Tensor=None,
        input_features_mask: torch.Tensor = None,
        return_pre_projector: bool = False,
    ) -> torch.Tensor:
        if (target_dtype := self.embedding_projection.weight.dtype).is_floating_point:
            inputs_embeds = inputs_embeds.to(target_dtype)
        embs_normed = self.embedding_pre_projection_norm(inputs_embeds)

        if self.use_conv == "image" or self.use_conv == "video":
            if image_position_ids is None:
                raise ValueError("image_position_ids is required for image compression.")

            # grid
            B, _, D = embs_normed.shape
            grid_size, width, height = self._build_image_grid_batch(embs_normed, positions=image_position_ids)
            grid = self.image_conv(grid_size)

            grid = grid.permute(0, 2, 3, 1).contiguous() # [B, D, H/2, W/2]
            embs_normed = grid.reshape(B, -1, D) # [B, H/2 * W/2, D]

            embs_normed = self.image_conv_output_norm(embs_normed)
            embs_normed = self.embedding_projection(embs_normed)

            if return_pre_projector:
                valid_mask = self.build_image_valid_mask(
                    grid_sizes=grid_size, out_h=height, out_w=width, device=embs_normed.device
                )
                return embs_normed[valid_mask], width, height
            else:
                embs_normed = self.projector(embs_normed)
                return embs_normed, width, height
                
        elif self.use_conv == "audio":
            # input_features_mask
            if input_features_mask is not None:
                assert input_features_mask.shape == embs_normed.shape[:2]
                embs_normed = embs_normed.masked_fill(~input_features_mask.bool().unsqueeze(-1), 0.0,)

            # 変形：[B, T, D] -> [B, D, T]
            embs_normed = embs_normed.transpose(1, 2).contiguous()
            # 時間を圧縮：[B, D, T] -> [B, D, T/2]
            embs_normed = self.audio_conv(embs_normed)
            # 戻す：[B, D, T/2] -> [B, T/2, D]
            embs_normed = embs_normed.transpose(1, 2).contiguous()

            embs_normed = self.audio_conv_output_norm(embs_normed)
            embs_normed = self.embedding_projection(embs_normed)

            if return_pre_projector:
                return embs_normed
            else:
                return self.projector(embs_normed)


def get_block_sequence_ids_for_mask(mm_token_type_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
    mm_token_type_ids = mm_token_type_ids.to(device)
    is_vision = (mm_token_type_ids == 1) | (mm_token_type_ids == 2)
    is_prev_vision = torch.roll(is_vision, shifts=1, dims=-1)
    is_prev_vision[..., 0] = False
    new_vision_starts = is_vision & ~is_prev_vision
    vision_group_ids = torch.cumsum(new_vision_starts.int(), dim=1) - 1
    block_sequence_ids = torch.where(is_vision, vision_group_ids, -1)
    return block_sequence_ids
  

class KikkaUnifiedModel(KikkaUnifiedPreTrainedModel):
    accepts_loss_kwargs = False
    """
    マルチモーダル入力部の処理をforkを使用した並列処理に変更
    decoder layerに入れるcausal maskをLFM2.5ライクDecoderLayerに合うように一部変更
    """

    def __init__(self, config: KikkaUnifiedConfig):
        super().__init__(config)
        self.vocab_size = config.text_config.vocab_size
        language_model = KikkaUnifiedTextModel(config=config.text_config)
        self.language_model = language_model

        if config.vision_config is not None:
            self.embed_vision = KikkaUnifiedVisionEmbedder(config.vision_config, config.text_config, use_conv="image")
            # self.embed_vision.multimodal_embedder.projector.init_portal_identity()
            
            self.video_temporal_conv = nn.Sequential(
                nn.Conv1d(config.text_config.hidden_size, config.text_config.hidden_size, kernel_size=3, stride=1, padding=1, groups=config.text_config.hidden_size, bias=False,),
                nn.GELU(),
                nn.Conv1d(config.text_config.hidden_size, config.text_config.hidden_size, kernel_size=1, stride=1, padding=0, bias=False,),
                nn.GELU(),
                nn.Conv1d(config.text_config.hidden_size, config.text_config.hidden_size, kernel_size=2, stride=2, padding=0, groups=config.text_config.hidden_size, bias=False,),
            )

        if config.audio_config is not None:
            self.embed_audio = KikkaUnifiedMultimodalEmbedder(config.audio_config, config.text_config, use_conv="audio")
            # self.embed_audio.projector.init_portal_identity()
            
        self.post_init()

    def downsample_audio_mask(self, audio_mask: torch.Tensor, stride:int=2,):
        # [B, T] -> [B, 1, T]
        mask = audio_mask.bool()
        mask = mask.unsqueeze(1).float()
        # Conv1d(kernel_size=2, stride=2)と対応
        mask = F.avg_pool1d(
            mask,
            kernel_size=2,
            stride=2,
            padding=0,
        )
        # 2トークンとも有効な場合のみTrue
        return mask.squeeze(1) == 1.0

    @can_return_tuple
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_position_ids: torch.LongTensor | None = None,
        return_pre_projector: bool = False,
        **kwargs,
    ) -> Gemma4UnifiedVisionModelOutput:
        if image_position_ids is None:
            raise ValueError("image_position_ids is required for image features.")
        
        vision_outputs, width, height = self.embed_vision(pixel_values, image_position_ids, return_pre_projector=return_pre_projector)

        if return_pre_projector==False:
            compressed_height = height // 2
            compressed_width = width // 2

            B, _, D = vision_outputs.shape
            vision_outputs = vision_outputs.reshape(B, compressed_height, compressed_width, D)
            valid = (image_position_ids != -1).all(dim=-1)

            features = []
            for i in range(B):
                pos = image_position_ids[i][valid[i]]
                h = int(pos[:, 1].max().item()) + 1
                w = int(pos[:, 0].max().item()) + 1
                # 画像ごとの圧縮後の有効領域
                h2 = h // 2
                w2 = w // 2
                image_feature = vision_outputs[i, :h2, :w2, :]
                image_feature = image_feature.reshape(-1, D)
                features.append(image_feature)
            vision_outputs = torch.cat(features, dim=0)

        return Gemma4UnifiedVisionModelOutput(
            pooler_output=vision_outputs,
        )

    @can_return_tuple
    def get_audio_features(
        self,
        input_features: torch.Tensor,
        input_features_mask: torch.Tensor | None = None,
        return_pre_projector: bool = False,
        **kwargs,
    ) -> Gemma4UnifiedAudioModelOutput:
        if self.embed_audio is None:
            raise ValueError(
                "Audio features were requested, but the model was initialized without an audio_config. "
                "Cannot process audio without an audio embedder."
            )

        if input_features_mask is None:
            raise ValueError("input_features_mask is required.")

        audio_outputs = self.embed_audio(inputs_embeds=input_features, input_features_mask=input_features_mask, return_pre_projector=return_pre_projector)
        compressed_mask = self.downsample_audio_mask(input_features_mask).to(audio_outputs.device)

        assert compressed_mask.shape == audio_outputs.shape[:2], (
            f"Mask shape {compressed_mask.shape} "
            f"does not match audio shape {audio_outputs.shape}"
        )

        if return_pre_projector:
            audio_outputs = audio_outputs[compressed_mask]
        
        return Gemma4UnifiedAudioModelOutput(
            pooler_output=audio_outputs,
            attention_mask=compressed_mask
        )
    
    @can_return_tuple
    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_position_ids: torch.LongTensor | None = None,
        return_pre_projector: bool = False,
        **kwargs,
    ) -> Gemma4UnifiedVisionModelOutput:
        if video_position_ids is None:
            raise ValueError("video_position_ids is required for video features.")

        B_video, T = pixel_values_videos.shape[:2]

        pixel_values_videos = pixel_values_videos.flatten(0, 1)
        video_position_ids = video_position_ids.flatten(0, 1)

        ## 縦横圧縮
        vision_outputs, width, height = self.embed_vision(
            pixel_values_videos,
            video_position_ids,
            return_pre_projector=return_pre_projector
        )

        L = vision_outputs.shape[1]
        D = vision_outputs.shape[2]

        # [B*T, L, D] -> [B, L, D, T]
        vision_outputs = vision_outputs.view(B_video, T, L, D).permute(0, 2, 3, 1).contiguous()
        # [B, L, D, T] -> [B*L, D, T] (for conv1d)
        vision_outputs = vision_outputs.view(B_video * L, D, T)

        ## 時間圧縮 ## 
        # [L, D, B] -> [L, D, B/2]
        vision_outputs = self.video_temporal_conv(vision_outputs)

        # [B*L, D, T//2] -> [B, L, D, T//2]
        vision_outputs = vision_outputs.view(B_video, L, D, vision_outputs.shape[-1])
        vision_outputs = vision_outputs.permute(0, 3, 1, 2).contiguous()

        ##  position ids
        compressed_height = height // 2
        compressed_width = width // 2
        compressed_length = compressed_height * compressed_width

        vision_outputs = vision_outputs[:, :, :compressed_length]

        # [B, T, L, D] -> [B*T*L, D]
        vision_outputs = vision_outputs.reshape(-1, D)
        return Gemma4UnifiedVisionModelOutput(
            pooler_output=vision_outputs,
        )

    @merge_with_config_defaults
    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        input_features: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        image_position_ids: torch.LongTensor | None = None,
        video_position_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Gemma4UnifiedModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        image_mask, video_mask, audio_mask = self.get_placeholder_mask(input_ids, inputs_embeds)
        multimodal_mask = image_mask | video_mask | audio_mask

        llm_input_ids = None
        if inputs_embeds is None:
            llm_input_ids = input_ids.clone()
            llm_input_ids = torch.where(multimodal_mask, self.config.text_config.pad_token_id, llm_input_ids)
            inputs_embeds = self.get_input_embeddings()(llm_input_ids)

        # Merge text and images
        if pixel_values is not None:
            image_features = self.get_image_features(
                pixel_values=pixel_values, 
                image_position_ids=image_position_ids, 
                return_dict=True
            )
            image_features = image_features["pooler_output"]
            image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
            n_image_tokens = image_mask.sum()
            image_mask = image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            torch_compilable_check(
                inputs_embeds[image_mask].numel() == image_features.numel(),
                f"Image features and image tokens do not match, tokens: {n_image_tokens}, features:"
                f" {image_features.shape[0]}",
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask.to(inputs_embeds.device), image_features)

        if pixel_values_videos is not None:
            video_features = self.get_video_features(
                pixel_values=pixel_values_videos, 
                image_position_ids=video_position_ids, 
                return_dict=True
            )
            video_features = video_features["pooler_output"]
            video_features = video_features.to(inputs_embeds.device, inputs_embeds.dtype)
            n_video_tokens = video_mask.sum()
            video_mask = video_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            torch_compilable_check(
                inputs_embeds[video_mask].numel() == video_features.numel(),
                f"Video features and video tokens do not match, tokens: {n_video_tokens}, features:"
                f" {video_features.shape[0]}",
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask.to(inputs_embeds.device), video_features)

        # Merge text and audio
        if input_features is not None:
            audio_output = self.get_audio_features(
                input_features=input_features,
                input_features_mask=input_features_mask,
                return_dict=True
            )
            audio_features = audio_output["pooler_output"].to(inputs_embeds.device, inputs_embeds.dtype)
            audio_mask_from_encoder = audio_output["attention_mask"]  # True = valid
            # error check
            placeholder_counts = audio_mask.sum(dim=1)
            feature_counts = audio_mask_from_encoder.sum(dim=1).to(placeholder_counts.device)
            if not torch.equal(placeholder_counts, feature_counts):
                raise ValueError(
                    "Audio token count mismatch per sample!\n"
                    f"Placeholders: {placeholder_counts.tolist()}\n"
                    f"Features: {feature_counts.tolist()}"
                )
            audio_features = audio_features[audio_mask_from_encoder.to(audio_features.device)]
            n_audio_tokens = audio_mask.sum()
            audio_mask = audio_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
    
            torch_compilable_check(
                inputs_embeds[audio_mask].numel() == audio_features.numel(),
                f"Audio features and audio tokens do not match, tokens: {n_audio_tokens}, features:"
                f" {audio_features.shape[0] * audio_features.shape[1]}",
            )
            inputs_embeds = inputs_embeds.masked_scatter(audio_mask.to(inputs_embeds.device), audio_features)

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config.get_text_config(),
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            if self.config.get_text_config().use_bidirectional_attention == "vision":
                block_sequence_ids = torch.full([*inputs_embeds.size()[:-1]], -1, device=inputs_embeds.device)
                if mm_token_type_ids is not None:
                    block_sequence_ids = get_block_sequence_ids_for_mask(mm_token_type_ids, device=inputs_embeds.device)
                mask_kwargs["block_sequence_ids"] = block_sequence_ids

            causal_mask_mapping = create_masks_for_generate(**mask_kwargs)

        outputs = self.language_model(
            attention_mask=causal_mask_mapping,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )

        return Gemma4UnifiedModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=image_features if pixel_values is not None else None,
            audio_hidden_states=audio_features if input_features is not None else None,
            # shared_kv_states=outputs.shared_kv_states,
        )

    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
    ) -> tuple[torch.BoolTensor, torch.BoolTensor, torch.BoolTensor]:
        if input_ids is not None:
            special_image_mask = input_ids == self.config.image_token_id
            special_video_mask = input_ids == self.config.video_token_id
            special_audio_mask = input_ids == self.config.audio_token_id
        else:
            special_image_mask = (
                inputs_embeds == self.get_input_embeddings()(
                    torch.tensor(self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            ).all(-1)
            special_video_mask = (
                inputs_embeds == self.get_input_embeddings()(
                    torch.tensor(self.config.video_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            ).all(-1)
            special_audio_mask = (
                inputs_embeds == self.get_input_embeddings()(
                    torch.tensor(self.config.audio_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            ).all(-1)
        return special_image_mask, special_video_mask, special_audio_mask


def create_masks_for_vision_model(
    config: PreTrainedConfig,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    past_key_values: Cache | None,
    position_ids: torch.Tensor | None,
    block_sequence_ids: torch.Tensor,
) -> dict:
    """Create full_attention and sliding_attention masks with correct composition.

    For global (full attention) layers:  causal only (no bidirectional)
    For local (sliding window) layers:  AND(sliding_window, OR(causal, blockwise))

    Unlike Gemma 3 (which applies bidirectional attention on all layers), Gemma 4
    explicitly disables bidirectional attention on global attention layers.
    """
    mask_kwargs = {
        "config": config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "past_key_values": past_key_values,
        "position_ids": position_ids,
    }
    full_mask = create_causal_mask(**mask_kwargs)
    conv_mask = create_recurrent_attention_mask(**mask_kwargs)

    return {
        "full_attention": full_mask,
        "conv": conv_mask,
    }


class KikkaUnifiedForConditionalGeneration(KikkaUnifiedPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    accepts_loss_kwargs = False
    base_model_prefix = "model"

    def __init__(self, config: KikkaUnifiedConfig):
        super().__init__(config)
        self.vocab_size = config.text_config.vocab_size
        self.model = KikkaUnifiedModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.num_hidden_layers = config.text_config.num_hidden_layers
        self.conv_L_cache = config.text_config.conv_L_cache

        self.post_init()

        if self.model.embed_vision is not None:
            self.model.embed_vision.multimodal_embedder.projector.init_portal_identity()

        if self.model.embed_audio is not None:
            self.model.embed_audio.projector.init_portal_identity()

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.language_model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_position_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        return self.model.get_image_features(pixel_values, image_position_ids, **kwargs)

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        input_features: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        image_position_ids: torch.LongTensor | None = None,
        video_position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Gemma4UnifiedCausalLMOutputWithPast:

        outputs: Gemma4UnifiedTextModelOutputWithPast = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            input_features=input_features,
            attention_mask=attention_mask,
            input_features_mask=input_features_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            mm_token_type_ids=mm_token_type_ids,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            image_position_ids=image_position_ids,
            video_position_ids=video_position_ids,
            return_dict=True,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        
        if (final_logit_softcapping := self.config.get_text_config().final_logit_softcapping) is not None:
            logits = logits / final_logit_softcapping
            logits = torch.tanh(logits)
            logits = logits * final_logit_softcapping

        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, self.vocab_size, **kwargs)

        return Gemma4UnifiedCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=outputs.image_hidden_states,
            audio_hidden_states=outputs.audio_hidden_states,
            # shared_kv_states=outputs.shared_kv_states,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        inputs_embeds=None,
        position_ids=None,
        pixel_values=None,
        pixel_values_videos=None,
        input_features=None,
        attention_mask=None,
        input_features_mask=None,
        token_type_ids=None,
        use_cache=True,
        logits_to_keep=None,
        labels=None,
        is_first_iteration=False,
        **kwargs,
    ):
        # Overwritten -- custom `position_ids` and `pixel_values` handling
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            token_type_ids=token_type_ids,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )

        # If we're in cached decoding stage, multimodal inputs are already cached and can be dropped
        if is_first_iteration or not use_cache:
            model_inputs["pixel_values"] = pixel_values
            model_inputs["pixel_values_videos"] = pixel_values_videos
            model_inputs["input_features"] = input_features
            model_inputs["input_features_mask"] = input_features_mask
        else:
            # Don't pass to not apply bidirectional mask on top
            model_inputs["mm_token_type_ids"] = None

        return model_inputs

    @staticmethod
    def create_masks_for_generate(
        config: PreTrainedConfig,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None,
        position_ids: torch.Tensor | None,
        mm_token_type_ids: torch.Tensor | None = None,
        is_first_iteration: bool | None = False,
        **kwargs,
    ) -> dict:
        mask_kwargs = {
            "config": config.get_text_config(),
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "position_ids": position_ids,
        }

        text_config = config.get_text_config()
        use_bidir = getattr(text_config, "use_bidirectional_attention", None) == "vision"

        if use_bidir and mm_token_type_ids is not None:
            block_sequence_ids = get_block_sequence_ids_for_mask(mm_token_type_ids, device=inputs_embeds.device)
            return create_masks_for_vision_model(
                block_sequence_ids=block_sequence_ids,
                **mask_kwargs,
            )

        return create_masks_for_generate(**mask_kwargs)


__all__ = [
    "KikkaUnifiedForConditionalGeneration",
    "KikkaUnifiedPreTrainedModel",
]