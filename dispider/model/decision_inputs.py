from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
import math
import torch
from ..constants import IMAGE_TOKEN_INDEX, AUDIO_TOKEN_INDEX
from ..indicator_tokens import IMAGE_INDICATOR_INDEX, TIME_INDICATOR_INDEX, AUDIO_INDICATOR_INDEX
from .perception import build_perception
from .projectors import build_vision_projector, build_audio_projector


class KikkaImageAdapter:
    """encoder-freeモデル用の画像特徴量処理関数"""
    def __init__(self, kikka_model, processor):
        self.model = kikka_model
        self.processor = processor

    @torch.no_grad()
    def encode(self, images):
        if type(images) != list:
            images = [images]
        inputs = self.processor(images=images, return_tensors="pt",)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        features = self.model.get_image_features(**inputs)
        return features


class KikkaAudioAdapter:
    """encoder-freeモデル用の音声特徴量処理関数"""
    def __init__(self, kikka_model, processor):
        self.model = kikka_model
        self.processor = processor

    @torch.no_grad()
    def encode(self, audio_waveforms, sample_rate:int=16000):
        if type(audio_waveforms) != list:
            audio_waveforms = [audio_waveforms]
        inputs = self.processor(audio_waveforms, sampling_rate=sample_rate, return_tensors="pt",)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        features = self.model.get_audio_features(**inputs)
        return features


def _encode_in_chunks(
    images: torch.Tensor,
    encoder: Callable[[torch.Tensor], torch.Tensor],
    block_size: int = 16,
) -> torch.Tensor:
    features = [
        encoder(images[start : start + block_size])
        for start in range(0, images.shape[0], block_size)
    ]
    output = torch.cat(features, dim=0)
    if output.shape[0] != images.shape[0]:
        raise RuntimeError("Perception changed the frame batch size")
    return output


def _split_text_segments(input_ids, indicators, embed_tokens):
    """
    IMAGE_TOKEN_INDEX / AUDIO_TOKEN_INDEX を境界として、
    入力列をテキスト区間に分割する。

    Returns:
        text_embeddings:
            特殊トークンを除いたテキスト埋め込みのリスト

        indicator_segments:
            各テキスト区間に対応する indicator のリスト

        special_tokens:
            (position, token_id) のリスト。
            position は元の input_ids における位置。
    """
    if input_ids.ndim != 1 or indicators.ndim != 1:
        raise ValueError("input_ids and indicators must be 1D tensors")

    if input_ids.shape != indicators.shape:
        raise ValueError("input_ids and indicators must have the same shape")

    special_tokens = []

    for token_id in (IMAGE_TOKEN_INDEX, AUDIO_TOKEN_INDEX):
        positions = torch.where(input_ids == token_id)[0].tolist()
        special_tokens.extend((position, token_id) for position in positions)
        
    special_tokens.sort(key=lambda item: item[0])

    boundaries = (
        [-1]
        + [position for position, _ in special_tokens]
        + [input_ids.shape[0]]
    )

    id_segments, indicator_segments = [], []
    for start, end in zip(boundaries, boundaries[1:]):
        id_segments.append(input_ids[start + 1 : end])
        indicator_segments.append(indicators[start + 1 : end])

    text_embeddings = [embed_tokens(segment) for segment in id_segments]
    return text_embeddings, indicator_segments, special_tokens


def _memory_slot_count(projector, image_features: torch.Tensor) -> int:
    """ 
    1つの映像クリップに対して何個のMemory token（特徴量の格納位置）が必要になるかを決める
    音声はまだ未対応
    """
    pool_num = projector.pool_num
    frame_width = projector.resolution + pool_num
    
    if (image_features.shape[0] - 1) % frame_width:
        raise ValueError("Projected clip tokens do not m atch the pool layout")
    count = (image_features.shape[0] - 1) // frame_width * pool_num

    if count < 1:
        raise ValueError("Projected clips contain no Decision memory slots")
    return count


def _audio_memory_slot_count(
    projector,
    audio_features: torch.Tensor,
) -> int:
    """
    1つの音声クリップに対するMemory slot数を取得する。
    AudioPoolingの出力はすべてPooling token。
    """
    count = projector.output_tokens

    if audio_features.shape[0] != count:
        raise ValueError(
            "Audio features do not match AudioPooling output_tokens"
        )
    return count


def _build_image_indicators(
    image_features: torch.Tensor,
    projector,
    reference_indicator: torch.Tensor,
    ):
    image_indicators = torch.full(
        (image_features.shape[0],),
        2,
        device=reference_indicator.device,
        dtype=reference_indicator.dtype,
    )
    memory_slots = _memory_slot_count(projector, image_features)
    image_indicators[-memory_slots-1:-1] = IMAGE_INDICATOR_INDEX
    image_indicators[-1] = TIME_INDICATOR_INDEX
    return image_indicators


def _build_audio_indicators(
    audio_features: torch.Tensor,
    projector,
    reference_indicators: torch.Tensor,
):
    audio_indicators = torch.full(
        (audio_features.shape[0],),
        2,
        device=reference_indicators.device,
        dtype=reference_indicators.dtype,
    )
    memory_slots = _audio_memory_slot_count(projector, audio_features)
    audio_indicators[-memory_slots:] = AUDIO_INDICATOR_INDEX
    return audio_indicators


def _interleave_text_multimodal(
    text_embeddings: Sequence[torch.Tensor],
    text_indicators: Sequence[torch.Tensor],
    special_tokens: Sequence[tuple[int, int]],
    image_features: Sequence[torch.Tensor],
    image_index: int,
    audio_features: Sequence[torch.Tensor],
    audio_index: int,
    vision_projector,
    audio_projector,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """
    映像と音声に対応させた_interleave_text_and_images
    映像と音声ごとに別々のindicatorを使って計算している

    仕様：
        ① 次のテキスト区間を追加
        ② special_tokensから次の特殊トークンを確認
        ③ IMAGEなら画像特徴量、AUDIOなら音声特徴量を追加
        ④ 最後のテキスト区間を追加
    """
    output_embeddings = []
    output_indicators = []

    if len(text_embeddings) != len(special_tokens) + 1:
        raise ValueError("Text segments and special tokens do not match")

    for index, (position, token_id) in enumerate(special_tokens):
        # 特殊トークンより前のテキストを追加
        output_embeddings.append(text_embeddings[index])
        output_indicators.append(text_indicators[index])

        if token_id == IMAGE_TOKEN_INDEX:
            current_features = image_features[image_index]
            image_index += 1

            feature_indicators = _build_image_indicators(
                current_features,
                vision_projector,
                text_indicators[index],
            )

        elif token_id == AUDIO_TOKEN_INDEX:
            current_features = audio_features[audio_index]
            audio_index += 1

            feature_indicators = _build_audio_indicators(
                current_features,
                audio_projector,
                text_indicators[index],
            )
        else:
            raise ValueError(f"Unknown special token: {token_id}")

        output_embeddings.append(current_features)
        output_indicators.append(feature_indicators)

    # 最後のテキスト区間
    output_embeddings.append(text_embeddings[-1])
    output_indicators.append(text_indicators[-1])

    return (
        torch.cat(output_embeddings, dim=0),
        torch.cat(output_indicators, dim=0),
        image_index,
        audio_index,
    )


def _interleave_text_and_images(
    text_embeddings: Sequence[torch.Tensor],
    text_indicators: Sequence[torch.Tensor],
    image_features: Sequence[torch.Tensor],
    image_index: int,
    projector,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """オリジナル版"""
    output_embeddings = []
    output_indicators = []
    num_images = len(text_embeddings) - 1
    for index in range(num_images + 1):
        output_embeddings.append(text_embeddings[index])
        output_indicators.append(text_indicators[index])
        if index == num_images:
            continue
        current_image = image_features[image_index]
        image_index += 1
        output_embeddings.append(current_image)
        image_indicators = torch.full(
            (current_image.shape[0],),
            2,
            device=text_indicators[index].device,
            dtype=text_indicators[index].dtype,
        )
        memory_slots = _memory_slot_count(projector, current_image)
        image_indicators[-memory_slots - 1 : -1] = IMAGE_INDICATOR_INDEX
        image_indicators[-1] = TIME_INDICATOR_INDEX
        output_indicators.append(image_indicators)
    return (
        torch.cat(output_embeddings),
        torch.cat(output_indicators),
        image_index,
    )


def _pad_multimodal_batch(
    embeddings: Sequence[torch.Tensor],
    indicators: Sequence[torch.Tensor],
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    padding_side: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_length = max(item.shape[0] for item in embeddings)
    batch_size = len(embeddings)
    padded_embeddings = []
    padded_indicators = torch.zeros(
        (batch_size, max_length),
        dtype=indicators[0].dtype,
        device=indicators[0].device,
    )
    padded_attention = torch.zeros(
        (batch_size, max_length),
        dtype=attention_mask.dtype,
        device=attention_mask.device,
    )
    padded_positions = torch.zeros(
        (batch_size, max_length),
        dtype=position_ids.dtype,
        device=position_ids.device,
    )

    for index, (current_embeddings, current_indicators) in enumerate(zip(embeddings, indicators)):
        current_length = current_embeddings.shape[0]
        padding = torch.zeros(
            (max_length - current_length, current_embeddings.shape[1]),
            dtype=current_embeddings.dtype,
            device=current_embeddings.device,
        )
        positions = torch.arange(
            current_length,
            dtype=position_ids.dtype,
            device=position_ids.device,
        )
        if padding_side == "left":
            padded_embeddings.append(torch.cat((padding, current_embeddings), dim=0))
            destination = (
                slice(-current_length, None) if current_length else slice(0, 0)
            )
        else:
            padded_embeddings.append(torch.cat((current_embeddings, padding), dim=0))
            destination = slice(0, current_length)
        padded_indicators[index, destination] = current_indicators
        padded_attention[index, destination] = True
        padded_positions[index, destination] = positions

    return (
        torch.stack(padded_embeddings, dim=0),
        padded_indicators,
        padded_attention,
        padded_positions,
    )


class DecisionModelMixin:
    def __init__(self, config):
        super().__init__(config)
        # vision系
        if hasattr(config, "perception_vision_tower"):
            self.vision_tower = build_perception(config)
            self.mm_projector = build_vision_projector(config)
        # audio系
        if hasattr(config, "perception_audio_tower"):
            self.audio_tower = build_perception(config)
            self.mm_projector_audio = build_audio_projector(config)

    def get_vision_tower(self):
        return getattr(self, "vision_tower", None)

    def get_audio_tower(self):
        return getattr(self, "audio_tower", None)


class DecisionInputsMixin(ABC):
    @abstractmethod
    def get_model(self):
        raise NotImplementedError

    def get_vision_tower(self, images):
        vision_adapter = KikkaImageAdapter(kikka_model=self.get_model(), processor=self.processor)
        return vision_adapter.encode(images)

    def get_audio_tower(self, audio_waveforms, sample_rate):
        audio_adapter = KikkaAudioAdapter(kikka_model=self.get_model(), processor=self.processor)
        return audio_adapter.encode(audio_waveforms, sample_rate)

    def _mix_spatial_tokens(self, features):
        """
        [H, W, C] -> spatial mixing -> [H/2, W/2, 4C]
        という仕組みなので恐らく音声部には不必要
        """
        batch, tokens, channels = features.shape
        height = math.isqrt(tokens)
        if height * height != tokens or height % 2:
            raise ValueError("Perception patch tokens must form an even square grid")
        features = (
            features.view(batch, height // 2, 2, height // 2, 2, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .contiguous()
        ) 
        return features.view(batch, tokens // 4, 4 * channels).contiguous()

    def _encode_clips(self, images):
        if not isinstance(images, torch.Tensor) or images.ndim != 5:
            raise ValueError("Decision expects clips shaped [batch, frames, C, H, W]")
        
        frames = images.view(-1, *images.shape[2:])

        encoded = _encode_in_chunks(
            frames, 
            lambda chunk: self.get_vision_tower(chunk),
        )
        encoded = self._mix_spatial_tokens(encoded)
        encoded = encoded.view(
            images.shape[0],
            images.shape[1] * encoded.shape[1],
            encoded.shape[2],
        )

        clip_features = [item.to(self.device) for item in encoded]
        projected = self.get_model().mm_projector(encoded)
        return clip_features, [item.to(self.device) for item in projected]

    def _encode_audio(self, audio_waveforms, sample_rate):
        """
        _encode_clipsの音声版
        音声特徴量とprojectorに通した特徴量を返す
        """
        audio_features = self.get_audio_tower(audio_waveforms, sample_rate)
        projected = self.get_model().mm_projector_audio(audio_features)
        audio_features = [item.to(self.device) for item in audio_features]
        projected = [item.to(self.device) for item in projected]
        return audio_features, projected

    def prepare_inference_inputs(
        self,
        input_ids,
        position_ids,
        attention_mask,
        question_ids,
        question_mask,
        past_key_values,
        images,
        audios,
        sample_rate,
        answer_token,
        todo_token,
    ):
        # get tokens
        question_embeds = self.get_model().embed_tokens(question_ids)
        answer_embed = self.get_model().embed_tokens(answer_token)
        todo_embed = self.get_model().embed_tokens(todo_token)

        # get features
        clip_features, image_projected = self._encode_clips(images)
        audio_features, audio_projected = self._encode_audio(audios, sample_rate)

        # position and attention_mask
        original_positions = position_ids
        original_attention = attention_mask

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()

        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], dtype=torch.long, device=input_ids.device)

        indicators = torch.zeros_like(input_ids)
        input_ids = [tokens[mask] for tokens, mask in zip(input_ids, attention_mask)]
        indicators = [roles[mask] for roles, mask in zip(indicators, attention_mask)]

        input_embeddings = []
        output_indicators = []
        image_index = 0
        audio_index = 0
        
        for tokens, roles, current_image, current_audio in zip(input_ids, indicators, image_projected, audio_projected):
            has_image = torch.any(tokens == IMAGE_TOKEN_INDEX)
            has_audio = torch.any(tokens == AUDIO_TOKEN_INDEX)
                        
            if not has_image and not has_audio:
                text = self.get_model().embed_tokens(tokens)
                input_embeddings.append(text)
                output_indicators.append(roles)
                continue

            text_embeddings, text_indicators, special_tokens = _split_text_segments(
                tokens,
                roles,
                self.get_model().embed_tokens,
            )
            embeddings, current_indicators, image_index, audio_index = _interleave_text_multimodal(
                text_embeddings=text_embeddings,
                text_indicators=text_indicators,
                special_tokens=special_tokens,
                image_features=image_projected,
                image_index=image_index,
                audio_features=audio_projected,
                audio_index=audio_index,
                vision_projector=self.get_model().mm_projector,
                audio_projector=self.get_model().mm_projector_audio,
            )
            input_embeddings.append(embeddings)
            output_indicators.append(current_indicators)

        max_length = getattr(self.config, "tokenizer_model_max_length", None)
        if max_length is not None:
            input_embeddings = [item[:max_length] for item in input_embeddings]
            output_indicators = [item[:max_length] for item in output_indicators]

        (
            input_embeddings,
            output_indicators,
            attention_mask,
            position_ids,
        ) = _pad_multimodal_batch(
            input_embeddings,
            output_indicators,
            attention_mask,
            position_ids,
            getattr(self.config, "tokenizer_padding_side", "right"),
        )
        if original_attention is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=original_attention.dtype)
        if original_positions is None:
            position_ids = None

        return (
            None,
            position_ids,
            attention_mask,
            past_key_values,
            input_embeddings,
            clip_features,
            audio_features,
            question_embeds,
            question_mask,
            output_indicators,
            answer_embed,
            todo_embed,
        )


__all__ = ["DecisionInputsMixin", "DecisionModelMixin"]
