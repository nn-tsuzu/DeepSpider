"""CLIP perception used by Dispider's Perception/Decision module."""

import os

import torch
import torch.nn as nn

from transformers import AutoModelForCausalLM


class Perception(nn.Module):
    """
    特徴量の抽出をKikka仕様に変更した知覚モジュール
    """
    def __init__(self, model_name, config):
        super().__init__()
        self.model_name = model_name
        self.select_layer = config.perception_select_layer
        self.select_feature = getattr(config, "perception_select_feature", "patch")
        self.load_model()

    def load_model(self):
        if not os.path.isdir(self.model_name):
            raise FileNotFoundError(f"Perception metadata directory does not exist: {self.model_name}")
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
        self.model.requires_grad_(False)

    def feature_select(self, image_forward_outs):
        image_features = image_forward_outs.hidden_states[self.select_layer]
        if self.select_feature == "patch":
            image_features = image_features[:, 1:]
        elif self.select_feature == "cls_patch":
            image_features = image_features
        else:
            raise ValueError(f"Unexpected select feature: {self.select_feature}")
        return image_features

    @torch.no_grad()
    def forward(self, images, audios):
        image_feature = self.model.model.get_image_features(images)
        audio_outputs = self.model.model.get_audio_features(audios)
        return image_feature.pooler_output, audio_outputs.last_hidden_state

    @property
    def dtype(self):
        return self.vision_tower.dtype

    @property
    def device(self):
        return self.vision_tower.device

    @property
    def config(self):
        return self.vision_tower.config

    @property
    def hidden_size(self):
        return self.config.hidden_size


def build_perception(config):
    model_name = getattr(config, "model_name", None)
    if not model_name:
        raise ValueError("Model config does not define `model_name`")
    return Perception(model_name, config)


__all__ = ["Perception", "build_perception"]
