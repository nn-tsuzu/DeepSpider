import torch
from dataclasses import dataclass


def merge_boundaries(video_boundaries, audio_boundaries, min_clip_len=4):
    """
    映像由来と音声由来の境界候補を統合する関数
    映像は同じで音声だけ変化すると言ったシチュエーション用

    min_clip_len未満の間隔は短すぎるクリップを防ぐため間引く
    """
    combined = sorted(set(video_boundaries) | set(audio_boundaries))
    if not combined:
        return video_boundaries

    merged = [combined[0]]
    for b in combined[1:]:
        if b - merged[-1] >= min_clip_len:
            merged.append(b)
    return merged


def detect_audio_boundaries(waveform, sample_rate, fps, window_sec=0.2, energy_ratio_threshold=2.0):
    """
    音声のRMSエネルギーが急激に変化する箇所(無音->発話、発話->無音、突発的な物音等)を検出
    「映像は変わらないが音だけ変わった」ケースを拾うための境界候補を返す

    返り値のインデックスは video 側の detect_scene_boundaries と
    スケールを揃えるため、fps を使って「フレームインデックス相当」に変換する
    (waveformの先頭を時刻0とした相対インデックス)
    """
    window_samples = int(window_sec * sample_rate)
    if window_samples <= 0 or waveform.shape[0] < window_samples * 2:
        return []

    num_windows = waveform.shape[0] // window_samples
    energies = []
    for w in range(num_windows):
        seg = waveform[w * window_samples:(w + 1) * window_samples]
        rms = torch.sqrt(torch.mean(seg ** 2) + 1e-8)
        energies.append(rms.item())

    boundaries_sec = []
    for w in range(1, num_windows):
        prev, curr = energies[w - 1], energies[w]
        ratio = (curr + 1e-6) / (prev + 1e-6)
        # 急にうるさくなった(発話開始) or 急に静かになった(発話終了)の両方を境界とみなす
        if ratio > energy_ratio_threshold or ratio < 1.0 / energy_ratio_threshold:
            boundaries_sec.append(w * window_sec)
    return [int(t * fps) for t in boundaries_sec]  # フレームインデックス相当に変換
