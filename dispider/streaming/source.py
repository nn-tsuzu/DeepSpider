from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Optional, Tuple

from .session import StreamingSession
from .types import StreamingEvent


@dataclass(frozen=True)
class FrameChunk:
    frames: Tuple[Any, ...]
    timestamps_s: Tuple[float, ...]


@dataclass(frozen=True)
class AudioChunk:
    waveform: Any
    sample_rate: int
    start_time_s: float


def iter_video_frame_chunks(
    path,
    *,
    chunk_frames: int = 64,
    reader_factory: Optional[Callable[[str], Any]] = None,
) -> Iterator[FrameChunk]:
    """ライブソースをシミュレートするのに適したサイズごとに、動画をゆったりと読み込む"""

    if chunk_frames <= 0:
        raise ValueError("chunk_frames must be positive")
    factory = reader_factory
    if factory is None:
        from decord import VideoReader

        def factory(video_path):
            return VideoReader(video_path, num_threads=1)

    reader = factory(str(path))
    fps = float(reader.get_avg_fps())
    if fps <= 0:
        raise ValueError("video reader returned a non-positive frame rate")

    for start in range(0, len(reader), chunk_frames):
        indices = list(range(start, min(start + chunk_frames, len(reader))))
        batch = reader.get_batch(indices)
        if hasattr(batch, "asnumpy"):
            batch = batch.asnumpy()
        frames = tuple(batch)
        timestamps_s = _read_timestamps(reader, indices, fps)
        yield FrameChunk(frames=frames, timestamps_s=timestamps_s)


def iter_audio_chunks(
    path,
    *,
    chunk_duration_s: float = 0.5,
) -> Iterator[AudioChunk]:
    """
    Read an audio file lazily in fixed-duration chunks.
    0.5秒単位で読み込み、各チャンクの開始時刻を保持する。
    例えばサンプリングレートが16kHz、chunk_duration_s=0.5 なら、1チャンクあたり8000サンプルに
    """

    if chunk_duration_s <= 0:
        raise ValueError("chunk_duration_s must be positive")
    
    import soundfile as sf
    import torch

    with sf.SoundFile(str(path)) as reader:
        sample_rate = int(reader.samplerate)
        chunk_samples = max(1, round(sample_rate * chunk_duration_s),)
        sample_offset = 0

        while True:
            # モノラル・ステレオで配列次元が変わらないように always_2d=True に
            waveform = reader.read(
                frames=chunk_samples,
                dtype="float32",
                always_2d=True,
            )

            if len(waveform) == 0:
                break

            # Convert multi-channel audio to mono.
            waveform = waveform.mean(axis=1)
            waveform = torch.from_numpy(waveform.copy())

            yield AudioChunk(
                waveform=waveform,
                sample_rate=sample_rate,
                start_time_s=sample_offset / sample_rate,
            )
            sample_offset += len(waveform)


def drive_frame_source(
    session: StreamingSession,
    chunks: Iterable[FrameChunk],
    *,
    flush: bool = True,
) -> Iterator[StreamingEvent]:
    """チャンクを順次セッションに送り込み、イベントが発生するたびにそれを生成"""

    for chunk in chunks:
        yield from session.push_frames(chunk.frames, chunk.timestamps_s)
    if flush:
        yield from session.flush()


def drive_audio_source(
    session: StreamingSession,
    chunks: Iterable[AudioChunk],
    *,
    flush: bool = True,
) -> Iterator[StreamingEvent]:
    """drive_frame_sourceの音声版。音声だけを入力する際に使える"""

    for chunk in chunks:
        yield from session.push_audio(
            waveform=chunk.waveform,
            audio_start_time=chunk.start_time_s,
            sample_rate=chunk.sample_rate,
        )
    if flush:
        yield from session.flush()


########### drive_frame_source 音声対応 ############

def _iter_video_events(chunks):
    for chunk in chunks:
        for frame, timestamp_s in zip(chunk.frames, chunk.timestamps_s,):
            yield (timestamp_s, 1, "video", frame)

def _iter_audio_events(chunks):
    for chunk in chunks:
        yield (
            chunk.start_time_s,
            0,
            "audio",
            chunk,
        )

def drive_av_source(
    session: StreamingSession,
    video_chunks: Iterable[FrameChunk],
    audio_chunks: Iterable[AudioChunk],
    *,
    flush: bool = True,
) -> Iterator[StreamingEvent]:
    """
    drive_frame_source の音声対応版
    タイムスタンプを保持することで映像・音声のズレをなくす

    例：
        時刻 / 入力
        0.0秒: 音声チャンク
        0.0秒: 映像フレーム
        0.5秒: 音声チャンク
        1.0秒: 映像フレーム
        1.0秒: 音声チャンク
    """
    import heapq
    events = heapq.merge(
        _iter_video_events(video_chunks),
        _iter_audio_events(audio_chunks),
        key=lambda item: (item[0], item[1]),
    )

    for timestamp_s, _, kind, payload in events:
        if kind == "audio":
            yield from session.push_audio(
                waveform=payload.waveform,
                audio_start_time=payload.start_time_s,
                sample_rate=payload.sample_rate,
            )
        else:
            yield from session.push_frames(
                [payload],
                [timestamp_s],
            )

    if flush:
        yield from session.flush()

############ ############ ############ ############ ############


def stream_video_file(
    session: StreamingSession,
    path,
    *,
    chunk_frames: int = 64,
    reader_factory: Optional[Callable[[str], Any]] = None,
) -> Iterator[StreamingEvent]:
    """決定論的なファイルベースのライブシミュレーションのためのラッパー"""

    chunks = iter_video_frame_chunks(
        path, chunk_frames=chunk_frames, reader_factory=reader_factory
    )
    yield from drive_frame_source(session, chunks)


def _read_timestamps(reader, indices, fps: float) -> Tuple[float, ...]:
    get_timestamps = getattr(reader, "get_frame_timestamp", None)
    if get_timestamps is None:
        return tuple(index / fps for index in indices)

    raw_timestamps = get_timestamps(indices)
    result = []
    for raw_timestamp in raw_timestamps:
        try:
            timestamp_s = float(raw_timestamp[0])
        except (IndexError, TypeError):
            timestamp_s = float(raw_timestamp)
        result.append(timestamp_s)
    return tuple(result)
