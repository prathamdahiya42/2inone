"""Windows WASAPI Loopback Audio Mirror Desktop App.

Captures system audio from a selected output device via WASAPI loopback
(pyaudiowpatch) and plays it in real time to one or two output devices
(sounddevice), with Bluetooth A2DP compatibility fallbacks, live volume
control, adjustable delay (0-500 ms), and graceful disconnect handling.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import sys
import threading
import time

import customtkinter as ctk
import numpy as np
import pyaudiowpatch as pyaudio
import sounddevice as sd


APP_TITLE = "WASAPI Audio Mirror"
NO_SECOND_TARGET = "None (Single Mirror)"
RING_BUFFER_SECONDS = 2.0
MIN_JITTER_CUSHION_MS = 35.0
JITTER_SLACK_MS = 120.0
REPRIME_THRESHOLD_MS = 40.0
FADE_MS = 5.0
POLL_INTERVAL_MS = 250
SILENCE_HINT_SECONDS = 2.5
SIGNAL_RMS_THRESHOLD = 1e-4


def _is_handsfree_name(name: str) -> bool:
    lower = name.lower()
    return "hands-free" in lower or "ag audio" in lower or "hfp" in lower or "headset" in lower


@dataclass(frozen=True)
class SourceDevice:
    """Represents a WASAPI loopback capture source device."""

    index: int
    name: str
    channels: int
    sample_rate: int
    is_default: bool
    is_handsfree: bool
    label: str


@dataclass(frozen=True)
class OutputDevice:
    """Represents a playback target output device."""

    index: int
    name: str
    channels: int
    sample_rate: int
    hostapi_name: str
    is_handsfree: bool
    label: str


class CubicResampler:
    """Stateful 4-tap Catmull-Rom streaming resampler for clear real-time audio."""

    def __init__(self, src_rate: int, dst_rate: int, channels: int) -> None:
        self.src_rate = src_rate
        self.dst_rate = dst_rate
        self.channels = channels
        self._ratio = src_rate / float(dst_rate)
        self._pos = 1.0
        self._tail: np.ndarray | None = None

    def process(self, audio: np.ndarray) -> np.ndarray:
        """Resample an audio chunk of shape (N, channels) to dst_rate."""
        if self.src_rate == self.dst_rate or audio.shape[0] == 0:
            return audio

        if self._tail is None:
            # Repeat first sample once so index 1 corresponds to audio[0] with valid left neighbor.
            buf = np.vstack((audio[0:1], audio))
            self._pos = 1.0
        else:
            buf = np.vstack((self._tail, audio))

        n_buf = buf.shape[0]
        end_limit = float(n_buf - 2)
        if n_buf < 4 or self._pos >= end_limit:
            self._tail = buf.copy()
            return np.empty((0, self.channels), dtype=np.float32)

        n_est = int(np.ceil((end_limit - self._pos) / self._ratio))
        if n_est <= 0:
            self._tail = buf.copy()
            return np.empty((0, self.channels), dtype=np.float32)

        positions = self._pos + np.arange(n_est, dtype=np.float64) * self._ratio
        positions = positions[positions < end_limit]
        n_out = positions.shape[0]
        if n_out == 0:
            self._tail = buf.copy()
            return np.empty((0, self.channels), dtype=np.float32)

        next_pos = self._pos + n_out * self._ratio
        drop = max(0, min(int(np.floor(next_pos)) - 1, n_buf - 1))
        self._tail = buf[drop:].copy()
        self._pos = next_pos - drop

        idx1 = np.floor(positions).astype(np.int64)
        f = (positions - idx1).astype(np.float32)[:, np.newaxis]
        f2 = f * f
        f3 = f2 * f

        p0 = buf[idx1 - 1]
        p1 = buf[idx1]
        p2 = buf[idx1 + 1]
        p3 = buf[idx1 + 2]

        out = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * f
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * f3
        )
        return out.astype(np.float32, copy=False)


class DelayRingBuffer:
    """Thread-safe circular float32 audio buffer with jitter cushion and click-free fades."""

    def __init__(self, sample_rate: int, channels: int, capacity_seconds: float = RING_BUFFER_SECONDS) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.capacity = max(int(sample_rate * capacity_seconds), sample_rate)
        self._buf = np.zeros((self.capacity, channels), dtype=np.float32)
        self._write_pos = 0
        self._read_pos = 0
        self._buffered = 0
        self._target_delay_frames = 0
        self._min_cushion_frames = int((MIN_JITTER_CUSHION_MS / 1000.0) * sample_rate)
        self._jitter_slack_frames = int((JITTER_SLACK_MS / 1000.0) * sample_rate)
        self._reprime_threshold_frames = int((REPRIME_THRESHOLD_MS / 1000.0) * sample_rate)
        self._fade_frames = max(16, int((FADE_MS / 1000.0) * sample_rate))
        self._is_primed = False
        self._need_fade_in = True
        self._lock = threading.Lock()

    def set_delay_ms(self, delay_ms: float) -> None:
        """Update target playback delay in milliseconds."""
        clamped_ms = max(0.0, min(500.0, float(delay_ms)))
        new_target = int((clamped_ms / 1000.0) * self.sample_rate)
        with self._lock:
            self._target_delay_frames = new_target
            effective_target = max(new_target, self._min_cushion_frames)
            if self._is_primed and (effective_target - self._buffered) > self._reprime_threshold_frames:
                self._is_primed = False
                self._need_fade_in = True

    def write(self, frames: np.ndarray) -> None:
        """Append frames of shape (N, channels) into the circular buffer."""
        n = frames.shape[0]
        if n == 0:
            return

        with self._lock:
            if n >= self.capacity:
                frames = frames[-self.capacity :]
                n = self.capacity
                self._write_pos = 0
                self._read_pos = 0
                self._buffered = 0

            free = self.capacity - self._buffered
            if n > free:
                drop = n - free
                self._read_pos = (self._read_pos + drop) % self.capacity
                self._buffered -= drop

            first = min(n, self.capacity - self._write_pos)
            self._buf[self._write_pos : self._write_pos + first] = frames[:first]
            rem = n - first
            if rem > 0:
                self._buf[:rem] = frames[first:]

            self._write_pos = (self._write_pos + n) % self.capacity
            self._buffered += n

    def _copy_from_ring(self, start_pos: int, count: int) -> np.ndarray:
        out = np.empty((count, self.channels), dtype=np.float32)
        first = min(count, self.capacity - start_pos)
        out[:first] = self._buf[start_pos : start_pos + first]
        rem = count - first
        if rem > 0:
            out[first:] = self._buf[:rem]
        return out

    def read_into(self, outdata: np.ndarray) -> None:
        """Fill outdata (frames, channels) smoothly, preventing mid-block zero dropouts."""
        needed = outdata.shape[0]
        with self._lock:
            # Always keep enough cushion to cover a full output callback block plus jitter.
            effective_target = max(self._target_delay_frames, self._min_cushion_frames, needed)
            max_allowed = effective_target + self._jitter_slack_frames

            if self._buffered > max_allowed:
                excess = self._buffered - effective_target
                fade = min(self._fade_frames, excess, self._buffered - excess)
                old_tail = self._copy_from_ring(self._read_pos, fade) if fade > 0 else None
                self._read_pos = (self._read_pos + excess) % self.capacity
                self._buffered -= excess
                if old_tail is not None and self._buffered >= fade:
                    new_head = self._copy_from_ring(self._read_pos, fade)
                    w = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, np.newaxis]
                    blended = (1.0 - w) * old_tail + w * new_head
                    first = min(fade, self.capacity - self._read_pos)
                    self._buf[self._read_pos : self._read_pos + first] = blended[:first]
                    rem = fade - first
                    if rem > 0:
                        self._buf[:rem] = blended[first:]

            if not self._is_primed:
                if self._buffered >= effective_target:
                    self._is_primed = True
                else:
                    outdata.fill(0.0)
                    return

            if self._buffered < needed:
                # Smoothly fade out remaining frames and re-prime instead of hard cutting mid-block.
                to_read = self._buffered
                if to_read > 0:
                    first = min(to_read, self.capacity - self._read_pos)
                    outdata[:first] = self._buf[self._read_pos : self._read_pos + first]
                    rem = to_read - first
                    if rem > 0:
                        outdata[first:to_read] = self._buf[:rem]
                    fade = min(self._fade_frames, to_read)
                    outdata[to_read - fade : to_read] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, np.newaxis]
                    outdata[to_read:].fill(0.0)
                    self._read_pos = (self._read_pos + to_read) % self.capacity
                    self._buffered = 0
                else:
                    outdata.fill(0.0)
                self._is_primed = False
                self._need_fade_in = True
                return

            first = min(needed, self.capacity - self._read_pos)
            outdata[:first] = self._buf[self._read_pos : self._read_pos + first]
            rem = needed - first
            if rem > 0:
                outdata[first:] = self._buf[:rem]

            if self._need_fade_in:
                fade = min(self._fade_frames, needed)
                outdata[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, np.newaxis]
                self._need_fade_in = False

            self._read_pos = (self._read_pos + needed) % self.capacity
            self._buffered -= needed


def _convert_channels(audio: np.ndarray, dst_channels: int) -> np.ndarray:
    """Convert audio of shape (N, src_channels) to (N, dst_channels)."""
    src_channels = audio.shape[1]
    if src_channels == dst_channels:
        return audio
    if dst_channels == 1:
        return np.mean(audio, axis=1, keepdims=True, dtype=np.float32)
    if src_channels == 1:
        return np.repeat(audio, dst_channels, axis=1)
    if src_channels > dst_channels:
        return audio[:, :dst_channels]

    out = np.zeros((audio.shape[0], dst_channels), dtype=np.float32)
    out[:, :src_channels] = audio
    return out


def _make_unique_labels(names: list[str], indices: list[int]) -> list[str]:
    """Disambiguate duplicate device names by appending PortAudio device indices."""
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1

    labels: list[str] = []
    for name, idx in zip(names, indices):
        if counts[name] > 1:
            labels.append(f"{name} [#{idx}]")
        else:
            labels.append(name)
    return labels


def _clean_source_name(name: str) -> str:
    return name.replace("[Loopback]", "").strip()


def enumerate_audio_devices() -> tuple[list[SourceDevice], list[OutputDevice]]:
    """Query fresh WASAPI loopback source devices and sounddevice output devices."""
    raw_sources: list[tuple[dict, bool, bool]] = []
    pa = pyaudio.PyAudio()
    try:
        try:
            wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            wasapi_index = wasapi_info["index"]
        except OSError as exc:
            raise RuntimeError(f"Windows WASAPI host API unavailable: {exc}") from exc

        default_out_name = ""
        default_out_idx = int(wasapi_info.get("defaultOutputDevice", -1))
        if default_out_idx >= 0:
            try:
                default_out_name = str(pa.get_device_info_by_index(default_out_idx).get("name", "")).strip()
            except Exception:
                default_out_name = ""

        for dev in pa.get_loopback_device_info_generator():
            if dev.get("hostApi") == wasapi_index and int(dev.get("maxInputChannels", 0)) > 0:
                raw_name = str(dev["name"]).strip()
                clean = _clean_source_name(raw_name)
                is_default = bool(default_out_name) and (
                    clean.lower() == default_out_name.lower()
                    or default_out_name.lower() in clean.lower()
                )
                rate = max(8000, int(round(float(dev["defaultSampleRate"]))))
                is_hfp = _is_handsfree_name(raw_name) or rate <= 16000
                raw_sources.append((dev, is_default, is_hfp))
    finally:
        pa.terminate()

    # Sort: Windows default first, then Stereo (non-Hands-Free), then Hands-Free.
    raw_sources.sort(key=lambda item: (not item[1], item[2], str(item[0]["name"]).lower()))

    display_source_names: list[str] = []
    for dev, is_default, is_hfp in raw_sources:
        name = str(dev["name"]).strip()
        tags: list[str] = []
        if is_default:
            tags.append("Default")
        if is_hfp:
            tags.append("Hands-Free")
        display_source_names.append(f"{name} ({', '.join(tags)})" if tags else name)

    source_labels = _make_unique_labels(
        display_source_names,
        [int(d["index"]) for d, _, _ in raw_sources],
    )
    sources = [
        SourceDevice(
            index=int(dev["index"]),
            name=str(dev["name"]).strip(),
            channels=max(1, int(dev["maxInputChannels"])),
            sample_rate=max(8000, int(round(float(dev["defaultSampleRate"])))),
            is_default=is_default,
            is_handsfree=is_hfp,
            label=label,
        )
        for (dev, is_default, is_hfp), label in zip(raw_sources, source_labels)
    ]

    # Reinitialize sounddevice's PortAudio context so newly plugged/unplugged devices appear.
    sd._terminate()
    sd._initialize()

    hostapis = sd.query_hostapis()
    wasapi_sd_idx = next(
        (i for i, api in enumerate(hostapis) if "WASAPI" in str(api.get("name", "")).upper()),
        None,
    )
    all_devs = sd.query_devices()

    raw_outputs: list[tuple[int, dict, str, bool]] = []
    for idx, dev in enumerate(all_devs):
        if int(dev.get("max_output_channels", 0)) <= 0:
            continue
        api_idx = int(dev["hostapi"])
        if wasapi_sd_idx is not None and api_idx != wasapi_sd_idx:
            continue
        api_name = str(hostapis[api_idx]["name"])
        dev_name = str(dev["name"]).strip()
        rate = max(8000, int(round(float(dev["default_samplerate"]))))
        raw_outputs.append((idx, dev, api_name, _is_handsfree_name(dev_name) or rate <= 16000))

    # Fallback to all output devices if no WASAPI output endpoints were reported.
    if not raw_outputs:
        for idx, dev in enumerate(all_devs):
            if int(dev.get("max_output_channels", 0)) <= 0:
                continue
            api_name = str(hostapis[int(dev["hostapi"])]["name"])
            dev_name = str(dev["name"]).strip()
            rate = max(8000, int(round(float(dev["default_samplerate"]))))
            raw_outputs.append((idx, dev, api_name, _is_handsfree_name(dev_name) or rate <= 16000))

    # Sort Stereo devices ahead of Hands-Free AG Audio devices.
    raw_outputs.sort(key=lambda item: (item[3], str(item[1]["name"]).lower()))

    display_out_names = [
        f"{str(d['name']).strip()} [Hands-Free]" if is_hfp else str(d["name"]).strip()
        for _, d, _, is_hfp in raw_outputs
    ]
    out_labels = _make_unique_labels(
        display_out_names,
        [idx for idx, _, _, _ in raw_outputs],
    )
    outputs = [
        OutputDevice(
            index=idx,
            name=str(dev["name"]).strip(),
            channels=max(1, min(2, int(dev["max_output_channels"]))),
            sample_rate=max(8000, int(round(float(dev["default_samplerate"])))),
            hostapi_name=api_name,
            is_handsfree=is_hfp,
            label=label,
        )
        for (idx, dev, api_name, is_hfp), label in zip(raw_outputs, out_labels)
    ]

    return sources, outputs


class _OutputSlot:
    """Owns one mirror output stream, its resampler, and its delay ring buffer."""

    def __init__(
        self,
        target: OutputDevice,
        src_rate: int,
        initial_delay_ms: float,
        initial_volume: float,
        intentional_stop: threading.Event,
        on_error: callable,
    ) -> None:
        self.target = target
        self.src_rate = src_rate
        self._intentional_stop = intentional_stop
        self._on_error = on_error
        self._target_volume = initial_volume
        self._applied_gain = initial_volume
        self._delay_ms = initial_delay_ms

        self.actual_rate = target.sample_rate
        self.actual_channels = target.channels
        self.actual_hostapi = target.hostapi_name

        self.ring = DelayRingBuffer(sample_rate=self.actual_rate, channels=self.actual_channels)
        self.ring.set_delay_ms(self._delay_ms)
        self.resampler = CubicResampler(src_rate=src_rate, dst_rate=self.actual_rate, channels=self.actual_channels)
        self.stream: sd.OutputStream | None = None

    def set_volume(self, volume: float) -> None:
        self._target_volume = volume

    def set_delay_ms(self, delay_ms: float) -> None:
        self._delay_ms = delay_ms
        self.ring.set_delay_ms(delay_ms)

    def push_audio(self, audio_float32: np.ndarray) -> None:
        converted = _convert_channels(audio_float32, self.actual_channels)
        resampled = self.resampler.process(converted)
        if resampled.shape[0] > 0:
            self.ring.write(resampled)

    def open_and_start(self) -> None:
        """Open OutputStream with Bluetooth-friendly WASAPI and DirectSound/MME fallbacks."""
        candidates = self._build_candidates()
        last_exc: Exception | None = None

        for dev_idx, rate, channels, api_name, use_wasapi_autoconv, latency in candidates:
            stream: sd.OutputStream | None = None
            try:
                extra = sd.WasapiSettings(auto_convert=True) if use_wasapi_autoconv else None
                stream = sd.OutputStream(
                    device=dev_idx,
                    channels=channels,
                    samplerate=rate,
                    dtype="float32",
                    blocksize=0,
                    latency=latency,
                    extra_settings=extra,
                    callback=self._output_callback,
                    finished_callback=self._on_finished,
                )
                self.actual_rate = rate
                self.actual_channels = channels
                self.actual_hostapi = api_name
                if rate != self.ring.sample_rate or channels != self.ring.channels:
                    self.ring = DelayRingBuffer(sample_rate=rate, channels=channels)
                    self.ring.set_delay_ms(self._delay_ms)
                    self.resampler = CubicResampler(src_rate=self.src_rate, dst_rate=rate, channels=channels)

                stream.start()
                self.stream = stream
                return
            except Exception as exc:
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                last_exc = exc

        raise RuntimeError(f"Could not open '{self.target.name}': {last_exc}")

    def _build_candidates(self) -> list[tuple[int, int, int, str, bool, float | str]]:
        candidates: list[tuple[int, int, int, str, bool, float | str]] = []
        is_wasapi = "WASAPI" in self.target.hostapi_name.upper()

        if is_wasapi:
            # Target 40-60 ms buffer on WASAPI so Bluetooth A2DP stays smooth without huge callback bursts.
            candidates.append((self.target.index, self.target.sample_rate, self.target.channels, self.target.hostapi_name, True, 0.04))
            candidates.append((self.target.index, self.target.sample_rate, self.target.channels, self.target.hostapi_name, True, 0.06))
            candidates.append((self.target.index, self.target.sample_rate, self.target.channels, self.target.hostapi_name, False, 0.06))
            candidates.append((self.target.index, self.target.sample_rate, self.target.channels, self.target.hostapi_name, False, "high"))
        else:
            candidates.append((self.target.index, self.target.sample_rate, self.target.channels, self.target.hostapi_name, False, 0.06))
            candidates.append((self.target.index, self.target.sample_rate, self.target.channels, self.target.hostapi_name, False, "high"))

        # Add DirectSound / MME fallbacks for the same physical endpoint in case WASAPI refuses a second BT stream.
        hostapis = sd.query_hostapis()
        all_devs = sd.query_devices()
        target_lower = self.target.name.lower()
        target_prefix = target_lower[:28]

        fallback_matches: list[tuple[int, int, int, str]] = []
        for idx, dev in enumerate(all_devs):
            if idx == self.target.index or int(dev.get("max_output_channels", 0)) <= 0:
                continue
            name_lower = str(dev["name"]).strip().lower()
            if name_lower == target_lower or (len(target_prefix) >= 12 and name_lower.startswith(target_prefix)):
                api_name = str(hostapis[int(dev["hostapi"])]["name"])
                rate = max(8000, int(round(float(dev["default_samplerate"]))))
                ch = max(1, min(2, int(dev["max_output_channels"])))
                fallback_matches.append((idx, rate, ch, api_name))

        # Prefer DirectSound before MME.
        fallback_matches.sort(key=lambda item: (0 if "directsound" in item[3].lower() else 1))
        for idx, rate, ch, api_name in fallback_matches:
            candidates.append((idx, rate, ch, api_name, False, 0.06))
            candidates.append((idx, rate, ch, api_name, False, "high"))

        return candidates

    def stop(self) -> None:
        stream = self.stream
        self.stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def is_active(self) -> bool:
        return self.stream is not None and bool(self.stream.active)

    def _output_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        if self._intentional_stop.is_set():
            outdata.fill(0.0)
            return

        try:
            self.ring.read_into(outdata)
            target_gain = self._target_volume
            prev_gain = self._applied_gain

            if target_gain != prev_gain:
                ramp = np.linspace(prev_gain, target_gain, frames, dtype=np.float32)[:, np.newaxis]
                outdata *= ramp
                self._applied_gain = target_gain
            elif target_gain != 1.0:
                outdata *= target_gain

            np.clip(outdata, -1.0, 1.0, out=outdata)
        except Exception as exc:
            outdata.fill(0.0)
            self._on_error(f"Playback error on '{self.target.name}': {exc}")

    def _on_finished(self) -> None:
        if not self._intentional_stop.is_set():
            self._on_error(f"'{self.target.name}' disconnected or stopped unexpectedly.")


class AudioMirrorEngine:
    """Manages real-time WASAPI loopback capture and up to two sounddevice outputs."""

    def __init__(self) -> None:
        self._pa: pyaudio.PyAudio | None = None
        self._in_stream = None
        self._slots: tuple[_OutputSlot, ...] = ()

        self._running = False
        self._intentional_stop = threading.Event()
        self._error_lock = threading.Lock()
        self._error_message: str | None = None

        self._volume = 1.0
        self._delay_ms = 0.0
        self._src_channels = 2
        self._src_sample_format = pyaudio.paFloat32
        self._start_time = 0.0
        self._last_signal_time = 0.0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def active_slots(self) -> tuple[_OutputSlot, ...]:
        return self._slots

    def has_recent_signal(self) -> bool:
        """Return True if non-silent audio was captured recently (or just started)."""
        now = time.monotonic()
        if self._last_signal_time > 0.0 and (now - self._last_signal_time) <= SILENCE_HINT_SECONDS:
            return True
        return (now - self._start_time) < SILENCE_HINT_SECONDS

    def set_volume_percent(self, percent: float) -> None:
        self._volume = max(0.0, min(1.0, float(percent) / 100.0))
        for slot in self._slots:
            slot.set_volume(self._volume)

    def set_delay_ms(self, delay_ms: float) -> None:
        self._delay_ms = max(0.0, min(500.0, float(delay_ms)))
        for slot in self._slots:
            slot.set_delay_ms(self._delay_ms)

    def _record_error(self, message: str) -> None:
        with self._error_lock:
            if self._error_message is None:
                self._error_message = message

    def pop_error(self) -> str | None:
        with self._error_lock:
            msg = self._error_message
            self._error_message = None
            return msg

    def check_health(self) -> str | None:
        """Inspect active streams and return an error message if a device disconnected."""
        err = self.pop_error()
        if err:
            return err

        if not self._running:
            return None

        try:
            if self._in_stream is None or not self._in_stream.is_active():
                return "Source device disconnected or stopped streaming."
        except Exception as exc:
            return f"Source device error: {exc}"

        for slot in self._slots:
            try:
                if not slot.is_active():
                    return f"'{slot.target.name}' disconnected or stopped streaming."
            except Exception as exc:
                return f"'{slot.target.name}' error: {exc}"

        return None

    def start(self, source: SourceDevice, targets: list[OutputDevice]) -> None:
        """Open WASAPI loopback input and all requested sounddevice output streams."""
        if not targets:
            raise ValueError("At least one mirror output device is required.")

        self.stop()
        with self._error_lock:
            self._error_message = None
        self._intentional_stop.clear()

        self._src_channels = source.channels
        self._start_time = time.monotonic()
        self._last_signal_time = 0.0

        slots = tuple(
            _OutputSlot(
                target=t,
                src_rate=source.sample_rate,
                initial_delay_ms=self._delay_ms,
                initial_volume=self._volume,
                intentional_stop=self._intentional_stop,
                on_error=self._record_error,
            )
            for t in targets
        )
        self._slots = slots

        pa = pyaudio.PyAudio()
        self._pa = pa

        try:
            dev_info = pa.get_device_info_by_index(source.index)
            if not dev_info.get("isLoopbackDevice", False):
                raise RuntimeError("Selected source is no longer a valid WASAPI loopback device.")

            for slot in slots:
                slot.open_and_start()

            self._in_stream = self._open_loopback_with_fallback(pa, source)
            self._in_stream.start_stream()
            self._running = True
        except Exception:
            self.stop()
            raise

    def _open_loopback_with_fallback(self, pa: pyaudio.PyAudio, source: SourceDevice):
        attempts = [
            (pyaudio.paFloat32, 0),
            (pyaudio.paFloat32, 512),
            (pyaudio.paInt16, 0),
            (pyaudio.paInt16, 512),
        ]
        last_exc: Exception | None = None
        for fmt, fpb in attempts:
            try:
                self._src_sample_format = fmt
                return pa.open(
                    format=fmt,
                    channels=source.channels,
                    rate=source.sample_rate,
                    input=True,
                    input_device_index=source.index,
                    frames_per_buffer=fpb,
                    stream_callback=self._input_callback,
                )
            except OSError as exc:
                last_exc = exc
        raise RuntimeError(f"Could not open loopback on '{source.name}': {last_exc}")

    def stop(self) -> None:
        """Stop and clean up all active streams safely."""
        self._intentional_stop.set()
        self._running = False

        in_stream = self._in_stream
        self._in_stream = None
        if in_stream is not None:
            try:
                if in_stream.is_active():
                    in_stream.stop_stream()
            except Exception:
                pass
            try:
                in_stream.close()
            except Exception:
                pass

        for slot in self._slots:
            slot.stop()
        self._slots = ()

        pa = self._pa
        self._pa = None
        if pa is not None:
            try:
                pa.terminate()
            except Exception:
                pass

    def _input_callback(self, in_data: bytes, frame_count: int, time_info: dict, status: int):
        if self._intentional_stop.is_set() or not self._slots:
            return (None, pyaudio.paComplete)

        try:
            if self._src_sample_format == pyaudio.paFloat32:
                samples = np.frombuffer(in_data, dtype=np.float32)
            else:
                samples = np.frombuffer(in_data, dtype=np.int16).astype(np.float32) / 32768.0

            expected_len = frame_count * self._src_channels
            if samples.size < expected_len:
                return (None, pyaudio.paContinue)

            audio = samples[:expected_len].reshape((frame_count, self._src_channels))
            if float(np.max(np.abs(audio))) > SIGNAL_RMS_THRESHOLD:
                self._last_signal_time = time.monotonic()

            for slot in self._slots:
                slot.push_audio(audio)
        except Exception as exc:
            self._record_error(f"Audio capture interrupted: {exc}")
            return (None, pyaudio.paAbort)

        return (None, pyaudio.paContinue)


class AudioMirrorApp(ctk.CTk):
    """Dark customtkinter GUI for real-time WASAPI audio mirroring."""

    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("580x505")
        self.minsize(500, 470)

        self._engine = AudioMirrorEngine()
        self._sources: dict[str, SourceDevice] = {}
        self._outputs: dict[str, OutputDevice] = {}
        self._poll_job: str | None = None
        self._active_base_status = ""
        self._active_level = "active"

        self._build_ui()
        self.refresh_devices()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        container = ctk.CTkFrame(self, corner_radius=14, fg_color="#17191f")
        container.grid(row=0, column=0, padx=18, pady=18, sticky="nsew")
        container.grid_columnconfigure(0, weight=1)

        # Header + Bluetooth/Sound + Refresh buttons
        header_frame = ctk.CTkFrame(container, fg_color="transparent")
        header_frame.grid(row=0, column=0, padx=18, pady=(18, 12), sticky="ew")
        header_frame.grid_columnconfigure(0, weight=1)

        title_lbl = ctk.CTkLabel(
            header_frame,
            text="WASAPI Audio Mirror",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#f3f4f6",
        )
        title_lbl.grid(row=0, column=0, sticky="w")

        subtitle_lbl = ctk.CTkLabel(
            header_frame,
            text="Mirror system audio to one or two earbuds / output devices",
            font=ctk.CTkFont(size=12),
            text_color="#9ca3af",
        )
        subtitle_lbl.grid(row=1, column=0, sticky="w", pady=(2, 0))

        btn_group = ctk.CTkFrame(header_frame, fg_color="transparent")
        btn_group.grid(row=0, column=1, rowspan=2, sticky="e", padx=(10, 0))

        self._bt_btn = ctk.CTkButton(
            btn_group,
            text="BT / Sound",
            width=86,
            height=32,
            corner_radius=8,
            fg_color="#232834",
            hover_color="#313849",
            command=self._open_bluetooth_settings,
        )
        self._bt_btn.grid(row=0, column=0, padx=(0, 8))

        self._refresh_btn = ctk.CTkButton(
            btn_group,
            text="Refresh",
            width=84,
            height=32,
            corner_radius=8,
            fg_color="#2a2f3a",
            hover_color="#373e4d",
            command=self.refresh_devices,
        )
        self._refresh_btn.grid(row=0, column=1)

        # Device dropdowns card
        devices_card = ctk.CTkFrame(container, corner_radius=10, fg_color="#20232b")
        devices_card.grid(row=1, column=0, padx=18, pady=(0, 14), sticky="ew")
        devices_card.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            devices_card,
            text="Source",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#d1d5db",
            width=96,
            anchor="w",
        ).grid(row=0, column=0, padx=(14, 8), pady=(14, 8), sticky="w")

        self._source_var = ctk.StringVar(value="Scanning...")
        self._source_menu = ctk.CTkOptionMenu(
            devices_card,
            variable=self._source_var,
            values=["Scanning..."],
            height=34,
            corner_radius=8,
            fg_color="#2b303b",
            button_color="#3b4252",
            button_hover_color="#4c566a",
            dropdown_fg_color="#252932",
            dynamic_resizing=False,
        )
        self._source_menu.grid(row=0, column=1, padx=(0, 14), pady=(14, 8), sticky="ew")

        ctk.CTkLabel(
            devices_card,
            text="Mirror to",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#d1d5db",
            width=96,
            anchor="w",
        ).grid(row=1, column=0, padx=(14, 8), pady=(6, 8), sticky="w")

        self._target_var = ctk.StringVar(value="Scanning...")
        self._target_menu = ctk.CTkOptionMenu(
            devices_card,
            variable=self._target_var,
            values=["Scanning..."],
            height=34,
            corner_radius=8,
            fg_color="#2b303b",
            button_color="#3b4252",
            button_hover_color="#4c566a",
            dropdown_fg_color="#252932",
            dynamic_resizing=False,
        )
        self._target_menu.grid(row=1, column=1, padx=(0, 14), pady=(6, 8), sticky="ew")

        ctk.CTkLabel(
            devices_card,
            text="Mirror to 2",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#9ca3af",
            width=96,
            anchor="w",
        ).grid(row=2, column=0, padx=(14, 8), pady=(6, 14), sticky="w")

        self._target2_var = ctk.StringVar(value=NO_SECOND_TARGET)
        self._target2_menu = ctk.CTkOptionMenu(
            devices_card,
            variable=self._target2_var,
            values=[NO_SECOND_TARGET],
            height=34,
            corner_radius=8,
            fg_color="#2b303b",
            button_color="#3b4252",
            button_hover_color="#4c566a",
            dropdown_fg_color="#252932",
            dynamic_resizing=False,
        )
        self._target2_menu.grid(row=2, column=1, padx=(0, 14), pady=(6, 14), sticky="ew")

        # Controls card (Volume + Delay sliders)
        controls_card = ctk.CTkFrame(container, corner_radius=10, fg_color="#20232b")
        controls_card.grid(row=2, column=0, padx=18, pady=(0, 14), sticky="ew")
        controls_card.grid_columnconfigure(0, weight=1)

        vol_header = ctk.CTkFrame(controls_card, fg_color="transparent")
        vol_header.grid(row=0, column=0, padx=14, pady=(12, 2), sticky="ew")
        vol_header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            vol_header,
            text="Mirror Volume",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#d1d5db",
        ).grid(row=0, column=0, sticky="w")

        self._volume_value_lbl = ctk.CTkLabel(
            vol_header,
            text="100%",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#60a5fa",
        )
        self._volume_value_lbl.grid(row=0, column=1, sticky="e")

        self._volume_slider = ctk.CTkSlider(
            controls_card,
            from_=0,
            to=100,
            number_of_steps=100,
            command=self._on_volume_change,
        )
        self._volume_slider.set(100)
        self._volume_slider.grid(row=1, column=0, padx=14, pady=(2, 10), sticky="ew")

        delay_header = ctk.CTkFrame(controls_card, fg_color="transparent")
        delay_header.grid(row=2, column=0, padx=14, pady=(4, 2), sticky="ew")
        delay_header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            delay_header,
            text="Delay",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#d1d5db",
        ).grid(row=0, column=0, sticky="w")

        self._delay_value_lbl = ctk.CTkLabel(
            delay_header,
            text="0 ms",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#60a5fa",
        )
        self._delay_value_lbl.grid(row=0, column=1, sticky="e")

        self._delay_slider = ctk.CTkSlider(
            controls_card,
            from_=0,
            to=500,
            number_of_steps=500,
            command=self._on_delay_change,
        )
        self._delay_slider.set(0)
        self._delay_slider.grid(row=3, column=0, padx=14, pady=(2, 14), sticky="ew")

        # Start / Stop button
        self._toggle_btn = ctk.CTkButton(
            container,
            text="Start Mirroring",
            height=42,
            corner_radius=10,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#2563eb",
            hover_color="#1d4ed8",
            command=self._on_toggle,
        )
        self._toggle_btn.grid(row=3, column=0, padx=18, pady=(0, 12), sticky="ew")

        # Status bar
        status_card = ctk.CTkFrame(container, corner_radius=8, fg_color="#12141a")
        status_card.grid(row=4, column=0, padx=18, pady=(0, 18), sticky="ew")
        status_card.grid_columnconfigure(0, weight=1)

        self._status_lbl = ctk.CTkLabel(
            status_card,
            text="Ready",
            font=ctk.CTkFont(size=12),
            text_color="#9ca3af",
            anchor="w",
            justify="left",
            wraplength=500,
        )
        self._status_lbl.grid(row=0, column=0, padx=12, pady=10, sticky="ew")

    def _open_bluetooth_settings(self) -> None:
        try:
            os.startfile("ms-settings:bluetooth")
            self._set_status("Opened Windows Bluetooth settings. Pair/connect both earbuds, then click Refresh.", level="info")
        except Exception:
            try:
                os.startfile("ms-settings:sound")
            except Exception as exc:
                self._set_status(f"Could not open Windows settings: {exc}", level="error")

    def _set_status(self, text: str, level: str = "info") -> None:
        colors = {
            "info": "#9ca3af",
            "active": "#34d399",
            "warning": "#fbbf24",
            "error": "#f87171",
        }
        color = colors.get(level, "#9ca3af")
        if self._status_lbl.cget("text") != text or self._status_lbl.cget("text_color") != color:
            self._status_lbl.configure(text=text, text_color=color)

    def _set_controls_running(self, running: bool) -> None:
        menu_state = "disabled" if running else "normal"
        self._source_menu.configure(state=menu_state)
        self._target_menu.configure(state=menu_state)
        self._target2_menu.configure(state=menu_state)
        self._refresh_btn.configure(state=menu_state)

        if running:
            self._toggle_btn.configure(
                text="Stop Mirroring",
                fg_color="#dc2626",
                hover_color="#b91c1c",
            )
        else:
            self._toggle_btn.configure(
                text="Start Mirroring",
                fg_color="#2563eb",
                hover_color="#1d4ed8",
            )

    def _on_volume_change(self, value: float) -> None:
        pct = int(round(value))
        self._volume_value_lbl.configure(text=f"{pct}%")
        self._engine.set_volume_percent(pct)

    def _on_delay_change(self, value: float) -> None:
        ms = int(round(value))
        self._delay_value_lbl.configure(text=f"{ms} ms")
        self._engine.set_delay_ms(ms)

    def refresh_devices(self) -> None:
        """Scan WASAPI loopback sources and output devices and update dropdowns."""
        if self._engine.is_running:
            return

        prev_src = self._source_var.get()
        prev_dst1 = self._target_var.get()
        prev_dst2 = self._target2_var.get()

        try:
            sources, outputs = enumerate_audio_devices()
        except Exception as exc:
            self._sources.clear()
            self._outputs.clear()
            self._source_menu.configure(values=["(Unavailable)"])
            self._target_menu.configure(values=["(Unavailable)"])
            self._target2_menu.configure(values=[NO_SECOND_TARGET])
            self._source_var.set("(Unavailable)")
            self._target_var.set("(Unavailable)")
            self._target2_var.set(NO_SECOND_TARGET)
            self._set_status(f"Device scan failed: {exc}", level="error")
            return

        self._sources = {s.label: s for s in sources}
        self._outputs = {o.label: o for o in outputs}

        if sources:
            src_labels = [s.label for s in sources]
            self._source_menu.configure(values=src_labels)
            self._source_var.set(prev_src if prev_src in self._sources else src_labels[0])
        else:
            self._source_menu.configure(values=["(No loopback devices)"])
            self._source_var.set("(No loopback devices)")

        if outputs:
            out_labels = [o.label for o in outputs]
            self._target_menu.configure(values=out_labels)
            if prev_dst1 in self._outputs:
                self._target_var.set(prev_dst1)
            elif len(out_labels) > 1 and self._source_var.get() in self._sources:
                src_clean = _clean_source_name(self._sources[self._source_var.get()].name).lower()
                non_matching = next(
                    (o.label for o in outputs if o.name.lower() != src_clean and not o.is_handsfree),
                    out_labels[0],
                )
                self._target_var.set(non_matching)
            else:
                self._target_var.set(out_labels[0])

            out2_labels = [NO_SECOND_TARGET, *out_labels]
            self._target2_menu.configure(values=out2_labels)
            self._target2_var.set(prev_dst2 if prev_dst2 in self._outputs else NO_SECOND_TARGET)
        else:
            self._target_menu.configure(values=["(No output devices)"])
            self._target_var.set("(No output devices)")
            self._target2_menu.configure(values=[NO_SECOND_TARGET])
            self._target2_var.set(NO_SECOND_TARGET)

        if not sources or not outputs:
            self._set_status("Missing source or output device. Connect both earbuds in Bluetooth and click Refresh.", level="warning")
        else:
            stereo_outs = sum(1 for o in outputs if not o.is_handsfree)
            self._set_status(
                f"Ready ({len(sources)} source(s), {stereo_outs} stereo / {len(outputs)} total output(s))",
                level="info",
            )

    def _on_toggle(self) -> None:
        if self._engine.is_running:
            self._stop_mirroring(status_text="Stopped", level="info")
        else:
            self._start_mirroring()

    def _start_mirroring(self) -> None:
        src = self._sources.get(self._source_var.get())
        dst1 = self._outputs.get(self._target_var.get())
        dst2_label = self._target2_var.get()
        dst2 = self._outputs.get(dst2_label) if dst2_label != NO_SECOND_TARGET else None

        if src is None or dst1 is None:
            self._set_status("Select valid Source and Mirror to devices first.", level="error")
            return

        if dst2 is not None and dst2.index == dst1.index:
            self._set_status("Mirror to and Mirror to 2 cannot be the same device. Choose a second device or None.", level="error")
            return

        targets = [dst1] if dst2 is None else [dst1, dst2]

        try:
            self._engine.set_volume_percent(self._volume_slider.get())
            self._engine.set_delay_ms(self._delay_slider.get())
            self._engine.start(src, targets)
        except Exception as exc:
            self._engine.stop()
            self._set_controls_running(False)
            self._set_status(f"Failed to start: {exc}", level="error")
            return

        self._set_controls_running(True)

        warnings: list[str] = []
        src_clean = _clean_source_name(src.name).lower()
        for t in targets:
            t_clean = t.name.lower()
            if src_clean == t_clean or src_clean in t_clean or t_clean in src_clean:
                warnings.append(f"'{t.name}' matches Source (feedback risk)")
        if src.is_handsfree or any(t.is_handsfree for t in targets):
            warnings.append("Hands-Free (8/16 kHz) lowers clarity; choose Stereo Headphones or disable Hands-Free Telephony")
        if not src.is_default:
            warnings.append("Source is not Windows Default output (ensure audio is routed to it)")

        target_summary = " + ".join(
            f"{slot.target.name} ({slot.actual_rate} Hz, {slot.actual_hostapi.replace('Windows ', '')})"
            for slot in self._engine.active_slots
        )
        if warnings:
            self._active_base_status = f"Mirroring -> {target_summary} | Note: {'; '.join(warnings)}"
            self._active_level = "warning"
        else:
            self._active_base_status = f"Mirroring: {_clean_source_name(src.name)} -> {target_summary}"
            self._active_level = "active"

        self._set_status(self._active_base_status, level=self._active_level)
        self._schedule_health_poll()

    def _stop_mirroring(self, status_text: str, level: str = "info") -> None:
        if self._poll_job is not None:
            try:
                self.after_cancel(self._poll_job)
            except Exception:
                pass
            self._poll_job = None

        self._engine.stop()
        self._set_controls_running(False)
        self._set_status(status_text, level=level)

    def _schedule_health_poll(self) -> None:
        if self._poll_job is not None:
            try:
                self.after_cancel(self._poll_job)
            except Exception:
                pass
        self._poll_job = self.after(POLL_INTERVAL_MS, self._poll_health)

    def _poll_health(self) -> None:
        self._poll_job = None
        if not self._engine.is_running:
            return

        err = self._engine.check_health()
        if err is not None:
            self._stop_mirroring(status_text=f"Error: {err} Click Refresh to rescan devices.", level="error")
            return

        if not self._engine.has_recent_signal():
            self._set_status(
                f"{self._active_base_status} (Waiting for audio on Source — play media or check Windows output device)",
                level="warning",
            )
        else:
            self._set_status(self._active_base_status, level=self._active_level)

        self._schedule_health_poll()

    def _on_close(self) -> None:
        self._stop_mirroring(status_text="Closing...", level="info")
        self.destroy()


def main() -> int:
    if sys.platform != "win32":
        print("This application requires Windows (WASAPI loopback).", file=sys.stderr)
        return 1

    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")

    app = AudioMirrorApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
