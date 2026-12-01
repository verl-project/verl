# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Smoke test for the CPU build of torchaudio on the Ascend CI image.

The image ships torch/torch_npu; pulling a CUDA-linked torchaudio build
would drag in libtorch_cuda.so, which does not exist on NPU machines, so
the image (docker/ascend/Dockerfile.ascend_9.2.1_a3) preinstalls the CPU
wheel of torchaudio from download.pytorch.org.

The test exercises the load -> PitchShift -> save path. Note: since
torchaudio 2.10, ``torchaudio.load``/``torchaudio.save`` are routed
through torchcodec, which in turn needs system FFmpeg libraries that the
image does not provide. The WAV file I/O below therefore uses the Python
standard library; torchaudio itself is exercised where it matters here —
the PitchShift transform — and we additionally assert that importing and
using torchaudio never maps libtorch_cuda.so into the process.
"""

import os
import struct
import wave

import torch
import torchaudio

TMP_ROOT = os.environ.get("TORCHAUDIO_TEST_TMP", "/root/.cache/temp")
SAMPLE_RATE = 16000


def _save_wav(path: str, waveform: torch.Tensor, sample_rate: int) -> None:
    """Save [channels, time] float32 waveform as 16-bit PCM WAV (stdlib only)."""
    pcm = (waveform.clamp(-1.0, 1.0) * 32767).to(torch.int16)
    frames = struct.pack(f"<{pcm.numel()}h", *pcm.T.flatten().tolist())
    with wave.open(path, "wb") as f:
        f.setnchannels(waveform.shape[0])
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(frames)


def _load_wav(path: str) -> tuple[torch.Tensor, int]:
    """Load a 16-bit PCM WAV into a [channels, time] float32 waveform."""
    with wave.open(path, "rb") as f:
        channels, sample_rate = f.getnchannels(), f.getframerate()
        frames = f.readframes(f.getnframes())
    samples = struct.unpack(f"<{len(frames) // 2}h", frames)
    waveform = torch.tensor(samples, dtype=torch.float32).reshape(-1, channels).T / 32767
    return waveform, sample_rate


def _make_input(tmp_dir: str) -> str:
    t = torch.arange(SAMPLE_RATE, dtype=torch.float32) / SAMPLE_RATE  # 1 second
    tone = torch.sin(2 * torch.pi * 440.0 * t)
    waveform = torch.stack([tone, tone])  # [channels, time]
    input_path = os.path.join(tmp_dir, "input.wav")
    _save_wav(input_path, waveform, SAMPLE_RATE)
    return input_path


def _assert_no_libtorch_cuda() -> None:
    """The torchaudio build must not drag libtorch_cuda.so into the process."""
    with open("/proc/self/maps") as f:
        mapped = f.read()
    assert "libtorch_cuda" not in mapped, "torchaudio pulled in libtorch_cuda.so; install the CPU wheel instead"


def test_pitch_shift_roundtrip():
    tmp_dir = os.path.join(TMP_ROOT, "torchaudio_pitch_shift")
    os.makedirs(tmp_dir, exist_ok=True)
    input_path = _make_input(tmp_dir)

    # 1. Load audio
    waveform, sample_rate = _load_wav(input_path)

    # waveform shape: [channels, time]
    print("Original shape:", waveform.shape)
    print("Sample rate:", sample_rate)

    # 2. Create pitch shift transform
    pitch_shift = torchaudio.transforms.PitchShift(
        sample_rate=sample_rate,
        n_steps=-2,  # Down 2 semitones
    )

    # 3. Apply pitch shifting
    shifted_waveform = pitch_shift(waveform)

    # 4. Save output
    output_path = os.path.join(tmp_dir, "output_shifted.wav")
    _save_wav(output_path, shifted_waveform, sample_rate)
    print(f"Done! Saved {output_path}")

    assert shifted_waveform.shape == waveform.shape
    reloaded, reloaded_rate = _load_wav(output_path)
    assert reloaded_rate == sample_rate
    assert reloaded.shape == waveform.shape
    # A -2 semitone shift must change the waveform, not return it verbatim.
    assert not torch.allclose(reloaded, waveform)

    _assert_no_libtorch_cuda()


if __name__ == "__main__":
    test_pitch_shift_roundtrip()
