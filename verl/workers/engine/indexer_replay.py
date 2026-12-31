# Copyright 2026 Individual Contributor: Zupeng Wang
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

"""Read vLLM AuxOutput indexer objects and replay sparse-attention query rows.

The wire layout follows the companion codec for vllm-project/vllm#45221.
Set ``+trainer.v1.indexer_topk_replay=true`` for an FSDP actor that accepts
the ``indexer_topk_replay`` forward keyword. Supply one raw array or serialized
object per trajectory in an ``indexer_topk`` NonTensorStack. Indices are
sequence-local even in a packed forward. Slice queries without renumbering keys.
"""

import json
import math
import zlib
from collections.abc import Iterator, Sequence
from functools import cached_property
from typing import NamedTuple

import numpy as np
import torch
from safetensors import SafetensorError
from safetensors.numpy import load
from tensordict import TensorDict

from verl.utils.tensor import tensordict_utils as tu

Payload = bytes | bytearray | memoryview | np.ndarray
_ALL_TOKENS = slice(None)
_ENCODING = "indexer_topk_delta_bitpack"
_CHECKSUM_KEYS = {"crc32", "xxh3_64", "checksum"}


def _verify_checksum(fields: dict[str, np.ndarray], metadata: dict[str, str]) -> None:
    """Verify the complete object, including other fields and the unmodified codec description."""
    keys = _CHECKSUM_KEYS.intersection(metadata)
    if not metadata or (keys == {"checksum"} and metadata["checksum"] == "none"):
        return
    if len(keys) != 1 or "checksum" in keys:
        raise ValueError("missing or conflicting AuxOutput checksum metadata")
    algo = keys.pop()
    rest = sorted((k, v) for k, v in metadata.items() if k != algo)
    chunks = [json.dumps(rest).encode()]
    for name, field in sorted(fields.items()):
        chunks.append(f"{name}:{field.dtype.str}:{field.shape}".encode())
        if field.size:
            chunks.append(memoryview(field).cast("B"))
    if algo == "crc32":
        crc = 0
        for chunk in chunks:
            crc = zlib.crc32(chunk, crc)
        actual = f"{crc:08x}"
    else:
        try:
            import xxhash
        except ImportError as exc:
            raise ValueError("xxh3_64 verification requires xxhash") from exc
        digest = xxhash.xxh3_64()
        for chunk in chunks:
            digest.update(chunk)
        actual = digest.hexdigest()
    if actual != metadata[algo]:
        raise ValueError(f"indexer_topk AuxOutput {algo} checksum mismatch")


def _read_object(payload: Payload) -> tuple[np.ndarray, dict | None]:
    if isinstance(payload, np.ndarray):
        return payload, None
    if not isinstance(payload, bytes | bytearray | memoryview):
        raise ValueError("expected indexer_topk NumPy array or Safetensors bytes")
    data = bytes(payload)
    try:
        # Let Safetensors validate tensor shapes, offsets, overlaps and the exact
        # buffer length. Its in-memory NumPy API does not expose the metadata.
        fields = load(data)
        size = int.from_bytes(data[:8], "little")
        metadata = json.loads(data[8 : 8 + size]).get("__metadata__", {})
    except (SafetensorError, ValueError, TypeError, OverflowError, KeyError, RecursionError) as exc:
        raise ValueError("invalid or truncated indexer_topk Safetensors object") from exc
    if "indexer_topk" not in fields:
        raise ValueError("missing indexer_topk field")
    if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
        raise ValueError("invalid Safetensors metadata")
    flat = "original_shape" in metadata and "indexer_topk_codec" not in metadata
    if not flat or _CHECKSUM_KEYS.intersection(metadata):
        _verify_checksum(fields, metadata)
    try:
        if flat:
            # A flat header describes positional reuse unless explicit modes
            # are supplied. vLLM's nested descriptor always carries its modes.
            widths = json.loads(metadata["bit_widths"])
            layout = {
                "encoding": metadata["encoding"],
                "codec_version": json.loads(metadata["codec_version"]),
                "original_shape": json.loads(metadata["original_shape"]),
                "dtype": metadata.get("dtype", "int32"),
                "layer_axis": json.loads(metadata.get("layer_axis", "0")),
                "bit_widths": widths,
                "modes": json.loads(metadata["modes"])
                if "modes" in metadata
                else ["plain"] + ["copy"] * (len(widths) - 1),
            }
        elif "indexer_topk_codec" in metadata:
            layout = json.loads(metadata["indexer_topk_codec"])
        else:
            return fields["indexer_topk"], None
    except (KeyError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError("invalid indexer_topk_codec JSON metadata") from exc
    if not isinstance(layout, dict):
        raise ValueError("invalid indexer_topk_codec layout")
    return fields["indexer_topk"], layout


def _bits(data: np.ndarray, start: int, count: int) -> np.ndarray:
    """Unpack only the bytes intersecting the requested little-endian bit range."""
    block = data[start // 8 : (start + count + 7) // 8]
    offset = start % 8
    return np.unpackbits(block, bitorder="little")[offset : offset + count]


class _Frame(NamedTuple):
    mode: str
    width: int
    mask: np.ndarray | None
    values: np.ndarray
    count: int

    def unpack(self, start: int, size: int) -> np.ndarray:
        # v1 stores the low bytes in byte planes, then the remaining high
        # bits in bit planes. Plane strides refer to the *unsliced* residuals.
        result = np.zeros(size, dtype="<u4")
        whole, tail = divmod(self.width, 8)
        octets = result.view(np.uint8).reshape(size, 4)
        for plane in range(whole):
            offset = plane * self.count + start
            octets[:, plane] = self.values[offset : offset + size]
        for bit in range(tail):
            offset = (8 * whole + bit) * self.count + start
            octets[:, whole] |= _bits(self.values, offset, size) << bit
        return result


def _frames(data: np.ndarray, layout: dict) -> tuple[tuple[int, int, int], list[_Frame]]:
    version = layout.get("codec_version")
    if type(version) is not int or version != 1:
        raise ValueError(f"unsupported indexer_topk codec_version {version!r}")
    if layout.get("encoding") != _ENCODING or layout.get("dtype") != "int32":
        raise ValueError("invalid indexer_topk encoding or dtype")
    shape = layout.get("shape", layout.get("original_shape"))
    axis = layout.get("layer_axis")
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or any(type(d) is not int or d <= 0 for d in shape)
        or layout.get("original_shape", shape) != shape
        or type(axis) is not int
        or axis not in (0, 1)
        or data.ndim != 1
        or data.dtype != np.uint8
        or math.prod(shape) > data.size * 8
    ):
        raise ValueError("invalid indexer_topk shape, layer_axis or packed buffer")
    layers, tokens, topk = shape[axis], shape[1 - axis], shape[2]
    modes, widths = layout.get("modes"), layout.get("bit_widths")
    if not all(isinstance(items, list) and len(items) == layers for items in (modes, widths)):
        raise ValueError("indexer_topk modes and bit_widths must match the layer count")

    offset = 0

    def take(nbits: int) -> np.ndarray:
        nonlocal offset
        begin = offset
        offset += (nbits + 7) // 8
        if offset > data.size:
            raise ValueError("truncated indexer_topk layer")
        if nbits % 8 and int(data[offset - 1]) >> (nbits % 8):
            raise ValueError("nonzero indexer_topk padding bits")
        return data[begin:offset]

    frames = []
    for mode, width in zip(modes, widths, strict=True):
        if type(width) is not int or not 0 <= width <= 32:
            raise ValueError("invalid indexer_topk bit width")
        count = tokens * topk
        mask = None
        if mode in ("copy", "set") and frames:
            mask = take(count)
            count -= int.from_bytes(mask, "little").bit_count()
        elif mode not in ("plain", "gap") or not width:
            raise ValueError("invalid indexer_topk mode or first layer")
        frames.append(_Frame(mode, width, mask, take(count * width), count))
    if offset != data.size:
        raise ValueError("trailing indexer_topk data")
    return (layers, tokens, topk), frames


class _Indexer:
    """Validated object with a streaming decoder for a contiguous range of queries."""

    def __init__(self, payload: Payload):
        self.data, layout = _read_object(payload)
        if layout is not None:
            self.shape, self.frames = _frames(self.data, layout)
        else:
            if self.data.dtype != np.int32 or self.data.ndim != 3 or not self.data.shape[0] or not self.data.shape[2]:
                raise ValueError("raw indexer_topk must have int32 shape [layers, tokens, topk]")
            self.shape = self.data.shape
            self.frames = []

    def layers(
        self, start: int, stop: int, *, seek: int = 0, checkpoints: dict[int, np.ndarray] | None = None
    ) -> Iterator[np.ndarray]:
        """Stream from seek, using checkpoints scoped to this sequence and query slice."""
        if not self.frames:
            for layer in self.data[seek:, start:stop]:
                if np.any(layer < -1):
                    raise ValueError("invalid negative indexer_topk index")
                yield layer
            return

        topk = self.shape[2]
        first, size = start * topk, (stop - start) * topk
        # A plain/gap frame is independently decodable. For a chain of
        # copy/set deltas, resume from the closest retained predecessor.
        begin = seek
        while self.frames[begin].mask is not None and (checkpoints is None or begin not in checkpoints):
            begin -= 1
        previous = None
        if checkpoints is not None and begin in checkpoints:
            previous = checkpoints[begin]
            if begin == seek:
                yield previous
            begin += 1

        stride = math.isqrt(len(self.frames) - 1) + 1
        for idx in range(begin, len(self.frames)):
            frame = self.frames[idx]
            offset, count = first, size
            if frame.mask is not None:
                # Reuse bits address slots in the previous layer. Skip the
                # residuals for earlier queries without unpacking those queries.
                full, rem = divmod(first, 8)
                offset -= int.from_bytes(frame.mask[:full], "little").bit_count()
                if rem:
                    offset -= (int(frame.mask[full]) & ((1 << rem) - 1)).bit_count()
                reuse = _bits(frame.mask, first, size).view(bool)
                count -= np.count_nonzero(reuse)
            values = frame.unpack(offset, count)
            if frame.mode == "gap":
                gaps = values.reshape(-1, topk)
                values = gaps.cumsum(axis=1, dtype=np.uint64)
                values[gaps == 0] = 0
            if (frame.width == 32 or frame.mode == "gap") and values.max(initial=0) > 2**31:
                raise ValueError("out-of-range indexer_topk index")
            # Zero denotes -1, including zero-width residuals.
            decoded = (values - 1).astype("<i4", copy=False)
            if frame.mask is None:
                previous = decoded.reshape(-1, topk)
            else:
                previous = previous.copy()
                previous.reshape(-1)[~reuse] = decoded
                if frame.mode == "set":
                    # Reused keys can move ranks. Unsigned order keeps -1 last.
                    previous.view("<u4").sort(axis=1)
            # The next delta copies previous before writing, so a checkpoint
            # owns the decoded slice without an extra copy or a device tensor.
            if checkpoints is not None and idx % stride == 0:
                checkpoints[idx] = previous
            if idx >= seek:
                yield previous


def decode_indexer_topk(payload: Payload, *, token_slice: slice = _ALL_TOKENS) -> np.ndarray:
    """Decode raw or packed AuxOutput to int32 [layers, selected tokens, topk]."""
    indexer = _Indexer(payload)
    start, stop, step = token_slice.indices(indexer.shape[1])
    if step != 1:
        raise ValueError("indexer_topk requires a contiguous token slice")
    layers, _, topk = indexer.shape
    output = np.empty((layers, max(0, stop - start), topk), dtype=np.int32)
    for i, layer in enumerate(indexer.layers(start, max(start, stop))):
        output[i] = layer
    return output


class IndexerTopkReplayConsumer:
    """Lazy per-forward replay over a micro-batch of sequence-local objects.

    Supply a dense attention mask for [batch, seq, topk] output, or sequence
    lengths for [1, packed_seq, topk]. Each object contains one row per real
    input query, in prompt-then-response order. Given response lengths, the
    final sampled token may lack a query. Response loss masks never remove
    context tokens. A None object denotes a synthetic padding sample.
    Forward-only access retains just the current layer. The first backward
    seek enables at most ceil(sqrt(layers)) CPU int32 checkpoints per compressed
    sequence, each of shape [selected queries, topk]. Raw arrays seek directly.
    """

    def __init__(
        self,
        payloads: Sequence[Payload | None],
        attention_mask: torch.Tensor | None = None,
        *,
        lengths: Sequence[int] | None = None,
        response_lengths: Sequence[int] | None = None,
        pad_size: int = 0,
        token_slice: slice = _ALL_TOKENS,
        dtype: torch.dtype = torch.int32,
        device: torch.device | str | None = None,
    ):
        if dtype not in (torch.int32, torch.int64):
            raise ValueError("indexer_topk replay dtype must be int32 or int64")
        if attention_mask is not None:
            if lengths is not None or pad_size or attention_mask.ndim != 2:
                raise ValueError("expected a dense [batch, seq] attention_mask or packed lengths")
            batch, width = attention_mask.shape
            positions = [np.flatnonzero(row) for row in attention_mask.bool().cpu().numpy()]
            device = device or attention_mask.device
        else:
            if lengths is None or any(n < 0 for n in lengths) or pad_size < 0:
                raise ValueError("expected nonnegative packed sequence lengths and pad_size")
            batch, width = 1, sum(lengths) + pad_size
            offsets = np.cumsum([0, *lengths])
            positions = [np.arange(a, b) for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
        if len(positions) != len(payloads) or not any(obj is not None for obj in payloads):
            raise ValueError("expected one indexer_topk payload per micro-batch sequence")
        if response_lengths is not None and len(response_lengths) != len(payloads):
            raise ValueError("expected one response length per sequence")
        start, stop, step = token_slice.indices(width)
        if step != 1:
            raise ValueError("indexer_topk requires a contiguous token slice")
        self._shape = (batch, max(0, stop - start))
        self._dtype, self._device = dtype, device
        self._rows = []
        for i, (payload, pos) in enumerate(zip(payloads, positions, strict=True)):
            if payload is None:
                continue
            lo, hi = pos.searchsorted([start, max(start, stop)]).tolist()
            response = response_lengths[i] if response_lengths is not None else 0
            if not 0 <= response <= len(pos):
                raise ValueError("indexer_topk response length outside the input sequence")
            batch_idx = i if attention_mask is not None else 0
            self._rows.append((payload, len(pos), response, lo, hi, batch_idx, pos[lo:hi] - start))
        self._current = -1
        self._streams = []
        self._checkpoints: dict[_Indexer, dict[int, np.ndarray]] = {}

    @classmethod
    def from_micro_batch(cls, data: TensorDict, *, pad_size: int, rank: int, local_length: int):
        """Bind a V1 jagged batch after reordering, static padding and the Ulysses split."""
        payloads = tu.get(data, "indexer_topk")
        ids = data["input_ids"]
        if not isinstance(payloads, list) or len(payloads) != ids.shape[0]:
            raise ValueError("indexer_topk replay requires a per-sample NonTensorStack of payloads")
        response_mask = data.get("response_mask")
        if any(payload is None for payload in payloads):
            if response_mask is not None and any(
                payload is None and row.any().item()
                for payload, row in zip(payloads, response_mask.unbind(), strict=True)
            ):
                raise ValueError("missing indexer_topk on a non-padding response")
            if all(payload is None for payload in payloads):
                return None
        start = rank * local_length
        if rank < 0 or local_length < 0 or start + local_length > ids.values().numel() + pad_size:
            raise ValueError("invalid indexer_topk packed sequence slice")
        return cls(
            payloads,
            lengths=ids.offsets().diff().tolist(),
            response_lengths=response_mask.offsets().diff().tolist() if response_mask is not None else None,
            pad_size=pad_size,
            token_slice=slice(start, start + local_length),
            device=ids.device,
        )

    @cached_property
    def _sources(self):
        # Parse and verify once even if backward revisits earlier layers.
        sources = []
        for payload, length, response, lo, hi, batch, positions in self._rows:
            source = _Indexer(payload)
            layers, tokens, topk = source.shape
            if response and tokens == length - 1:
                # A sampled final token needs no model call. Its predecessor
                # still supplies the log probability of that final response.
                lo, hi = min(lo, tokens), min(hi, tokens)
                positions = positions[: hi - lo]
            elif tokens != length:
                raise ValueError(f"indexer_topk has {tokens} query rows for {length} input tokens")
            if sources and (layers, topk) != (self._layers, self._topk):
                raise ValueError("indexer_topk layer count and topk must agree across the micro-batch")
            self._layers, self._topk = layers, topk
            sources.append((source, lo, hi, batch, positions))
        return sources

    def get_layer_topk(self, layer_idx: int) -> torch.Tensor:
        """Return [batch, seq, topk] for a zero-based layer, with -1 at padding positions."""
        if type(layer_idx) is not int or layer_idx < 0:
            raise IndexError(f"invalid indexer_topk layer {layer_idx!r}")
        if layer_idx == self._current:
            return self._result
        sources = self._sources
        if layer_idx >= self._layers:
            raise IndexError(f"indexer_topk layer {layer_idx} outside [0, {self._layers})")
        if not self._streams or layer_idx < self._current:
            # Populate checkpoints only on an actual rewind. This also works
            # with reentrant checkpointing, where forward runs under no_grad.
            if self._streams and not self._checkpoints:
                self._checkpoints = {src: {} for src, *_ in sources if src.frames}
            self._streams = [
                (src.layers(lo, hi, seek=layer_idx, checkpoints=self._checkpoints.get(src)), b, pos)
                for src, lo, hi, b, pos in sources
            ]
            steps = 1  # the new streams yield the requested layer first
        else:
            steps = layer_idx - self._current

        output = np.full((*self._shape, self._topk), -1, np.int32)
        for stream, batch, positions in self._streams:
            for _ in range(steps):
                layer = next(stream)
            output[batch, positions] = layer
        self._result = torch.from_numpy(output).to(device=self._device, dtype=self._dtype)
        self._current = layer_idx
        return self._result
