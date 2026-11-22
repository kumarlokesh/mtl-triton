"""device_print and device_assert through a debug buffer.

A kernel that prints or asserts takes one more buffer, last (mtl_triton._C
writes the kernel side). The launcher fills in its header before the kernel,
waits for the kernel, then prints the records and raises for a failed assert.

Layout, in 32-bit words: 0 the next free word; 1 the capacity in words; 2 the
records dropped because the buffer was full; 3 set by the first failing
assert, which writes 4 its assert id, 5 to 7 its program id and 8 its thread.
Records start at word 16: the format id plus one, the thread, then the values
(two words for 64-bit values and pointers, low word first).
"""

from __future__ import annotations

import os
import re
import struct
import sys
import warnings
from typing import Any

DEFAULT_BYTES = 1 << 20
HEADER_WORDS = 16
_WORDS = {"i": 1, "u": 1, "f": 1, "I": 2, "U": 2, "p": 2}
_SPEC = re.compile(r"%([-+ #0]*)(\d*)(?:\.(\d+))?(?:hh|h|ll|l|L|z|j|t)?([diouxXeEfFgGaAcsp%])")


def buffer_words() -> int:
    size = int(os.environ.get("MTL_TRITON_DEBUG_BUFFER_BYTES", DEFAULT_BYTES))
    return max(HEADER_WORDS + 64, size // 4)


def _value(kind: str, words: list[int]) -> int | float:
    if kind == "f":
        return float(struct.unpack("<f", struct.pack("<I", words[0]))[0])
    if kind in "IUp":
        bits = words[0] | (words[1] << 32)
        return bits - (1 << 64) if kind == "I" and bits >= 1 << 63 else bits
    bits = words[0]
    return bits - (1 << 32) if kind == "i" and bits >= 1 << 31 else bits


def format_record(fmt: str, kinds: str, values: list[int | float]) -> str:
    """C printf formatting of the record's values, as the CUDA backend prints."""
    out: list[str] = []
    pos = 0
    index = 0
    for m in _SPEC.finditer(fmt):
        out.append(fmt[pos : m.start()])
        pos = m.end()
        flags, width, precision, conv = m.groups()
        if conv == "%":
            out.append("%")
            continue
        value, kind = values[index], kinds[index]
        index += 1
        spec = "%" + flags + width + (f".{precision}" if precision else "")
        if conv in "aA":
            text = float(value).hex()
            out.append(text.rjust(int(width)) if width else text)
        elif conv == "p":
            out.append(hex(int(value)))
        elif conv in "xXou":
            bits = 64 if kind in "IUp" else 32
            out.append((spec + ("d" if conv == "u" else conv)) % (int(value) & ((1 << bits) - 1)))
        elif conv in "di":
            out.append((spec + "d") % int(value))
        else:
            out.append((spec + conv) % value)
    out.append(fmt[pos:])
    return "".join(out)


class DebugBuffer:
    """The debug buffer of one compiled kernel."""

    def __init__(self, debug: dict[str, Any], name: str) -> None:
        self.formats = [(str(f), str(k)) for f, k in debug["formats"]]
        self.asserts = [tuple(a) for a in debug["asserts"]]
        self.name = name
        self.words = buffer_words()
        self.tensor: Any = None

    def prepare(self) -> Any:
        """A cleared buffer, to bind as the kernel's last argument."""
        import torch

        if self.tensor is None:
            self.tensor = torch.zeros(self.words, dtype=torch.int32, device="mps")
        else:
            self.tensor.zero_()
        header = torch.zeros(HEADER_WORDS, dtype=torch.int32)
        header[0], header[1] = HEADER_WORDS, self.words
        self.tensor[:HEADER_WORDS].copy_(header)
        return self.tensor

    def report(self) -> None:
        """After the kernel: print its records, then raise if an assert failed."""
        import torch

        torch.mps.synchronize()
        data = [w & 0xFFFFFFFF for w in self.tensor.cpu().tolist()]
        end = min(data[0], self.words)
        records = []
        pos = HEADER_WORDS
        while pos + 2 <= end and data[pos] != 0:
            fmt, kinds = self.formats[data[pos] - 1]
            tid = data[pos + 1]
            values: list[int | float] = []
            at = pos + 2
            for kind in kinds:
                n = _WORDS[kind]
                values.append(_value(kind, data[at : at + n]))
                at += n
            if at > end:
                break
            # The program id is the first three values of every record.
            records.append((tuple(values[:3]), tid, pos, format_record(fmt, kinds, values)))
            pos = at
        records.sort(key=lambda r: (r[0], r[1], r[2]))
        if records:
            sys.stdout.write("".join(r[3] for r in records))
            sys.stdout.flush()
        if data[2]:
            warnings.warn(
                f"mtl-triton: {data[2]} device_print records of {self.name!r} were dropped "
                f"because the debug buffer ({self.words * 4} bytes) was full; set "
                "MTL_TRITON_DEBUG_BUFFER_BYTES to enlarge it",
                stacklevel=3,
            )
        if data[3]:
            message, file, func, line = self.asserts[data[4]]
            raise AssertionError(
                f"{file}:{line}: {func}: block: [{data[5]}, {data[6]}, {data[7]}], "
                f"thread: [{data[8]}, 0, 0] Assertion `{message}` failed."
            )
