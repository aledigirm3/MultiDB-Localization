"""Streaming reader for large retrieval catalogs."""

import json
import re


def iter_array(path):
    """Read large top-level JSON arrays without retaining the file in memory."""
    decoder = json.JSONDecoder()
    whitespace = re.compile(r"[ \t\r\n]*")
    with path.open(encoding="utf-8-sig") as file:
        buffer = file.read(1 << 20)
        offset = 0

        def delimiter():
            nonlocal buffer, offset
            while True:
                offset = whitespace.match(buffer, offset).end()
                if offset < len(buffer):
                    return buffer[offset]
                buffer, offset = file.read(1 << 20), 0
                if not buffer:
                    raise ValueError(f"Unterminated JSON array in {path}")

        if delimiter() != "[":
            raise ValueError(f"Expected a JSON array in {path}")
        offset += 1
        if delimiter() == "]":
            return
        while True:
            delimiter()
            while True:
                try:
                    value, end = decoder.raw_decode(buffer, offset)
                except json.JSONDecodeError:
                    chunk = file.read(1 << 20)
                    if not chunk:
                        raise
                    buffer, offset = buffer[offset:] + chunk, 0
                else:
                    break
            yield value
            offset = end
            next_delimiter = delimiter()
            if next_delimiter == "]":
                return
            if next_delimiter != ",":
                raise ValueError(f"Expected an array separator in {path}")
            offset += 1
