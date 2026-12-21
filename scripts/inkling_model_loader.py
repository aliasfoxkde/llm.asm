#!/usr/bin/env python3
"""Load and execute Inkling models from GGUF files."""

from __future__ import annotations

import argparse
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class GGUFHeader:
    """GGUF file header."""

    magic: int
    version: int
    tensor_count: int
    metadata_kv_count: int
    alignment: int


@dataclass
class TensorInfo:
    """Tensor metadata."""

    name: str
    n_dimensions: int
    dimensions: list[int]
    ggml_type: int
    offset: int


class GGUFReader:
    """Read GGUF files and extract tensor metadata."""

    def __init__(self, path: Path):
        self.path = path
        self.header: GGUFHeader | None = None
        self.tensors: list[TensorInfo] = []
        self.metadata: dict[str, Any] = {}
        self.data_offset: int = 0

    def _read_string(self, f) -> str:
        """Read a length-prefixed UTF-8 string."""
        length = struct.unpack("<Q", f.read(8))[0]
        result: str = f.read(length).decode("utf-8")
        return result

    def _read_metadata_value(self, f, ggml_type: int) -> Any:
        """Read a metadata value by type."""
        # GGML types: 0=uint8, 1=int8, 2=uint16, 3=int16, 4=uint32, 5=int32,
        # 6=float32, 7=bool, 8=string, 9=array, 10=uint64, 11=int64, 12=float64
        if ggml_type == 0:
            return struct.unpack("<B", f.read(1))[0]
        elif ggml_type == 1:
            return struct.unpack("<b", f.read(1))[0]
        elif ggml_type == 2:
            return struct.unpack("<H", f.read(2))[0]
        elif ggml_type == 3:
            return struct.unpack("<h", f.read(2))[0]
        elif ggml_type == 4:
            return struct.unpack("<I", f.read(4))[0]
        elif ggml_type == 5:
            return struct.unpack("<i", f.read(4))[0]
        elif ggml_type == 6:
            return struct.unpack("<f", f.read(4))[0]
        elif ggml_type == 7:
            return struct.unpack("<B", f.read(1))[0] != 0
        elif ggml_type == 8:
            return self._read_string(f)
        elif ggml_type == 10:
            return struct.unpack("<Q", f.read(8))[0]
        elif ggml_type == 11:
            return struct.unpack("<q", f.read(8))[0]
        elif ggml_type == 12:
            return struct.unpack("<d", f.read(8))[0]
        else:
            raise ValueError(f"Unsupported GGML type: {ggml_type}")

    def read_header(self) -> GGUFHeader:
        """Read and validate GGUF header."""
        with open(self.path, "rb") as f:
            magic = struct.unpack("<I", f.read(4))[0]
            if magic != 0x46554747:  # "GGUF" little-endian
                raise ValueError(f"Not a GGUF file: {self.path}")

            version = struct.unpack("<I", f.read(4))[0]
            if version < 2 or version > 3:
                raise ValueError(f"Unsupported GGUF version: {version}")

            tensor_count = struct.unpack("<Q", f.read(8))[0]
            metadata_kv_count = struct.unpack("<Q", f.read(8))[0]

            header = GGUFHeader(
                magic=magic,
                version=version,
                tensor_count=tensor_count,
                metadata_kv_count=metadata_kv_count,
                alignment=32,
            )

            # Read alignment (v2+)
            if version >= 2:
                header.alignment = struct.unpack("<Q", f.read(8))[0]

            self.header = header
            return header

    def read_metadata(self) -> dict[str, Any]:
        """Read metadata key-value pairs."""
        if not self.header:
            raise ValueError("Header not read")

        with open(self.path, "rb") as f:
            f.seek(4 + 4 + 8 + 8)  # Skip magic, version, counts
            if self.header.version >= 2:
                f.seek(4 + 4 + 8 + 8 + 8)  # Skip alignment too

            for _ in range(self.header.metadata_kv_count):
                key = self._read_string(f)
                ggml_type = struct.unpack("<I", f.read(4))[0]
                value = self._read_metadata_value(f, ggml_type)
                self.metadata[key] = value

            return self.metadata

    def read_tensors(self) -> list[TensorInfo]:
        """Read tensor metadata."""
        if not self.header:
            raise ValueError("Header not read")

        with open(self.path, "rb") as f:
            # Skip to tensor section
            f.seek(4 + 4 + 8 + 8)  # Skip magic, version, counts
            if self.header.version >= 2:
                f.seek(4 + 4 + 8 + 8 + 8)  # Skip alignment

            # Skip metadata
            for _ in range(self.header.metadata_kv_count):
                self._read_string(f)
                ggml_type = struct.unpack("<I", f.read(4))[0]
                self._read_metadata_value(f, ggml_type)

            # Read tensors
            for _ in range(self.header.tensor_count):
                name = self._read_string(f)
                n_dimensions = struct.unpack("<I", f.read(4))[0]
                dimensions = [struct.unpack("<Q", f.read(8))[0] for _ in range(n_dimensions)]
                ggml_type = struct.unpack("<I", f.read(4))[0]
                offset = struct.unpack("<Q", f.read(8))[0]

                self.tensors.append(
                    TensorInfo(
                        name=name,
                        n_dimensions=n_dimensions,
                        dimensions=dimensions,
                        ggml_type=ggml_type,
                        offset=offset,
                    )
                )

            # Data offset is after all tensor metadata
            self.data_offset = f.tell()

            return self.tensors

    def read_tensor_data(self, tensor: TensorInfo) -> np.ndarray:
        """Read raw tensor data."""
        with open(self.path, "rb") as f:
            f.seek(self.data_offset + tensor.offset)
            # Calculate size based on type
            # For now, just read a reasonable amount
            # Real implementation would calculate based on ggml_type
            size = 1024 * 1024  # 1MB placeholder
            return np.frombuffer(f.read(size), dtype=np.uint8)


class InklingModelLoader:
    """Load and execute Inkling models."""

    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.reader = GGUFReader(model_path)
        self.loaded = False

    def load(self) -> None:
        """Load model metadata and tensors."""
        self.reader.read_header()
        self.reader.read_metadata()
        self.reader.read_tensors()
        self.loaded = True

    def get_tensor(self, name: str) -> np.ndarray | None:
        """Get tensor data by name."""
        if not self.loaded:
            raise ValueError("Model not loaded")

        for tensor in self.reader.tensors:
            if tensor.name == name:
                return self.reader.read_tensor_data(tensor)

        return None

    def list_tensors(self) -> list[str]:
        """List all tensor names."""
        if not self.loaded:
            raise ValueError("Model not loaded")

        return [t.name for t in self.reader.tensors]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Model GGUF path")
    parser.add_argument("--list-tensors", action="store_true", help="List tensor names")
    parser.add_argument("--tensor", type=str, help="Read specific tensor")
    args = parser.parse_args()

    try:
        loader = InklingModelLoader(args.model)
        loader.load()

        if args.list_tensors:
            print(f"Model: {args.model.name}")
            print(f"Tensors: {len(loader.list_tensors())}")
            for name in loader.list_tensors()[:20]:
                print(f"  {name}")
            if len(loader.list_tensors()) > 20:
                print(f"  ... and {len(loader.list_tensors()) - 20} more")
        elif args.tensor:
            data = loader.get_tensor(args.tensor)
            if data is None:
                print(f"Tensor not found: {args.tensor}", file=sys.stderr)
                return 1
            print(f"Tensor: {args.tensor}")
            print(f"Shape: {data.shape}")
            print(f"Dtype: {data.dtype}")
            print(f"Size: {data.nbytes} bytes")
        else:
            print(f"Model: {args.model.name}")
            print(f"Loaded: {loader.loaded}")
            print(f"Tensors: {len(loader.list_tensors())}")

        return 0

    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
