"""Write the traced sample's full-resolution RGBA alpha mask using stdlib only."""
from pathlib import Path
import struct
import zlib


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(
        ">I", zlib.crc32(kind + data) & 0xFFFFFFFF
    )


def create_mask():
    width = height = 1024
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # PNG filter: none
        for x in range(width):
            # Supersample boundary coverage so the overlay is antialiased.
            covered = sum(
                ((x + dx - 512) / 202) ** 2 + ((y + dy - 518) / 201) ** 2 <= 1
                for dx, dy in ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75))
            )
            rows.extend((255, 255, 255, round(covered * 255 / 4)))
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(rows), 9))
    png += chunk(b"IEND", b"")
    destination = Path(__file__).resolve().parents[1] / "MISO/Resources/ReferenceMask.png"
    destination.write_bytes(png)
    print(f"Generated {destination.name}: {width}x{height}, {len(png)} bytes")


if __name__ == "__main__":
    create_mask()
