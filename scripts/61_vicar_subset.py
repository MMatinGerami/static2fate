"""Fetch the 13 paired timepoints and published annotation sheet from each staurosporine field."""

import argparse
import io
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import tifffile

from static2fate.forecast import ROOT

RAW = ROOT / "data/raw/vicar_staurosporine"
LINES = ["DU145", "PNT1A", "LNCaP"]
FRAMES = np.arange(0, 121, 10)
LATER_FRAMES = np.arange(120, 361, 10)
MIB = 1024**2


def get_range(url, start, end):
    """Require a partial response, so a failed range request cannot download a whole archive."""
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=40) as r:
                bounds = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                if r.status != 206 or not bounds or tuple(map(int, bounds.groups()[:2])) != (start, end):
                    raise ValueError(f"server did not honor requested byte range {start}..{end}")
                data = r.read(end - start + 1)
                if len(data) != end - start + 1:
                    raise OSError("incomplete archive range")
                return data, int(bounds.group(3))
        except urllib.error.HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 3:
                raise
            delay = int(error.headers.get("Retry-After", 2**attempt))
        except (TimeoutError, OSError):
            if attempt == 3:
                raise
            delay = 2**attempt
        time.sleep(delay)


class RangeArchive(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        _, self.size = get_range(url, 0, 0)
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        self.position = (0, self.position, self.size)[whence] + offset
        if self.position < 0:
            raise OSError("negative archive position")
        return self.position

    def readinto(self, buffer):
        buffer = memoryview(buffer).cast("B")
        count = min(len(buffer), self.size - self.position, 8 * MIB)
        if count <= 0:
            return 0
        data, _ = get_range(self.url, self.position, self.position + count - 1)
        buffer[:count] = data
        self.position += count
        return count


class TiffPrefix(io.BytesIO):
    """Cache only the required start of a ZIP member, including deflated members."""

    def __init__(self, source, size):
        super().__init__()
        self.source = source
        self.size = size
        self.cached = 0

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_END:
            return super().seek(self.size + offset)
        return super().seek(offset, whence)

    def read(self, size=-1):
        start = self.tell()
        end = self.size if size < 0 else min(start + size, self.size)
        if end > 192 * MIB:
            raise ValueError("requested TIFF page exceeds the sampled prefix budget")
        while self.cached < end:
            block = self.source.read(min(8 * MIB, self.size - self.cached))
            if not block:
                raise EOFError("unexpected end of TIFF")
            super().seek(self.cached)
            self.cached += super().write(block)
        super().seek(start)
        return super().read(size)

    def readinto(self, buffer):
        buffer = memoryview(buffer).cast("B")
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def archive(record, filename):
    url = f"https://zenodo.org/records/{record}/files/{filename}"
    return zipfile.ZipFile(io.BufferedReader(RangeArchive(url), buffer_size=64 * 1024))


def sampled_pages(zipped, name, frames):
    member = zipped.getinfo(name)
    with zipped.open(member) as stream, TiffPrefix(stream, member.file_size) as prefix:
        with tifffile.TiffFile(prefix) as tif:
            pages = [tif.pages[int(frame)].asarray(maxworkers=1) for frame in frames]
    return np.stack(pages)


def fetch(line, later=False):
    frames = LATER_FRAMES if later else FRAMES
    suffix = "_6to18.npz" if later else ".npz"
    RAW.mkdir(parents=True, exist_ok=True)
    if all((RAW / f"{line}_st_{i}{suffix}").is_file() for i in range(1, 8)):
        return
    with (
        archive(4531900, line + "_fluorescence.zip") as fluorescence,
        archive(2601562, f"QPI_annotated_timelapse_{line}.zip") as annotations,
    ):
        for field in range(1, 8):
            stem = f"{line}_st_{field}"
            dest = RAW / (stem + suffix)
            if dest.exists():
                continue
            blue = sampled_pages(fluorescence, f"BLUE_{stem}.tif", frames)
            mask = sampled_pages(annotations, f"mask_{stem}.tif", frames)
            if blue.shape != mask.shape or blue.shape != (len(frames), 600, 600) or not np.isfinite(blue).all():
                raise ValueError(f"invalid paired images in {stem}")
            ids = mask.astype(np.uint16)
            if not np.array_equal(ids, mask):
                raise ValueError(f"unexpected label values in {stem}")
            sheet = annotations.read(f"labels_{stem}.xlsx")
            with tempfile.TemporaryDirectory(dir=RAW) as tmp:
                local = Path(tmp) / dest.name
                np.savez_compressed(
                    local, blue=blue, mask=ids, frames=frames, labels_xlsx=np.frombuffer(sheet, dtype="uint8")
                )
                local.replace(dest)
            print(f"{stem}: {dest.stat().st_size / MIB:.1f} MiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lines", nargs="+", choices=LINES, default=LINES)
    parser.add_argument("--later-du145", action="store_true", help="retrieve the two later DU145 windows")
    args = parser.parse_args()
    if args.later_du145:
        fetch("DU145", later=True)
    else:
        for line in args.lines:
            fetch(line)
