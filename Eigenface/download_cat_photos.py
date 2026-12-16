import os
import struct
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

# "Cat Individual Images" on Kaggle (CC BY 4.0): https://www.kaggle.com/datasets/timost1234/cat-individuals
# The whole archive is 11 GB, so we read its table of contents over HTTP
# and download only the photos we need.

DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/timost1234/cat-individuals"
OUTPUT_DIR = "cat_photos_raw"
PHOTOS_PER_CAT = 20

# The 40 cats used in this project: those whose first 20 photos gave at least
# 10 detected faces in prepare_cat_faces.py.
CATS = ["0001", "0004", "0005", "0006", "0015", "0016", "0018", "0021", "0024", "0026", "0028",
        "0029", "0030", "0031", "0036", "0042", "0043", "0046", "0047", "0050", "0051", "0053", "0057",
        "0059", "0060", "0061", "0062", "0063", "0064", "0065", "0066", "0068", "0071", "0072", "0073",
        "0075", "0076", "0077", "0078", "0079"]
BLOCK_SIZE = 1 << 20


class RemoteFile:
    """A read-only file on a web server, read piece by piece with HTTP range requests."""

    def __init__(self, url):
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request) as response:
            self.url = response.url
            self.size = int(response.headers["Content-Range"].split("/")[1])
        self.position = 0
        self.blocks = {}

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence == 0:
            self.position = offset
        elif whence == 1:
            self.position += offset
        else:
            self.position = self.size + offset
        return self.position

    def read_range(self, start, end):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    return response.read()
            except OSError:
                if attempt == 2:
                    raise

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.position
        n = min(n, self.size - self.position)
        pieces = []
        while n > 0:
            block, offset = divmod(self.position, BLOCK_SIZE)
            if block not in self.blocks:
                start = block * BLOCK_SIZE
                self.blocks[block] = self.read_range(start, min(start + BLOCK_SIZE, self.size) - 1)
            piece = self.blocks[block][offset:offset + n]
            pieces.append(piece)
            self.position += len(piece)
            n -= len(piece)
        return b"".join(pieces)


def download_one_photo(remote, info, target):
    start = info.header_offset
    blob = remote.read_range(start, start + 30 + 1024 + info.compress_size)
    name_length, extra_length = struct.unpack("<HH", blob[26:30])
    data_start = 30 + name_length + extra_length
    data = blob[data_start:data_start + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompressobj(-15).decompress(data)
    assert zlib.crc32(data) == info.CRC, f"corrupt download: {info.filename}"
    with open(target, "wb") as file:
        file.write(data)


# Step 1: Read the archive's table of contents and group the photos by cat

remote = RemoteFile(DATASET_URL)
archive = zipfile.ZipFile(remote)

photos_by_cat = defaultdict(list)
for info in archive.infolist():
    parts = info.filename.split("/")
    if len(parts) == 3 and info.filename.lower().endswith((".jpg", ".jpeg")):
        photos_by_cat[parts[1]].append(info)


# Step 2: List the first 20 photos of each of our cats

jobs = []
for cat in CATS:
    os.makedirs(os.path.join(OUTPUT_DIR, cat), exist_ok=True)
    for info in sorted(photos_by_cat[cat], key=lambda info: info.filename)[:PHOTOS_PER_CAT]:
        target = os.path.join(OUTPUT_DIR, cat, os.path.basename(info.filename))
        if not os.path.exists(target):
            jobs.append((info, target))


# Step 3: Download the chosen photos, 16 at a time

print(f"Downloading {len(jobs)} photos of {len(CATS)} cats into '{OUTPUT_DIR}/'")
with ThreadPoolExecutor(16) as pool:
    list(pool.map(lambda job: download_one_photo(remote, *job), jobs))
print("Done")
