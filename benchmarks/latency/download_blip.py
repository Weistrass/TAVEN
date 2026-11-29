"""Resumable ranged download with Google's published MD5 integrity check."""
import concurrent.futures
import hashlib
import os
from pathlib import Path
import sys
import time
import requests

URL = 'https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_large_retrieval_coco.pth'
SIZE = 3687945348
MD5 = '321c8677fe62af86021aee058490a52b'
CHUNK = 16 * 1024 * 1024


def main():
    destination = Path(sys.argv[1])
    parts = destination.with_suffix('.parts')
    parts.mkdir(parents=True, exist_ok=True)
    previous = destination.with_suffix('.partial')
    if previous.exists():
        with previous.open('rb') as f:
            for i in range(previous.stat().st_size // CHUNK):
                p = parts / str(i)
                data = f.read(CHUNK)
                if not p.exists():
                    p.write_bytes(data)
    def fetch(i):
        start, stop = i * CHUNK, min((i+1)*CHUNK, SIZE)-1
        p = parts / str(i)
        if p.exists() and p.stat().st_size == stop-start+1:
            return
        for attempt in range(6):
            try:
                with requests.get(URL, headers={'Range': 'bytes=%s-%s' % (start, stop)},
                                  stream=True, timeout=(30, 120)) as response:
                    response.raise_for_status()
                    assert response.status_code == 206, response.status_code
                    assert response.headers['Content-Range'] == 'bytes %s-%s/%s' % (start, stop, SIZE)
                    with p.with_suffix('.tmp').open('wb') as f:
                        for data in response.iter_content(1024*1024):
                            f.write(data)
                assert p.with_suffix('.tmp').stat().st_size == stop-start+1
                os.replace(p.with_suffix('.tmp'), p)
                return
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)
    count = (SIZE+CHUNK-1)//CHUNK
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        list(pool.map(fetch, range(count)))
    checksum = hashlib.md5()
    staging = destination.with_suffix('.assembling')
    with staging.open('wb') as output:
        for i in range(count):
            data = (parts / str(i)).read_bytes()
            checksum.update(data)
            output.write(data)
    assert checksum.hexdigest() == MD5, checksum.hexdigest()
    os.replace(staging, destination)
    print('BLIP_DOWNLOAD_VERIFIED', destination, SIZE, MD5, flush=True)


if __name__ == '__main__':
    main()
