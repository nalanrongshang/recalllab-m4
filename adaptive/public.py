"""Pinned data archives, read in place; never run downloaded code."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from zipfile import ZipFile
from selective import public
import hashlib
from sources import CACHE

STORE = CACHE/"adaptive"
RISA = ("terryqj0107/RiSAWOZ", "1e2d3be2b25a0540519db1664a172d85ddd62b29")
MULTI = ("budzianowski/multiwoz", "fe0c8e65cfcd8462bd33c86e35f21addc84ca82b")
FILES = {
    "risa.zip": (*RISA, "RiSAWOZ-data/source-data.zip", 30238738, "b59ed3ff469ab55cc61ed4561943922b99f7d679"),
    "risa-split.json": (*RISA, "RiSAWOZ-data/dataset_split_ids_dict.json", 820336, "c7f2e3247f32e94ce270400ce80f0aca10f9e9a8"),
    "multi.zip": (*MULTI, "data/MultiWOZ_2.1.zip", 20241542, "c30d869f77e86fe2bf19245120e771f28cb32bfa"),
}


def checked(name):
    if name not in FILES:
        raise ValueError("unexpected file")
    raw = (STORE/name).read_bytes()
    size, expected = FILES[name][-2:]
    if len(raw) != size or hashlib.sha1(f"blob {size}\0".encode()+raw).hexdigest() != expected:
        raise ValueError("source revision changed: "+name)
    return raw


def archive(name):
    return ZipFile(BytesIO(checked(name+".zip")))


if __name__ == "__main__":
    STORE.mkdir(exist_ok=True, parents=True)
    public.FILES = FILES
    public.STORE = STORE
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(public.fetch, FILES))
    for source in ("risa", "multi"):
        with archive(source) as raw:
            print(source, [(file.filename, file.file_size) for file in raw.infolist() if file.file_size > 1000][:15])
