"""Data-only fetcher. No remote code or credential use."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import json
import base64
from urllib.request import Request, urlopen

BASE = Path(__file__).resolve().parent
LEGACY_PROJECT = BASE.parents[1]
PROJECT = BASE
CACHE = Path(os.environ.get("RECALL_DATA_CACHE", BASE / "cache" / "m4"))
PREVIOUS = Path(os.environ.get("RECALL_M3_CACHE", CACHE.parent / "m3_transfer"))
MODELS = Path(os.environ.get("RECALL_MODELS", BASE / "assets" / "models"))
LEGACY_MODELS = LEGACY_PROJECT / "memory-lab" / "cache"
if not (MODELS / "e5.onnx").is_file() and (LEGACY_MODELS / "e5.onnx").is_file():
    MODELS = LEGACY_MODELS
M3_ROOT = BASE / "vendor" / "m3"
if not (M3_ROOT / "book.py").is_file() and (BASE.parent / "m3" / "book.py").is_file():
    M3_ROOT = BASE.parent / "m3"
CIC = ("CLUEbenchmark/DataCLUE", "32425a4621d4614a766c4434b29089d41867dd20")
DOC = ("doc2dial/sharedtask-dialdoc2021", "7584ac0c1c617496d644f1ea34a6b812a5771539")
CMRC = ("ymcui/cmrc2018", "c0eb1b6ba219847457e6af3180da722bbeb656af")
FILES = {
    "cic-train.json": (*CIC, "datasets/raw_cic/train.json", 1207501, "5220fa041f9f5d6d75cc19b3b139cb217a736999"),
    "cic-test.json": (*CIC, "datasets/raw_cic/test_public.json", 244065, "0b242b7933d026e66efd6574c4971d22e87fa757"),
    "cmrc-dev.json": (*CMRC, "squad-style-data/cmrc2018_dev.json", 3299139, "94c1f2df14a669b0b7b836665d6339a34df8aa97"),
    "doc-train.json": (*DOC, "data/doc2dial/v1.0.1/doc2dial_dial_train.json", 29657809, "f502fd2c358f442b415274f384f0b24b6fa139ca"),
    "doc-dev.json": (*DOC, "data/doc2dial/v1.0.1/doc2dial_dial_validation.json", 5746065, "2826ae7d1301545c1a5f1e462237a3eb660c11e0"),
}


def digest(source):
    with source.open("rb") as reader:
        return hashlib.file_digest(reader,"sha256").hexdigest()


def checked(name, data):
    size, oid = FILES[name][-2:]
    if len(data) != size or hashlib.sha1(f"blob {size}\0".encode()+data).hexdigest() != oid:
        raise ValueError("unexpected public revision: " + name)
    return data


def read(name):
    return checked(name,(CACHE/name).read_bytes())


def fetch(name):
    destination = CACHE / name
    if destination.exists():
        read(name)
    else:
        repo, revision, path, length, oid = FILES[name]
        errors = []
        for host in (f"https://api.github.com/repos/{repo}/git/blobs/{oid}",
                     f"https://raw.githubusercontent.com/{repo}/{revision}/{path}"):
            try:
                request = Request(host,headers={"Accept":"application/vnd.github.raw+json"})
                with urlopen(request,timeout=50) as stream:
                    data = stream.read(length*2+1024)
                if len(data)!=length and data.lstrip().startswith(b"{"):
                    envelope = json.loads(data)
                    if envelope.get("encoding")=="base64":
                        data = base64.b64decode(envelope["content"])
                checked(name, data)
                break
            except (ValueError,OSError) as error:
                errors.append(str(error))
        else:
            raise RuntimeError(name+": "+str(errors))
        with destination.open("xb") as stream:
            stream.write(data)
    print(name, digest(destination), flush=True)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(fetch, FILES))
