"""Public utterance collections only; no upstream code or credentials."""
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tarfile
from urllib.request import urlopen, Request

BASE = Path(__file__).resolve().parent
CACHE = BASE.parents[2]/"tmp"/"continuity-control-data"/"m3_transfer"
BANK = ("PolyAI-LDN/task-specific-datasets","57ec275d8078af65b7731c2a98be812d844a6d6b")
CLINC = ("clinc/oos-eval","828f8093932c8fe6ca7936c3d2e52903b1c523de")
PINS = {"train.csv": (*BANK,"banking_data/train.csv",839073,"98e2543cf482d0dca7bfb175ebe35d98efad95be"),
        "test.csv": (*BANK,"banking_data/test.csv",239961,"799687a8367359432985b8b13d85a2baf73f92dd"),
        "data_full.json": (*CLINC,"data/data_full.json",2495390,"7a7b26c5f2dfbbf213f3e67d2dd0727e1af545aa")}
MASSIVE = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz"


def checksum(path):
    with path.open("rb") as content:
        return hashlib.file_digest(content,"sha256").hexdigest()


def verify(name,blob):
    _,_,_,length,sha=PINS[name]
    if len(blob)!=length or hashlib.sha1(f"blob {length}\0".encode()+blob).hexdigest()!=sha:
        raise ValueError("revision changed")


def github(name):
    repo,commit,file,length,sha=PINS[name]
    target=CACHE/name
    if not target.exists():
        urls=[f"https://api.github.com/repos/{repo}/git/blobs/{sha}",
              f"https://raw.githubusercontent.com/{repo}/{commit}/{file}"]
        for address in urls:
            try:
                request=Request(address,headers={"Accept":"application/vnd.github.raw+json"})
                with urlopen(request,timeout=25) as source:
                    blob=source.read(length+1)
                verify(name,blob)
                break
            except (OSError,ValueError):
                if address==urls[-1]:
                    raise
        with target.open("xb") as stream:
            stream.write(blob)
    verify(name,target.read_bytes())
    print(name,checksum(target),flush=True)


def chinese():
    target=CACHE/"zh-CN.jsonl"
    local=CACHE/"massive-1.0.tar.gz"
    if not target.exists() and local.exists():
        with tarfile.open(local,"r:gz") as archive:
            member=archive.getmember("1.0/data/zh-CN.jsonl")
            if not member.isfile() or member.size>32000000:
                raise ValueError("unexpected data")
            content=archive.extractfile(member).read()
            if not all(json.loads(row)["locale"]=="zh-CN" for row in content.splitlines()):
                raise ValueError("wrong language")
            if not target.exists():
                with target.open("xb") as stream:
                    stream.write(content)
    if not target.exists():
        with urlopen(MASSIVE,timeout=45) as response,tarfile.open(mode="r|gz",fileobj=response) as archive:
            for member in archive:
                if member.name.strip("./")=="1.0/data/zh-CN.jsonl":
                    if not member.isfile() or member.size>32000000:
                        raise ValueError("invalid data")
                    content=archive.extractfile(member).read()
                    if not all(json.loads(row)["locale"]=="zh-CN" for row in content.splitlines()):
                        raise ValueError("wrong language")
                    with target.open("xb") as stream:
                        stream.write(content)
                    break
    print(target.name,checksum(target),flush=True)


if __name__=="__main__":
    CACHE.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        carried = [pool.submit(github,name) for name in PINS]+[pool.submit(chinese)]
        for future in carried:
            future.result()
