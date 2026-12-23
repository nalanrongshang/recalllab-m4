"""Download only frozen public data, with content and size checks."""
import argparse
import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from urllib.request import Request, urlopen
from zipfile import ZipFile

from sources import CACHE, digest

STORE = CACHE / "selective"
STTM = ("qiang2100/STTM", "5573ed45095c162591f5d82e58e60bb8fd93ed08")
SQUAD = ("rajpurkar/SQuAD-explorer", "eee5fdbf62f8613a7812b03419e6b29617b74fd1")
CROSS = ("thu-coai/CrossWOZ", "df82c9fdff91b9b130f2d6b89110d3870ba6260e")
FILES = {
    "stack.txt": (*STTM, "dataset/StackOverflow.txt", 599092, "35b9bf6e423478623df62532a77b5a4ab36045d7"),
    "topics.txt": (*STTM, "dataset/StackOverflow_label.txt", 41707, "ce3acb6f78a35ae985baee6577da7d30f2cdae4c"),
    "squad.json": (*SQUAD, "dataset/dev-v1.1.json", 4854279, "e9a3f913ad1468ebe105b891334ca7b0bc0e2510"),
    "train.zip": (*CROSS, "data/crosswoz/train.json.zip", 13624132, "57eb9cbd004a2e59f301f9e1bdc5500ddf2a98ef"),
    "test.zip": (*CROSS, "data/crosswoz/test.json.zip", 1367462, "5408e20adcc61347533b5ab1fa9ca4e65f269743"),
}


def check(name, data):
    size, expected = FILES[name][-2:]
    if len(data) != size or hashlib.sha1(f"blob {size}\0".encode()+data).hexdigest() != expected:
        raise ValueError("unexpected public revision: "+name)
    return data


def read(name):
    return check(name, (STORE/name).read_bytes())


def dialogs(split):
    with ZipFile(BytesIO(read(split+".zip"))) as archive:
        items = [item for item in archive.infolist() if item.filename.split("/")[-1] == split+".json"]
        if len(items) != 1 or items[0].file_size > 512_000_000:
            raise ValueError("unexpected data archive")
        return json.loads(archive.read(items[0]))


def fetch(name):
    repo, revision, path, size, oid = FILES[name]
    destination = STORE/name
    if destination.exists():
        read(name)
    else:
        errors = []
        for url in (f"https://raw.githubusercontent.com/{repo}/{revision}/{path}",
                    f"https://api.github.com/repos/{repo}/git/blobs/{oid}"):
            try:
                request = Request(url, headers={"Accept": "application/vnd.github.raw+json"})
                with urlopen(request, timeout=50) as stream:
                    data = stream.read(size*2+2048)
                if len(data) != size and data.lstrip().startswith(b"{"):
                    envelope = json.loads(data)
                    if envelope.get("encoding") == "base64":
                        data = base64.b64decode(envelope["content"])
                check(name, data)
                break
            except (ValueError, OSError) as error:
                errors.append(str(error))
        else:
            raise RuntimeError(name+": "+str(errors))
        with destination.open("xb") as out:
            out.write(data)
    print(name, digest(destination), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*")
    STORE.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, parser.parse_args().files or FILES))
