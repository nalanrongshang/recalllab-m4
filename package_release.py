"""Build a private offline trial copy from explicit source and result lists."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

from encode import PINS
from sources import BASE, PROJECT, MODELS, digest
from summary import render
from verify import verify

OUTPUT = BASE/"output"
DEFAULT = OUTPUT/"M4-持续记忆-试用与复核包.zip"
SOURCES = {
    "": "data diagnostics encode history metrics network observe package_release score sources summary train verify",
    "selective": "__init__ fit metrics public reader replay sets test_reader",
    "adaptive": "__init__ episodes fit metrics public reader replay sets",
    "retention": "__init__ fit holdout metrics reader replay selection",
    "studio": "__init__ assessment check engine parity service test_engine",
}
DATA = {"": "banking massive cic doc cmrc", "selective": "stack squad cross",
        "adaptive": "multi risa stack squad", "retention": "multi risa"}
UPSTREAM = ("neural.py", "telemetry.py", "vendor/m3/archive.py", "vendor/m3/recall.py", "vendor/m3/book.py",
            "vendor/m3/transfer/keys.py", "vendor/m3/transfer/splits.py", "vendor/m3/transfer/get_sets.py",
            "vendor/m3/transfer/run/lock.json", "vendor/m3/transfer/replay/banking.npz",
            "vendor/m3/transfer/replay/massive.npz")
ASSETS = ("README.md", "RESULTS.md", "requirements.txt", "studio/index.html", "studio/style.css", "studio/main.js",
          "studio/check_ui.cjs", "audit/diagnostics.json", "audit/measures.csv", "audit/parity.json",
          "audit/support.npz", "audit/ui.json", "output/M4-回想.cmd", "output/M4-实验速览.html")


def inventory():
    files = [BASE/name for name in UPSTREAM]+[BASE/name for name in ASSETS]
    for folder, scripts in SOURCES.items():
        files.extend(BASE/folder/(name+".py") for name in scripts.split())
    for folder, panels in DATA.items():
        location = BASE/folder
        files.append(location/"PROTOCOL.md")
        receipt = location/"trained/complete.json"
        files.append(receipt)
        for item in json.loads(receipt.read_bytes()):
            if not re.fullmatch(r"[a-z0-9-]+\.(json|npz)", item):
                raise ValueError("unexpected artifact")
            files.append(receipt.parent/item)
        files.extend(location/"evaluation"/name for name in ("lock.json", "metrics.json"))
        files.extend(location/"evaluation"/(name+suffix) for name in panels.split() for suffix in (".json", ".npz"))
    files.extend(BASE/"retention/development"/(name+".npz") for name in DATA["adaptive"].split())
    for model, model_hash, tokens, token_hash in PINS.values():
        if digest(MODELS/model) != model_hash or digest(MODELS/tokens) != token_hash:
            raise ValueError("encoder pin mismatch")
        files.extend((MODELS/model, MODELS/tokens))
    if (OUTPUT/"M4-实验速览.html").read_text(encoding="utf8") != render():
        raise ValueError("viewer drift")
    if len(set(files)) != len(files):
        raise ValueError("duplicate file")
    for path in files:
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(PROJECT.resolve()):
            raise ValueError("unapproved file "+path.name)
        if path.suffix not in (".npz", ".onnx"):
            content = path.read_text(encoding="utf8")
            if re.search(r"\bsk-[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----", content):
                raise ValueError("private material: "+path.name)
    return {path.relative_to(PROJECT).as_posix(): path for path in sorted(files)}


def pack(destination):
    if destination.exists() or Path(str(destination)+".sha256").exists():
        raise FileExistsError("not replacing a release")
    verify()
    assets = inventory()
    manifest = {name: digest(path) for name, path in assets.items()}
    extras = {"MANIFEST.json": json.dumps(manifest, indent=2, ensure_ascii=False),
              "从这里开始.txt": ("回想 M4 · 请完整解压后双击 output 里的 M4-回想.cmd。\r\n"
                              "只看结果请打开 output/M4-实验速览.html。\r\n"
                              "说明及复算：README.md；报告：同目录 RESULTS.md。\r\n"
                              "本机试用副本。含已校验的本地 ONNX 模型，不含 Python、私人记忆和原始评测文本。"
                              "请勿未经核实第三方条款直接公开再分发。\r\n")}
    with ZipFile(destination, "x", compression=ZIP_DEFLATED, compresslevel=4) as bundle:
        for key, path in assets.items():
            bundle.write(path, key)
        for name, value in extras.items():
            bundle.writestr(name, value.encode("utf8"))
    with ZipFile(destination) as archive:
        if set(archive.namelist()) != set(assets) | set(extras):
            raise ValueError("unexpected member")
        for name, expected in manifest.items():
            with archive.open(name) as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                    raise ValueError("archive mismatch")
    signature = digest(destination)
    with Path(str(destination)+".sha256").open("x", encoding="utf8") as file:
        file.write(signature+"  "+destination.name+"\n")
    print("verified", len(assets)+len(extras), "files", destination.stat().st_size, "bytes", signature)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT)
    pack(parser.parse_args().out)
