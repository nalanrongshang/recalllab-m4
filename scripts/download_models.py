"""Download the four pinned local encoder assets used by the demo."""
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "assets" / "models"
FILES = {
    "e5.onnx": (
        "https://huggingface.co/Xenova/e5-small-v2/resolve/02af79985278377e65c724a76275707cb0333c70/onnx/model_quantized.onnx?download=true",
        "7d9092cb25f2bd1c023b7e8d2aa459044a02030ac880e5a59fdaf27af69f1ded",
    ),
    "zh.onnx": (
        "https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/75c43b069aac4d136ba6bc1122f995fedcfd2781/onnx/model_quantized.onnx?download=true",
        "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
    ),
    "vocab.txt": (
        "https://huggingface.co/google-bert/bert-base-uncased/resolve/main/vocab.txt?download=true",
        "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    ),
    "zh-vocab.txt": (
        "https://huggingface.co/google-bert/bert-base-chinese/resolve/main/vocab.txt?download=true",
        "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c",
    ),
}


def digest(path: Path) -> str:
    checksum = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def fetch(name: str, url: str, expected: str) -> None:
    destination = TARGET / name
    if destination.is_file() and digest(destination) == expected:
        print("verified", name)
        return
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = Request(url, headers={"User-Agent": "RecallLab-M4/0.1"})
    print("downloading", name, flush=True)
    with urlopen(request, timeout=120) as source, temporary.open("wb") as target:
        while chunk := source.read(1024 * 1024):
            target.write(chunk)
    if digest(temporary) != expected:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {name}")
    temporary.replace(destination)
    print("verified", name)


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        fetch(name, url, expected)


if __name__ == "__main__":
    main()
