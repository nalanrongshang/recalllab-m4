# Third-party notices

RecallLab M4 contains original research code under the MIT License. The
following assets are downloaded separately and are not claimed as original
work by this repository:

| Asset | Upstream | Use | Integrity pin |
|---|---|---|---|
| E5-small-v2 ONNX | `Xenova/e5-small-v2` | English query encoding | `encode.py` |
| BGE-small-zh-v1.5 ONNX | `Xenova/bge-small-zh-v1.5` | Chinese query encoding | `encode.py` |
| English WordPiece vocabulary | `google-bert/bert-base-uncased` | Tokenization | `encode.py` |
| Chinese WordPiece vocabulary | `google-bert/bert-base-chinese` | Tokenization | `encode.py` |

The repository does not override the license or usage terms of these upstream
assets. Before redistribution or commercial use, review the current upstream
model cards, license files, and terms. Run `python scripts/download_models.py`
to obtain the pinned files and verify their SHA-256 digests.

The evaluation artifacts are derived from public datasets. Raw datasets are
not redistributed here; each dataset source, revision, and integrity check is
listed in `sources.py`, `selective/public.py`, and `adaptive/public.py`.
