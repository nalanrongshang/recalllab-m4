"""Validate both encoders and all deployment modes without opening a personal file."""
from studio.engine import EXAMPLE, LocalBook, MODES, SUGGESTIONS
from studio.assessment import assess


def check():
    with LocalBook(":memory:", EXAMPLE) as book:
        book.examples()
        for mode in MODES:
            results = book.find(SUGGESTIONS[0], mode=mode)
            if len(results) != 4:
                raise ValueError("incomplete trial: "+mode)
        if assess(book)["count"] != 3:
            raise ValueError("incomplete review")
        book.set_language("en")
        if not book.find("download a file"):
            raise ValueError("English model unavailable")
    print("RecallLab ready:", len(MODES), "modes, 2 encoders, local review")


if __name__ == "__main__":
    check()
