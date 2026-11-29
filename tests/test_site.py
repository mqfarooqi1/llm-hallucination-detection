"""The website (site/index.html), checked against the README and the data.

Every number on the page has to appear in the README, which the other tests
tie to the code, or in the file an excerpt on the page is quoted from. The
sampled answers at the top, marked with data-test-* attributes, have to be the
dataset's own, and every file the page links to has to exist.
"""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from evaluate import load_items

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
PAGE = (SITE / "index.html").read_text(encoding="utf-8")
FIGURES = "figures"  # copied next to the page when it is published (pages.yml)
SOURCES = ["README.md", "data/samples.json"]  # where the page's numbers may come from

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source",
        "track", "wbr"}


class Page(HTMLParser):
    """The page's visible text, minus the elements marked data-test-*, which the
    exhibit tests check exactly, and its links to local files."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text: list[str] = []
        self.links: list[str] = []
        self._open: list[str] = []
        self._skip_below: int | None = None

    def _link(self, attrs) -> None:
        for key, value in attrs:
            if key in ("href", "src") and value and not re.match(r"[a-z]+:|#|//", value):
                self.links.append(value)

    def handle_starttag(self, tag, attrs) -> None:
        self._link(attrs)
        if tag in VOID:
            return
        self._open.append(tag)
        marked = any(key.startswith("data-test") for key, _ in attrs)
        if self._skip_below is None and (marked or tag in ("script", "style")):
            self._skip_below = len(self._open)

    def handle_startendtag(self, tag, attrs) -> None:
        self._link(attrs)

    def handle_endtag(self, tag) -> None:
        if tag not in self._open:
            return
        while self._open:
            top = self._open.pop()
            if self._skip_below is not None and len(self._open) < self._skip_below:
                self._skip_below = None
            if top == tag:
                break

    def handle_data(self, data) -> None:
        if self._skip_below is None:
            self.text.append(data)


@pytest.fixture(scope="module")
def page() -> Page:
    p = Page()
    p.feed(PAGE)
    return p


def text_of(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", fragment))


def test_every_number_on_the_page_is_in_the_readme(page: Page) -> None:
    allowed: set[str] = set()
    for name in SOURCES:
        allowed |= set(NUMBER.findall((ROOT / name).read_text(encoding="utf-8")))
    shown = set(NUMBER.findall(" ".join(page.text)))
    assert sorted(shown - allowed) == []


def test_every_local_link_resolves(page: Page) -> None:
    assert page.links
    for ref in page.links:
        path = ref.split("#")[0].split("?")[0]
        if path:
            target = ROOT / path if path.startswith(FIGURES + "/") else SITE / path
            assert target.is_file(), ref


def test_the_link_preview_image_is_the_size_platforms_expect() -> None:
    from PIL import Image

    with Image.open(SITE / "og.png") as im:
        assert im.size == (1200, 630)


def test_the_sampled_answers_are_the_dataset_s() -> None:
    items = {item["question"]: item for item in load_items()}
    samples = re.findall(r'<figure class="sample" data-test-sample="(\w+)">(.*?)</figure>',
                         PAGE, re.S)
    assert [label for label, _ in samples] == ["grounded", "hallucinated"]
    for label, block in samples:
        question = re.search(r"<figcaption>(.*?)</figcaption>", block, re.S)
        assert question
        item = items[text_of(question.group(1))]
        assert item["label"] == label
        assert [text_of(a) for a in re.findall(r"<li>(.*?)</li>", block, re.S)] == item["samples"]
