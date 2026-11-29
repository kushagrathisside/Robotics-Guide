"""The curriculum: streams, subjects, chapters and notebooks, read from the ``stream*.txt`` files.

The text files are the single source of truth for the structure of the guide. Notebook numbers and paths are
derived from the order in which entries appear, so the READMEs, the reading paths and the notebook builder agree.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

LEVELS = {"U": "Foundation (undergraduate)", "G": "Core (postgraduate)", "R": "Research entry (PhD)"}
SUBJECT_LEVELS = {"F": "Foundation", "C": "Core", "A": "Advanced", "S": "Specialisation"}


def slugify(text: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "-", text.lower().replace("ö", "o"))
    return text.strip("-")


@dataclass
class Resource:
    kind: str          # book, course, video, link
    text: str
    url: str = ""


@dataclass
class Notebook:
    id: str            # "6.2.4"
    title: str
    path: str          # repository-relative path of the .ipynb
    old: str = ""      # path before the reorganisation, if the notebook was migrated
    rewrite: bool = False

    @property
    def exists(self) -> bool:
        return (ROOT / self.path).exists()

    @property
    def status(self) -> str:
        if not self.exists:
            return "⬜"
        return "🔁" if self.rewrite else "✅"


@dataclass
class Chapter:
    id: str            # "6.2"
    title: str
    level: str
    reading: str
    folder: str        # repository-relative
    topics: str = ""
    notebooks: list = field(default_factory=list)


@dataclass
class Subject:
    num: int
    title: str
    slug: str
    level: str
    needs: str
    folder: str
    stream: "Stream" = None
    about: str = ""
    resources: list = field(default_factory=list)
    chapters: list = field(default_factory=list)
    robots: list = field(default_factory=list)      # keys of rgkit.robots.ROBOTS
    robot_note: str = ""

    @property
    def notebooks(self):
        return [n for c in self.chapters for n in c.notebooks]


@dataclass
class Stream:
    num: int
    title: str
    folder: str
    intro: str = ""
    subjects: list = field(default_factory=list)

    @property
    def notebooks(self):
        return [n for s in self.subjects for n in s.notebooks]


def load() -> list:
    """Parse every ``stream*.txt`` file and return the streams in order."""
    streams = []
    for f in sorted(HERE.glob("stream*.txt")):
        stream = subject = chapter = None
        for raw in f.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith("@stream "):
                num, title, folder = [p.strip() for p in line[8:].split("|")]
                stream = Stream(int(num), title, folder)
                streams.append(stream)
            elif line.startswith("@subject "):
                num, title, slug, level, needs = [p.strip() for p in line[9:].split("|")]
                folder = f"{stream.folder}/{int(num):02d}-{slug}"
                subject = Subject(int(num), title, slug, level, needs, folder, stream)
                stream.subjects.append(subject)
                chapter = None
            elif line.startswith("== "):
                num, title, level, reading = [p.strip() for p in line[3:].split("|")]
                chapter = Chapter(f"{subject.num}.{num}", title, level, reading,
                                  f"{subject.folder}/{int(num):02d}-{slugify(title)}")
                subject.chapters.append(chapter)
            elif line.startswith("topics:"):
                chapter.topics = line[7:].strip()
            elif line.startswith("nb:"):
                body = line[3:].strip()
                rewrite = body.endswith("!rewrite")
                body = body.removesuffix("!rewrite").strip()
                body = body.split(" @ ")[0].strip()
                title, _, old = [p.strip() for p in body.partition("<=")]
                nid = f"{chapter.id}.{len(chapter.notebooks) + 1}"
                stem = re.sub(r"^\d+\.\d+-", "", Path(old).stem) if old else slugify(title)
                chapter.notebooks.append(Notebook(nid, title, f"{chapter.folder}/{nid}-{stem}.ipynb", old, rewrite))
            elif line.startswith("robot:"):
                subject.robots = [k.strip() for k in line[6:].split(",")]
            elif line.startswith("robot-note:"):
                subject.robot_note = line[11:].strip()
            elif line.startswith("about:"):
                subject.about = line[6:].strip()
            elif re.match(r"(book|course|video|link):", line):
                kind, body = line.split(":", 1)
                text, _, url = [p.strip() for p in body.partition(" | ")]
                subject.resources.append(Resource(kind, text, url))
            elif stream is not None and subject is None:
                stream.intro = (stream.intro + " " + line).strip()
            else:
                raise ValueError(f"{f.name}: cannot parse line {line!r}")
    return streams


def subjects():
    return [s for st in load() for s in st.subjects]


def notebooks():
    return {n.id: n for s in subjects() for n in s.notebooks}


def chapters():
    return {c.id: c for s in subjects() for c in s.chapters}
