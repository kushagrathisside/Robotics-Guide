# Style guide

What every notebook must look like. The aim is a reference a student can learn from and return to: **complete, correct and
short**. Do not explain what the reader does not need, and do not skip a step they cannot supply.

## 1. Files and numbering

```
tools/curriculum/stream<N>.txt                      the syllabus: chapters, topics and notebook titles
tools/sources/s<SS>/nb_<S>_<C>_<N>.py               source of one notebook
<stream>/<SS-subject>/<CC-chapter>/<S.C.N>-<slug>.ipynb   executed output (committed)
```

A notebook is numbered *subject.chapter.notebook*. Its title and place come from the curriculum files, so add it there first.
Build it with `python tools/sources/s<SS>/nb_<S>_<C>_<N>.py`, check it with `python tools/check_notebooks.py <path>`, then run
`python tools/curriculum/render.py`.

## 2. Levels

| Level | Reader | Write |
|:--|:--|:--|
| Foundation | undergraduate or new to the topic | intuition, definitions, first derivations, many small examples |
| Core | postgraduate | full derivations, algorithms, implementation, failure cases |
| Research entry | starting a PhD or thesis | what is solved and what is not, the main lines of work, papers to read in order |

## 3. Structure of a notebook

| # | Part | Content |
|:--|:--|:--|
| 1 | Header (`tools.nbbuild.header`) | subject, chapter, number, title; abstract of 2–4 sentences; level, primary and further reading, lectures, prerequisites, study time |
| 2 | Learning objectives | 3–6 testable verbs |
| 3 | Contents | numbered, with in-page links |
| 4 | Sections | each: the idea in words, then definition, derivation, result, example |
| 5 | Common mistakes | the errors students actually make |
| 6 | Summary | a table of results |
| 7 | Exercises | 4–8, each with an answer in a `<details>` block |
| 8 | Further reading and lectures | verified sources only |
| 9 | Navigation | `tools.nbbuild.nav_for("S.C.N")` |

Mark the parts a reader will come back for with a bold lead in a quoted block, which renders both on GitHub and in Jupyter:

> **Key result.** …

> **Example 6.2.1.3 — short title.** …

> **Common mistake.** …

> **Beyond the basics.** …

## 4. Writing

* Short paragraphs of full sentences. No filler, no repetition, no motivation longer than the content it introduces.
* Define every symbol and acronym at first use. Use a table to compare, a list for a procedure, prose to explain.
* Explain in your own words. Cite books and papers; do not copy or closely paraphrase them, and do not reproduce their figures.
* Cite a chapter or section only when you are certain of it. Never invent a number, page, link or video identifier.
* Notation follows Craig for manipulators. Elsewhere follow the subject's primary book and say so.

## 5. Diagrams, figures and code

* Draw a diagram when structure, geometry or flow is the point: block diagrams, frames, graphs, state machines, architectures.
  `rgkit.diagrams` draws boxes and arrows in a common style.
* Plot when a number's behaviour is the point. Axes labelled with units; X red, Y green, Z blue.
* Add code only where it computes, checks or demonstrates something. A derivation does not need code to look serious.
* An animation (`rgkit.animation.animate`) or an explorer (`rgkit.notebook.interact`) belongs where motion or the effect of a
  parameter is the lesson. It is not required where it would only decorate.
* Keep a notebook under 700 KB.

## 6. Real robot models

A notebook about a particular robot or robot class uses an **actual model of such a robot**, loaded with
`rgkit.robots.load_robot` from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) or another published
source. Read parameters (masses, geometry, limits) from the model, show it, and check results against it. A simplified teaching
model may appear beside the real one, not instead of it. The models of each subject are listed on its page; add a new source to
`rgkit/robots.py` with its licence before using it. The checker enforces this for the robot-platform subjects.

## 7. Verification

* Every number in an example or exercise answer is recomputed in code in the same notebook, with an `assert`.
* Where a result can be checked independently (a simulator, a library, a second method), check it.
* Put reusable logic in `rgkit/` with a test in `tests/`.
* Fast-moving topics (foundation models, simulators, standards) carry a line **Last reviewed: month year**, and every claim about a
  named system cites its paper, standard or repository.

## 8. Sources and lectures

* Prefer, in order: the course's recommended textbook, an author's free edition, a survey, the original paper.
* Video links must be in [`VIDEO_INDEX.md`](VIDEO_INDEX.md) or [`REFERENCES.md`](REFERENCES.md); the checker enforces this.
* Do not link to unauthorised copies of books.

## 9. Mathematics on GitHub

Use `$…$` and `$$…$$`. Avoid `\newcommand` and `\begin{align}` (use `\begin{aligned}`), leave a blank line around display
maths, and do not put `|` inside maths in a table (use `\mid` or `\lvert`).
