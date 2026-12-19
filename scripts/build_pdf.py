"""Build reports/final/report.pdf from report.md (pandoc + XeLaTeX).

Usage: python scripts/build_pdf.py [reports/final]

Requires pandoc and a TeX distribution with xelatex. Emoji are replaced by short text
labels in the PDF copy only (report.md keeps the real emoji) because most LaTeX fonts have
no emoji glyphs. Long lines inside code blocks are wrapped so they do not run off the page.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

EMOJI_LABELS = {
    "🙄": "[eye-roll emoji]", "😍": "[heart-eyes emoji]", "🔥": "[fire emoji]",
    "👏": "[clapping emoji]", "💔": "[broken-heart emoji]", "🙃": "[upside-down emoji]",
    "😊": "[smile emoji]", "🚀": "[rocket emoji]",
}
_EMOJI_RANGE = re.compile("[\U0001F300-\U0001FAFF☀-➿️‍]")


def prepare(markdown: str) -> str:
    for emoji, label in EMOJI_LABELS.items():
        markdown = markdown.replace(emoji, label)
    markdown = _EMOJI_RANGE.sub("", markdown)
    out: list[str] = []
    in_code = False
    for line in markdown.splitlines():
        if line.startswith("```"):
            in_code = not in_code
            out.append(line)
        elif in_code and len(line) > 92:
            indent = len(line) - len(line.lstrip())
            out.extend(textwrap.wrap(line, 92, subsequent_indent=" " * indent,
                                     break_long_words=True) or [""])
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def main() -> None:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/final").resolve()
    source = directory / "report.md"
    target = directory / "report.pdf"
    with tempfile.TemporaryDirectory() as scratch:
        prepared = Path(scratch) / "report_pdf.md"
        prepared.write_text(prepare(source.read_text(encoding="utf-8")), encoding="utf-8")
        subprocess.run(
            [
                "pandoc", str(prepared), "-o", str(target),
                "--pdf-engine=xelatex", f"--resource-path={directory}",
                "-V", "geometry:margin=2cm", "-V", "fontsize=10pt",
                "-V", "mainfont=DejaVu Sans", "-V", "monofont=DejaVu Sans Mono",
                "-V", "colorlinks=true",
                "-V", "header-includes=\\usepackage{float}\\floatplacement{figure}{H}\\usepackage[export]{adjustbox}"
                      "\\let\\origincludegraphics\\includegraphics"
                      "\\renewcommand{\\includegraphics}[2][]{\\origincludegraphics"
                      "[#1,max width=\\linewidth,max height=0.42\\textheight,keepaspectratio]{#2}}",
                "--metadata", "title=Social Media Sentiment and Emotion Analysis (Airbnb)",
            ],
            check=True,
            cwd=directory,
        )
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
