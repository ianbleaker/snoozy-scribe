"""Render the README hero (docs/images/hero.png and the animated hero.webp)
from scripts/readme_hero/ with headless Google Chrome and img2webp
(`brew install webp`). Rerun after changing the page, the animation or the
feather.

    .venv/bin/python scripts/render_readme_hero.py
"""

import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from snoozy_scribe import feather  # noqa: E402

SRC = REPO / "scripts" / "readme_hero"
OUT = REPO / "docs" / "images"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
WIDTH, HEIGHT = 880, 300
SECONDS, FPS = 6.8, 25


def shot(page: Path, out: Path, query: str = "") -> None:
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run(
            [
                CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                "--force-device-scale-factor=2", "--default-background-color=00000000",
                f"--user-data-dir={profile}", f"--window-size={WIDTH},{HEIGHT}",
                f"--screenshot={out}", page.as_uri() + query,
            ],
            check=True, capture_output=True,
        )


def main() -> None:
    if not shutil.which("img2webp"):
        sys.exit("img2webp not found: brew install webp")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        quill = feather.recolour(feather.svg_path("app").read_text(encoding="utf-8"), "lilac")
        quill = quill.replace('width="512" height="512"', 'class="quill"', 1)
        page = work / "hero.html"
        page.write_text((SRC / "hero.html").read_text(encoding="utf-8").replace("{{QUILL}}", quill), encoding="utf-8")
        shutil.copy(SRC / "anim.js", work / "anim.js")

        shot(page, OUT / "hero.png")
        frames = [work / f"f{i:03d}.png" for i in range(round(SECONDS * FPS))]
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda i: shot(page, frames[i], f"?t={i / FPS:.4f}"), range(len(frames))))
        # Every frame a keyframe: lossy delta frames streak the gradients.
        subprocess.run(
            ["img2webp", "-loop", "0", "-lossy", "-q", "85", "-m", "6", "-sharp_yuv", "-exact",
             "-kmin", "1", "-kmax", "1", "-d", str(1000 // FPS),
             *map(str, frames), "-o", str(OUT / "hero.webp")],
            check=True, capture_output=True,
        )
    print(f"wrote {OUT / 'hero.png'} and {OUT / 'hero.webp'}")


if __name__ == "__main__":
    main()
