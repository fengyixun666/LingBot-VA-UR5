"""Exercise the README and video index without codecs or network access."""

import json
from pathlib import Path
import re
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


class GalleryTests(unittest.TestCase):
    def test_all_chapters_have_media_and_ordered_offsets(self):
        page = (ROOT / "showcase.html").read_text(encoding="utf-8")
        meta, _ = json.JSONDecoder().raw_decode(page.split("const info = ", 1)[1])
        chapters = {}
        for clip in meta["clips"]:
            self.assertEqual(len(clip["title"]), 2)
            self.assertEqual(len(clip["desc"]), 2)
            self.assertTrue(all(clip["title"]) and all(clip["desc"]))
            chapters.setdefault(clip["file"], []).append(clip["t"])
            still = ROOT / "assets/media" / (clip["poster"] + ".jpg")
            self.assertTrue(still.read_bytes().startswith(b"\xff\xd8"))
        videos = list((ROOT / "assets/media").glob("*.mp4"))
        self.assertEqual(set(chapters), {v.stem for v in videos})
        for video in videos:
            starts = chapters[video.stem]
            self.assertEqual(starts[0], 0)
            self.assertEqual(starts, sorted(set(starts)))
            with video.open("rb") as stream:
                self.assertEqual(stream.read(8)[4:], b"ftyp")
            self.assertGreater(video.stat().st_size, 10000)

    def test_local_readme_assets_and_documents(self):
        files = [ROOT / f for f in ["README.md", "README_EN.md"]]
        files.extend((ROOT / "docs").glob("*.md"))
        refs = set()
        for doc in files:
            source = doc.read_text(encoding="utf-8")
            targets = re.findall(r"\]\(([^)]+)\)", source)
            targets.extend(re.findall(r'<(?:img|a) (?:src|href)="([^"]+)"', source))
            for target in targets:
                if target.startswith(("https://", "http://", "#")):
                    continue
                path = (doc.parent / target.split("#")[0]).resolve()
                self.assertTrue(path.is_relative_to(ROOT) and path.exists(), target)
                refs.add(path)
        for image in (ROOT / "assets").glob("*.svg"):
            self.assertIn(image, refs)
            ElementTree.parse(image)
        for gif in (ROOT / "assets/media").glob("*.gif"):
            self.assertIn(gif, refs)
            with gif.open("rb") as stream:
                self.assertIn(stream.read(6), (b"GIF87a", b"GIF89a"))
