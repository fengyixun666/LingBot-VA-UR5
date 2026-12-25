"""Exercise the README and video index without codecs or network access."""

import json
from pathlib import Path
import re
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


class GalleryTests(unittest.TestCase):
    def test_project_sections_and_navigation(self):
        expected = "数据对齐 后训练 早期上机 离线选型 真机闭环 异步推理".split()
        page = (ROOT / "index.html").read_text(encoding="utf-8")
        sections = re.findall(r'<section id="([^"]+)"[^>]*>\s*<div[^>]*>\s*<h2>([^<]+)</h2>', page)
        self.assertEqual([title for _, title in sections], expected)
        for anchor, title in sections:
            self.assertIn(f'href="#{anchor}">{title}</a>', page)
        for file in ("README.md", "README_EN.md"):
            text = (ROOT / file).read_text(encoding="utf-8")
            titles = re.findall(r"^## (.+)$", text, re.MULTILINE)
            self.assertEqual(len(titles), len(expected))
            if file == "README.md":
                self.assertEqual(titles, expected)
            for title in titles:
                self.assertIn(f"](#{title.lower().replace(' ', '-')})", text)

    def test_video_links_select_existing_chapters(self):
        page = (ROOT / "showcase.html").read_text(encoding="utf-8")
        meta, _ = json.JSONDecoder().raw_decode(page.split("const info = ", 1)[1])
        targets = {clip["file"] for clip in meta["clips"]}
        for file in ("README.md", "README_EN.md", "index.html"):
            text = (ROOT / file).read_text(encoding="utf-8")
            links = re.findall(r'showcase\.html(?:\?lang=en)?#([\w-]+)', text)
            self.assertFalse(set(links) - targets)
            if file == "index.html":
                self.assertEqual(set(links), targets)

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
