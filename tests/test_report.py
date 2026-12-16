import json
import re
import unittest

from tools import explore, figure


class ReportTests(unittest.TestCase):
    def test_local_html_payload(self):
        report = explore.render()
        self.assertNotIn("{{TRIAL_DATA}}", report)
        data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', report)[1])
        self.assertEqual(len(data["trials"]), 20)
        self.assertEqual(len(data["chunks"]), 873)
        self.assertEqual(data["outcome"]["successes"], 13)
        self.assertNotRegex(report, r"(?:src|href)=[\"']https?://")

    def test_figure_matches_committed_data(self):
        self.assertEqual(figure.render(), figure.TARGET.read_text(encoding="utf-8"))
