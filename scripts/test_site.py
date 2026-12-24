import json
import unittest
from check_site import ROOT, PACKAGES, check, read_json


class SiteCheck(unittest.TestCase):
    def setUp(self):
        self.spec = read_json(ROOT / "assets/video.json")
        self.packages = dict.fromkeys(PACKAGES, 1234)
        self.rows = [{"tag": "v1.5.0", "body": "RealBasicVSR",
                      "assets": [dict(name=name, size=size) for name, size in self.packages.items()]}]
        self.data = {"api/releases": json.dumps({"rows": self.rows}), "releases.json": json.dumps(self.rows)}
        for lang, modes, limits, warning in [
            ("en", "Fast Quality default mode", "8-bit SDR 2 hours 500,000 864,000", "Before updating"),
            ("tr", "Hızlı Kaliteli varsayılan mod", "Video 8 bit 2 saat 500.000 864.000", "Güncellemeden önce")
        ]:
            self.data[f"{lang}/"] = modes + "\nRIFE v4.25 Lite 120 FPS"
            self.data[f"{lang}/faq/"] = limits + "\n" + modes + " AnimeVideo-v3 General-x4v3"
            self.data[f"{lang}/download/"] = warning + " RealBasicVSR"

    def errors(self):
        return "\n".join(check("v1.5.0", self.packages, self.spec, self.data.__getitem__))

    def test_history_and_migration_warnings(self):
        self.assertEqual(self.errors(), "")

    def test_model_location(self):
        self.data["tr/faq/"] = self.data["tr/faq/"].replace("AnimeVideo-v3", "RealBasicVSR")
        self.assertIn("tr/faq/index.html:2: retired", self.errors())

    def test_missing_package_and_size(self):
        self.rows[0]["assets"].pop()
        self.rows[0]["assets"][0]["size"] = 1
        self.data["api/releases"] = json.dumps({"rows": self.rows})
        self.assertIn("missing package", self.errors())
        self.assertIn("size", self.errors())

    def test_stale_snapshot(self):
        self.data["releases.json"] = self.data["releases.json"].replace("v1.5.0", "v1.4.0")
        self.assertIn("releases.json:1: stale", self.errors())

    def test_limit_and_outage(self):
        self.data["en/faq/"] = self.data["en/faq/"].replace("864,000", "500,000")
        snapshot = self.data["releases.json"]
        del self.data["api/releases"]
        self.assertIn("en/faq/index.html:1: expected 864,000", self.errors())
        self.assertIn("unavailable", self.errors())
        self.assertEqual(snapshot, self.data["releases.json"])
