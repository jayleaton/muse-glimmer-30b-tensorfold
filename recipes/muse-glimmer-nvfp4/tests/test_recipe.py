"""Recipe-level validation tests (run with tensorfold-recipe-kit and testkit importable)."""

from __future__ import annotations

import datetime
import json
import unittest
from pathlib import Path

from recipe_kit import check, engine, hardware, manifest, profiles, results
from tensorfold_testkit.gates import hashes

RECIPE_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_BASE_REV = "c7c270d1652f30851310bdcef40ce1abda8afd3b"
EXPECTED_TREE = "b91545b02f468d3abbdb1f1285ef66b84e2473ac"
EXPECTED_PATCH_COUNT = 153


class MuseGlimmerRecipeTests(unittest.TestCase):
    def test_gate_files_load(self) -> None:
        table = hashes.load(RECIPE_ROOT / "gates" / "hashes.json")
        self.assertIn("*", table["expected"])
        self.assertIn("on.r9700x1", table["expected"])
        self.assertIn("shapes-image", table["prompts"])
        self.assertTrue((RECIPE_ROOT / "gates" / "shapes.png").is_file())
        conf = json.loads((RECIPE_ROOT / "gates" / "conformance.json").read_text(encoding="utf-8"))
        self.assertIsInstance(conf["prompts"], dict)
        self.assertGreaterEqual(len(conf["refusals"]), 4)

    def test_manifest_and_kit_checks_clean(self) -> None:
        recipe = manifest.load(RECIPE_ROOT)
        self.assertEqual(recipe.schema, 2)
        self.assertEqual(recipe.ships, ("default",))
        self.assertEqual(recipe.all_hardware, ("gb10x1", "r9700x1"))
        self.assertEqual(recipe.engines["cuda"].rev, EXPECTED_BASE_REV)
        self.assertEqual(recipe.engines["cuda"].tree, EXPECTED_TREE)
        self.assertEqual(recipe.engines["hip"].rev, EXPECTED_BASE_REV)
        self.assertEqual(recipe.engines["hip"].tree, EXPECTED_TREE)

        plan = profiles.load(recipe)
        extras = check.recipe_extras(recipe)
        findings = check.check(plan, extras["owned"], datetime.date.today(), **extras["kwargs"])
        self.assertEqual(findings, [], f"Unexpected kit findings: {findings}")
        self.assertIsNone(results.check_readme_roofline(RECIPE_ROOT / "README.md"))

    def test_unified_default_renders_for_gb10_and_r9700(self) -> None:
        recipe = manifest.load(RECIPE_ROOT)
        plan = profiles.load(recipe)

        spark = profiles.render_for(recipe, plan, "default", hardware.load("gb10x1"))
        self.assertEqual(spark.profile.engine, "cuda")
        self.assertIn("--context", spark.args)
        self.assertEqual(spark.args[spark.args.index("--context") + 1], "460800")
        self.assertIn("--vision", spark.args)
        self.assertIn("--drafter", spark.args)
        self.assertIn("--prompt-cache-disk", spark.args)
        self.assertNotIn("--checkpoint-slots", spark.args)

        r9700 = profiles.render_for(recipe, plan, "default", hardware.load("r9700x1"))
        self.assertEqual(r9700.profile.engine, "hip")
        self.assertIn("--context", r9700.args)
        self.assertEqual(r9700.args[r9700.args.index("--context") + 1], "460800")
        self.assertIn("--vision", r9700.args)
        self.assertIn("--drafter", r9700.args)
        self.assertIn("--prompt-cache-disk", r9700.args)
        self.assertIn("--checkpoint-slots", r9700.args)
        self.assertIn("--decode-share", r9700.args)
        self.assertIn("--learn-daily-gib", r9700.args)

    def test_patch_series_contiguous_and_complete(self) -> None:
        recipe = manifest.load(RECIPE_ROOT)
        for eng_name in ("cuda", "hip"):
            series = engine.patches(recipe.root, recipe.engines[eng_name].series)
            self.assertEqual(len(series), EXPECTED_PATCH_COUNT)
            self.assertTrue(series[0].name.startswith("0001-"))
            self.assertTrue(series[-1].name.startswith(f"{EXPECTED_PATCH_COUNT:04d}-"))

    def test_weights_sha256_manifest_format(self) -> None:
        lines = [
            line.strip()
            for line in (RECIPE_ROOT / "config" / "weights.sha256").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(lines), 17)
        for line in lines:
            digest, filename = line.split(None, 1)
            self.assertEqual(len(digest), 64)
            self.assertTrue(all(c in "0123456789abcdef" for c in digest))
            self.assertTrue(filename)


if __name__ == "__main__":
    unittest.main()
