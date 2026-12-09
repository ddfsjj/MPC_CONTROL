"""Regression checks for confirmed F4 units; no network or device access."""
import copy
import json
import math
import struct
import unittest

from device.catalog import ROOT, compile_catalog, load_catalog
from device.transport import decode
from device.units import apply_field_units, flow_to_m3h


class FieldUnitsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = json.loads((ROOT / "device/tags.json").read_text(encoding="utf-8"))
        cls.source_tags = {tag["id"]: tag for tag in cls.source["tags"]}

    def test_source_workbook_and_generated_manifest_remain_identical(self):
        self.assertEqual(compile_catalog(ROOT / "tags_export_1794795032444.xlsx"), self.source)
        f4 = self.source_tags["cdu_s7_flow_4"]
        self.assertEqual(f4["unit"], "LPM")
        self.assertEqual(f4["source_sheet"], "S7-Smart200")
        self.assertEqual(f4["source_row"], 44)

    def test_effective_f4_unit_preserves_source_and_physical_mapping(self):
        f4 = load_catalog()["cdu_s7_flow_4"]
        self.assertEqual(f4["unit"], "m³/h")
        self.assertEqual(f4["source_unit"], "LPM")
        self.assertEqual(f4["scale"], 1)
        for key in ("protocol", "device", "rack", "slot", "area", "db", "offset", "bit", "type", "scale", "readOnly", "source_sheet", "source_row"):
            with self.subTest(field=key):
                self.assertEqual(f4[key], self.source_tags["cdu_s7_flow_4"][key])

    def test_override_does_not_mutate_workbook_evidence(self):
        original = copy.deepcopy(self.source_tags["cdu_s7_flow_4"])
        before = copy.deepcopy(original)
        effective = apply_field_units(original)
        self.assertEqual(original, before)
        self.assertEqual(original["unit"], "LPM")
        self.assertEqual(effective["unit"], "m³/h")

    def test_real_decode_and_consumer_conversion_do_not_rescale_f4(self):
        f4 = load_catalog()["cdu_s7_flow_4"]
        value = decode(f4, struct.pack(">f", 2.7))
        self.assertAlmostEqual(value, 2.7, places=6)
        self.assertAlmostEqual(flow_to_m3h(value, f4["unit"]), 2.7, places=6)
        self.assertFalse(math.isclose(flow_to_m3h(value, f4["unit"]), 2.7 * .06, rel_tol=.001))

    def test_other_flow_meters_keep_lpm_and_convert_once(self):
        catalog = load_catalog()
        for tag_id in ("cdu_s7_flow_1", "cdu_s7_flow_15"):
            with self.subTest(tag=tag_id):
                tag = catalog[tag_id]
                self.assertEqual(tag["unit"], "LPM")
                self.assertEqual(tag["scale"], self.source_tags[tag_id]["scale"])
                raw = decode(tag, struct.pack(">f", 45))
                self.assertEqual(raw, 45)
                self.assertAlmostEqual(flow_to_m3h(raw, tag["unit"]), 2.7)

    def test_changed_f4_mapping_rejects_stale_field_override(self):
        mutations = {"protocol": "virtual", "device": "192.168.5.50", "db": 11,
                     "offset": 176, "type": "dint", "scale": .06}
        for field, value in mutations.items():
            candidate = copy.deepcopy(self.source_tags["cdu_s7_flow_4"])
            candidate[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                apply_field_units(candidate)

    def test_missing_f4_mapping_field_cannot_inherit_assumptions(self):
        for field in ("protocol", "device", "db", "offset", "type", "scale"):
            candidate = copy.deepcopy(self.source_tags["cdu_s7_flow_4"])
            del candidate[field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                apply_field_units(candidate)

    def test_unknown_flow_units_fail_explicitly(self):
        for unit in ("", "unknown", "gal/min", "m³/s"):
            with self.subTest(unit=unit), self.assertRaises(ValueError):
                flow_to_m3h(2.7, unit)


if __name__ == "__main__":
    unittest.main()
