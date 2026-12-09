"""Compile actual XLSX address columns; names/descriptions are not addresses.

Run ``python -m device.catalog`` after replacing the authoritative point table.
No workbook dependency is needed on the target controller.
"""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from device.units import apply_field_units

ROOT = Path(__file__).resolve().parents[1]
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def workbook_rows(path):
    with zipfile.ZipFile(path) as book:
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            strings = ["".join(n.itertext()) for n in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        names = [n.attrib["name"] for n in ET.fromstring(book.read("xl/workbook.xml")).findall("s:sheets/s:sheet", NS)]
        for index, name in enumerate(names, 1):
            headers = {}
            for row in ET.fromstring(book.read(f"xl/worksheets/sheet{index}.xml")).findall("s:sheetData/s:row", NS):
                cells = {}
                for cell in row:
                    col = re.sub(r"\d", "", cell.attrib["r"])
                    value = cell.findtext("s:v", "", NS)
                    if cell.get("t") == "s": value = strings[int(value)]
                    if cell.get("t") == "inlineStr": value = "".join(cell.find("s:is", NS).itertext())
                    cells[col] = value
                if not headers:
                    headers = cells
                else:
                    yield name, int(row.attrib["r"]), {headers[k]: v for k, v in cells.items()}


def compile_catalog(path):
    tags = []
    for sheet, row, raw in workbook_rows(path):
        tag_id = raw["点位ID"]
        channel = re.match(r"power_s7_g([1-4])_c([1-8])_(.+)", tag_id)
        installed = not channel or int(channel[1]) in (1, 2, 3)
        if tag_id.startswith("tray4_"): installed = False
        protocol = "s7" if sheet == "S7-Smart200" else raw.get("协议", "modbus")
        tag = dict(id=tag_id, name=raw["名称"], protocol=protocol,
                   type=raw["数据类型"], readOnly=raw["读写"] != "读写", unit=raw.get("单位", ""),
                   collectInterval=int(raw.get("采集间隔（MS）") or 1000), installed=bool(installed),
                   source_sheet=sheet, source_row=row, description=raw.get("描述", ""))
        if protocol == "s7":
            tag.update(device=raw["IP地址"], device_type=raw["设备类型"], rack=int(raw["机架号"]),
                       slot=int(raw["槽号"]), area=raw["区域类型"], db=int(raw["DB块号"]),
                       offset=int(raw["字节偏移量"]), bit=int(raw["位偏移"] or 0),
                       scale=float(raw.get("变比") or 1))
            if tag["area"] != "db" or tag["type"] not in ("real", "bool", "int", "dint"):
                raise ValueError(f"Unsupported mapping at {sheet}:{row}")
            if not 0 <= tag["bit"] <= 7 or tag["offset"] < 0 or tag["scale"] == 0:
                raise ValueError(f"Invalid mapping at {sheet}:{row}")
        if tag_id in ("cdu_s7_pump2_read_0", "cdu_s7_pump2_state"):
            tag["feedback_kind"] = "command_echo_not_independent_feedback"
        if tag_id == "cdu_s7_flow_4":
            tag["calibration"] = "XLSX unit LPM; physical scaling requires commissioning verification"
        if channel:
            tag.update(tray=int(channel[1]), channel=int(channel[2]), field=channel[3])
        tags.append(tag)
    ids = [t["id"] for t in tags]
    if len(ids) != len(set(ids)): raise ValueError("Duplicate tag ids in workbook")
    by_id = {t["id"]: t for t in tags}
    channels = []
    for tray in (1, 2, 3):
        for channel in range(1, 9):
            prefix = f"power_s7_g{tray}_c{channel}_"
            fields = {t["field"]: t["id"] for t in tags if t["id"].startswith(prefix)}
            for required in ("start_signal", "stop_signal", "manual_voltage", "manual_current", "feedback_voltage", "feedback_current", "start_now", "remote_state", "allow_out"):
                if required not in fields: raise ValueError(f"Missing {prefix}{required}")
            channels.append(dict(tray=tray, channel=channel, prefix=prefix, tags=fields))
    for tag_id, db, offset, kind in [("cdu_s7_pump2_state", 10, 276, "dint"), ("cdu_s7_pump2_write_0", 10, 260, "real"), ("cdu_s7_t_8", 10, 108, "real"), ("tag_1785493045407", 10, 298, "real")]:
        t = by_id[tag_id]
        if (t["db"], t["offset"], t["type"]) != (db, offset, kind):
            raise ValueError(f"Reviewed mapping changed: {tag_id}")
    return dict(schema=1, source=Path(path).name, sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                heat_trays=[1, 2, 3], channels=channels, tags=tags,
                unresolved=["Pump2 start/stop values, held/pulsed mode, pulse duration and independent running feedback",
                            "Power START/STOP held/pulsed mode and pulse duration",
                            "F4 physical scale and protection threshold/dwell/reset conditions",
                            "Cooldown completion criteria and permission inputs",
                            "PLC/hardware protection during loss of RK power or PLC network"])


def load_catalog(path=None):
    document = json.loads(Path(path or ROOT / "device/tags.json").read_text(encoding="utf-8"))
    return {t["id"]: apply_field_units(t) for t in document["tags"]}


if __name__ == "__main__":
    result = compile_catalog(ROOT / "tags_export_1794795032444.xlsx")
    (ROOT / "device/tags.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(result['tags'])} tags; {len(result['channels'])} installed channels")
