"""Portable project/resource checks. This does NOT compile Swift or run XCTest."""
import json
from pathlib import Path
import re
import struct
import xml.etree.ElementTree as ET
import zlib

ROOT = Path(__file__).resolve().parents[1]


class OpenStepParser:
    def __init__(self, text):
        text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
        self.tokens = re.findall(r'"(?:\\.|[^"\\])*"|[{}()=;,]|[^\s{}()=;,]+', text)
        self.index = 0

    def take(self, expected=None):
        token = self.tokens[self.index]
        self.index += 1
        if expected is not None:
            assert token == expected, (token, expected)
        return token

    def value(self):
        token = self.take()
        if token == "{":
            result = {}
            while self.tokens[self.index] != "}":
                key = self.value()
                assert key not in result, f"Duplicate project key: {key}"
                self.take("=")
                result[key] = self.value()
                self.take(";")
            self.take("}")
            return result
        if token == "(":
            result = []
            while self.tokens[self.index] != ")":
                result.append(self.value())
                if self.tokens[self.index] == ",":
                    self.take(",")
                else:
                    break
            self.take(")")
            return result
        return json.loads(token) if token.startswith('"') else token

    def parse(self):
        result = self.value()
        assert self.index == len(self.tokens), "Unparsed project tokens"
        return result


def png_info(path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", path
    return struct.unpack(">IIBBBBB", data[16:29])


def mask_alpha(path, x, y):
    data = path.read_bytes()
    cursor, compressed = 8, bytearray()
    while cursor < len(data):
        size = struct.unpack(">I", data[cursor:cursor + 4])[0]
        kind = data[cursor + 4:cursor + 8]
        body = data[cursor + 8:cursor + 8 + size]
        if kind == b"IDAT":
            compressed.extend(body)
        cursor += 12 + size
    raw = zlib.decompress(compressed)
    stride = 1024 * 4 + 1
    assert raw[y * stride] == 0, "Mask writer uses PNG filter zero"
    return raw[y * stride + 1 + x * 4 + 3]


def main():
    project = OpenStepParser((ROOT / "MISO.xcodeproj/project.pbxproj").read_text()).parse()
    objects = project["objects"]
    assert objects[project["rootObject"]]["isa"] == "PBXProject"
    for object_id, obj in objects.items():
        assert re.fullmatch(r"[0-9A-F]{24}", object_id), object_id
        for value in obj.values():
            for candidate in value if isinstance(value, list) else [value]:
                if isinstance(candidate, str) and re.fullmatch(r"[0-9A-F]{24}", candidate):
                    assert candidate in objects, f"Unresolved object: {candidate}"

    def walk_group(object_id, parent):
        obj = objects[object_id]
        if obj["isa"] == "PBXGroup":
            folder = parent / obj.get("path", "")
            for child in obj["children"]:
                walk_group(child, folder)
        elif obj.get("sourceTree") == "<group>":
            assert (parent / obj["path"]).exists(), f"Missing project file: {obj['path']}"

    root = objects[project["rootObject"]]
    walk_group(root["mainGroup"], ROOT)
    app = objects["000000000000000000000002"]
    tests = objects["000000000000000000000003"]
    app_configurations = objects[app["buildConfigurationList"]]["buildConfigurations"]
    for configuration_id in app_configurations:
        settings = objects[configuration_id]["buildSettings"]
        assert settings.get("INFOPLIST_KEY_NSCameraUsageDescription"), "Camera privacy message required"
        assert "INFOPLIST_KEY_NSMicrophoneUsageDescription" not in settings, "Photo capture needs no microphone"
    app_sources = objects[app["buildPhases"][0]]["files"]
    test_sources = objects[tests["buildPhases"][0]]["files"]
    assert len(app_sources) == len(list((ROOT / "MISO").rglob("*.swift"))) == 7
    assert len(test_sources) == len(list((ROOT / "MISOTests").glob("*.swift"))) == 3
    resources = objects[app["buildPhases"][2]]["files"]
    assert len(resources) == 3
    scheme = ET.parse(ROOT / "MISO.xcodeproj/xcshareddata/xcschemes/MISO.xcscheme")
    for ref in scheme.findall(".//BuildableReference"):
        assert ref.attrib["BlueprintIdentifier"] in objects

    for path in (ROOT / "MISO/Resources").rglob("Contents.json"):
        payload = json.loads(path.read_text())
        for image in payload.get("images", []):
            assert (path.parent / image["filename"]).is_file()

    photo = ROOT / "MISO/Resources/ReferencePhoto.png"
    mask = ROOT / "MISO/Resources/ReferenceMask.png"
    icon = ROOT / "MISO/Resources/Assets.xcassets/AppIcon.appiconset/AppIcon.png"
    assert png_info(photo)[:2] == png_info(mask)[:2] == (1024, 1024)
    assert png_info(mask)[2:4] == (8, 6), "Mask needs 8-bit RGBA alpha coverage"
    assert png_info(icon)[:2] == (1024, 1024)
    assert png_info(icon)[3] == 2, "App icon must have no alpha channel"
    assert mask_alpha(mask, 512, 518) == 255
    for x, y in [(0, 0), (1023, 0), (0, 1023), (1023, 1023)]:
        assert mask_alpha(mask, x, y) == 0
    print("PASS: Xcode project parsed; all object references and file paths resolve.")
    print("PASS: 7 app sources, 3 test sources, resource phases and shared scheme agree.")
    print("PASS: camera privacy message present for every app build configuration; no microphone requested.")
    print("PASS: asset catalogs, 1024x1024 photo/mask alignment and mask alpha coverage.")
    print("NOT RUN: Swift compilation, XCTest, simulator, device or Core ML inference.")


if __name__ == "__main__":
    main()
