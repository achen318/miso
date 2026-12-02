"""Portable project/resource checks. This does NOT compile Swift or run XCTest."""
import json
from pathlib import Path
import re
import struct
import xml.etree.ElementTree as ET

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
            path = parent / obj["path"]
            hint = ""
            if path.suffix == ".mlpackage":
                hint = " Run python3 model-ios/convert_coreml.py from the repository root to generate the packages."
            elif path.name == "testset":
                hint = " Run python3 model-ios/benchmark/prepare_testset.py from the repository root."
            assert path.exists(), f"Missing project file: {path}.{hint}"

    root = objects[project["rootObject"]]
    walk_group(root["mainGroup"], ROOT)
    app = objects["000000000000000000000002"]
    tests = objects["000000000000000000000003"]
    app_configurations = objects[app["buildConfigurationList"]]["buildConfigurations"]
    for configuration_id in app_configurations:
        settings = objects[configuration_id]["buildSettings"]
        assert settings.get("INFOPLIST_KEY_NSCameraUsageDescription"), "Camera privacy message required"
        assert settings.get("INFOPLIST_KEY_NSPhotoLibraryAddUsageDescription"), "Saving cutouts needs an add-only Photos privacy message"
        assert "INFOPLIST_KEY_NSPhotoLibraryUsageDescription" not in settings, "Export needs add-only access, not full library access"
        assert "INFOPLIST_KEY_NSMicrophoneUsageDescription" not in settings, "Photo capture needs no microphone"
    app_sources = objects[app["buildPhases"][0]]["files"]
    test_sources = objects[tests["buildPhases"][0]]["files"]
    app_paths = [objects[objects[ref]["fileRef"]]["path"] for ref in app_sources]
    assert len(app_paths) == len(set(app_paths)), "Duplicate app build inputs"
    assert len([path for path in app_paths if path.endswith(".swift")]) == len(list((ROOT / "MISO").rglob("*.swift"))) == 15
    model_names = {"ImageEncoder.mlpackage", "MaskDecoder.mlpackage"}
    assert {path for path in app_paths if path.endswith(".mlpackage")} == model_names
    assert len(app_sources) == 17, "Expected 15 Swift files plus 2 Core ML compilation inputs"
    model_group = objects["000000000000000000000090"]
    assert re.fullmatch(r"\.\./model-ios/exports/efficientvit-sam-l0-fp(32|16)", model_group["path"]), model_group["path"]
    for name in model_names:
        package = ROOT / model_group["path"] / name
        manifest = json.loads((package / "Manifest.json").read_text())
        for entry in manifest["itemInfoEntries"].values():
            assert (package / "Data" / entry["path"]).exists(), f"Missing model component: {entry['path']}"
    assert len(test_sources) == len(list((ROOT / "MISOTests").glob("*.swift"))) == 6
    resources = objects[app["buildPhases"][2]]["files"]
    assert len(resources) == 3
    testset = ROOT / "../model-ios/benchmark/testset"
    assert any(objects[objects[ref]["fileRef"]].get("name") == "testset" for ref in resources), "Benchmark test set must be bundled"
    testset_doc = json.loads((testset / "testset.json").read_text())
    missing = [e["png"] for e in testset_doc["images"] if not (testset / "images" / e["png"]).is_file()]
    assert not missing, f"{len(missing)} benchmark PNGs missing. Run python3 model-ios/benchmark/prepare_testset.py from the repository root."
    assert all(objects[objects[ref]["fileRef"]]["path"] not in model_names for ref in resources), "Models must be compiled, not copied as raw resources"
    scheme = ET.parse(ROOT / "MISO.xcodeproj/xcshareddata/xcschemes/MISO.xcscheme")
    for ref in scheme.findall(".//BuildableReference"):
        assert ref.attrib["BlueprintIdentifier"] in objects

    for path in (ROOT / "MISO/Resources").rglob("Contents.json"):
        payload = json.loads(path.read_text())
        for image in payload.get("images", []):
            assert (path.parent / image["filename"]).is_file()

    photo = ROOT / "MISO/Resources/ReferencePhoto.png"
    icon = ROOT / "MISO/Resources/Assets.xcassets/AppIcon.appiconset/AppIcon.png"
    assert png_info(photo)[:2] == (1024, 1024)
    assert not (ROOT / "MISO/Resources/ReferenceMask.png").exists(), "Fixed sample mask must not ship"
    assert png_info(icon)[:2] == (1024, 1024)
    assert png_info(icon)[3] == 2, "App icon must have no alpha channel"
    print("PASS: Xcode project parsed; all object references and file paths resolve.")
    print("PASS: 15 app sources, 6 test sources, resource phases and shared scheme agree.")
    print(f"PASS: benchmark test set bundled ({testset_doc['counts']['images']} images, {testset_doc['counts']['objects']} objects, all PNGs present).")
    print(f"PASS: model packages ({model_group['path'].rsplit('-', 1)[-1].upper()}) resolve by relative path, have their model components, and compile with the app.")
    print("PASS: camera and add-only Photos privacy messages present in every app build configuration; no microphone or full Photos access requested.")
    print("PASS: asset catalogs, 1024x1024 sample photo, and no fixed sample mask.")
    print("NOT RUN: Swift compilation, XCTest, simulator, device or Core ML inference.")


if __name__ == "__main__":
    main()
