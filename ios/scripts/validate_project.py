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
            if path.name == "exports":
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
    assert len(app_paths) == len([p for p in app_paths if p.endswith(".swift")]) == len(list((ROOT / "MISO").rglob("*.swift"))) == 16, \
        "Expected exactly the 16 Swift files as app sources (models are bundled raw and compiled on device)"
    assert len(test_sources) == len(list((ROOT / "MISOTests").glob("*.swift"))) == 6
    resources = objects[app["buildPhases"][2]]["files"]
    assert len(resources) == 4
    resource_refs = [objects[objects[ref]["fileRef"]] for ref in resources]
    testset = ROOT / "../model-ios/benchmark/testset"
    assert any(ref.get("name") == "testset" for ref in resource_refs), "Benchmark test set must be bundled"
    testset_doc = json.loads((testset / "testset.json").read_text())
    missing = [e["png"] for e in testset_doc["images"] if not (testset / "images" / e["png"]).is_file()]
    assert not missing, f"{len(missing)} benchmark PNGs missing. Run python3 model-ios/benchmark/prepare_testset.py from the repository root."

    # Every complete folder of model-ios/exports is bundled as `exports/` and offered in the app.
    exports_ref = [ref for ref in resource_refs if ref.get("name") == "exports"]
    assert len(exports_ref) == 1 and exports_ref[0]["path"] == "../model-ios/exports" \
        and exports_ref[0]["lastKnownFileType"] == "folder", "model-ios/exports must be a bundled folder reference"
    exports = ROOT / exports_ref[0]["path"]
    variants = []
    for folder in sorted(p for p in exports.iterdir() if p.is_dir()):
        config_path = folder / "model_config.json"
        packages = [folder / "ImageEncoder.mlpackage", folder / "MaskDecoder.mlpackage"]
        if not config_path.is_file() or not all(p.is_dir() for p in packages):
            continue
        config = json.loads(config_path.read_text())
        assert config["encoder_input_size"] == 512 and config["prompt_input_size"] == 1024, folder.name
        assert config["embedding_shape"] == [1, 256, 64, 64] and config["num_prompt_points"] == 2, folder.name
        for package in packages:
            manifest = json.loads((package / "Manifest.json").read_text())
            for entry in manifest["itemInfoEntries"].values():
                assert (package / "Data" / entry["path"]).exists(), f"Missing model component: {package}/{entry['path']}"
        size = sum(f.stat().st_size for p in packages for f in p.rglob("*") if f.is_file()) / 2**20
        variants.append(f"{folder.name} ({size:.0f} MiB)")
    assert variants, "No complete export in model-ios/exports. Run python3 model-ios/convert_coreml.py from the repository root."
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
    print("PASS: 16 app sources, 6 test sources, resource phases and shared scheme agree.")
    print(f"PASS: benchmark test set bundled ({testset_doc['counts']['images']} images, {testset_doc['counts']['objects']} objects, all PNGs present).")
    print(f"PASS: {len(variants)} model exports bundled, all with their components and the app's input contract:")
    for line in variants:
        print(f"        {line}")
    print("PASS: camera and add-only Photos privacy messages present in every app build configuration; no microphone or full Photos access requested.")
    print("PASS: asset catalogs, 1024x1024 sample photo, and no fixed sample mask.")
    print("NOT RUN: Swift compilation, XCTest, simulator, device or Core ML inference.")


if __name__ == "__main__":
    main()
