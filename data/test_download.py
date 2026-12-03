"""Checksum, completeness, overwrite and path-safety tests for asset installation."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch
from urllib.request import Request
import warnings
import zipfile

SPEC = importlib.util.spec_from_file_location("necto_download_under_test", Path(__file__).with_name("download.py"))
DOWNLOAD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DOWNLOAD)


def digest(value):
    return hashlib.sha256(value).hexdigest()


class Opener:
    def __init__(self, *bodies):
        self.bodies = list(bodies)
        self.requests = []

    def open(self, request, timeout):
        self.requests.append(request)
        if not self.bodies:
            raise AssertionError("Unexpected network request")
        return io.BytesIO(self.bodies.pop(0))


class Fixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="NecTo-asset-test-")
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.root = self.work / "NecTo-main"
        self.root.mkdir()
        self.payloads = {
            "data/paper/result_03/first.csv": b"alpha\n",
            "data/paper/result_04/second.csv": b"bravo\n",
            "data/model/trajectory/step000000.pt": b"tiny test fixture\n",
        }
        self.manifest()

    def manifest(self, payloads=None):
        payloads = self.payloads if payloads is None else payloads
        (self.root / "release_manifest.json").write_text(json.dumps({"files": [
            dict(path=name, bytes=len(data), sha256=digest(data)) for name, data in payloads.items()
        ]}), encoding="utf-8")

    def archive(self, members=None, group="paper-data"):
        path = self.work / "assets.zip"
        if members is None:
            members = [("NecTo-main/"+name, body) for name, body in self.payloads.items() if name.startswith("data/paper/")]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
                for name, body in members:
                    archive.writestr(name, body)
        return path, dict(file=path.name, group=group, bytes=path.stat().st_size,
                          sha256=DOWNLOAD.sha256(path), url="https://example.invalid/assets.zip")

    def assert_no_paper_files(self):
        self.assertFalse((self.root / "data/paper").exists())


class InstallTests(Fixture):
    def test_complete_group_checksum_and_idempotent_install(self):
        archive, item = self.archive()
        first = DOWNLOAD.install(archive, item, self.root)
        self.assertEqual(first, dict(group="paper-data", verified_files=2, installed_files=2))
        snapshots = {}
        for name, body in self.payloads.items():
            if name.startswith("data/paper/"):
                target = self.root / name
                self.assertEqual(target.read_bytes(), body)
                snapshots[name] = (target.stat().st_mtime_ns, DOWNLOAD.sha256(target))
        second = DOWNLOAD.install(archive, item, self.root)
        self.assertEqual(second, dict(group="paper-data", verified_files=2, installed_files=0))
        for name, snapshot in snapshots.items():
            target = self.root / name
            self.assertEqual((target.stat().st_mtime_ns, DOWNLOAD.sha256(target)), snapshot)
        self.assertFalse((self.root / "data/model").exists())

    def test_optional_group_installs_only_requested_group(self):
        name = "data/model/trajectory/step000000.pt"
        archive, item = self.archive([("NecTo-main/"+name, self.payloads[name])], "trajectory-models")
        self.assertEqual(DOWNLOAD.install(archive, item, self.root)["verified_files"], 1)
        self.assertEqual((self.root / name).read_bytes(), self.payloads[name])
        self.assert_no_paper_files()

    def test_archive_checksum_mismatch_writes_nothing(self):
        archive, item = self.archive()
        item["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA256|verification"):
            DOWNLOAD.install(archive, item, self.root)
        self.assert_no_paper_files()

    def test_member_checksum_mismatch_removes_partial_file(self):
        members = [("NecTo-main/"+name, b"wrong\n" if name.endswith("first.csv") else body)
                   for name, body in self.payloads.items() if name.startswith("data/paper/")]
        archive, item = self.archive(members)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            DOWNLOAD.install(archive, item, self.root)
        self.assertFalse((self.root / "data/paper/result_03/first.csv").exists())
        self.assertEqual(list(self.root.rglob("NecTo-*")), [])

    def test_incomplete_group_refused_before_writes(self):
        name = "data/paper/result_03/first.csv"
        archive, item = self.archive([("NecTo-main/"+name, self.payloads[name])])
        with self.assertRaisesRegex(ValueError, "complete requested group"):
            DOWNLOAD.install(archive, item, self.root)
        self.assert_no_paper_files()

    def test_unexpected_member_refused_before_writes(self):
        members = [("NecTo-main/"+name, body) for name, body in self.payloads.items()]
        archive, item = self.archive(members)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            DOWNLOAD.install(archive, item, self.root)
        self.assert_no_paper_files()

    def test_unknown_and_empty_groups_are_rejected(self):
        for group in ("software", "auxiliary-models"):
            with self.subTest(group=group):
                archive, item = self.archive([], group)
                with self.assertRaises(ValueError):
                    DOWNLOAD.install(archive, item, self.root)
                self.assert_no_paper_files()

    def test_unsafe_archive_paths_are_rejected(self):
        paths = ["NecTo-main/../escape.csv", "NecTo-main/data/paper/../../../escape.csv",
                 "/NecTo-main/data/paper/a.csv", "Other/data/paper/a.csv",
                 "NecTo-main/data\\paper\\a.csv", "NecTo-main/C:/a.csv",
                 "NecTo-main/data//paper/a.csv", "NecTo-main/data/paper/./a.csv"]
        for name in paths:
            with self.subTest(name=name):
                archive, item = self.archive([(name, b"alpha\n")])
                with self.assertRaises(ValueError):
                    DOWNLOAD.install(archive, item, self.root)
                self.assert_no_paper_files()
                self.assertFalse((self.work / "escape.csv").exists())

    def test_exact_and_casefold_duplicates_are_rejected(self):
        for second in ("NecTo-main/data/paper/result_03/first.csv", "NecTo-main/data/paper/result_03/FIRST.csv"):
            with self.subTest(second=second):
                archive, item = self.archive([
                    ("NecTo-main/data/paper/result_03/first.csv", b"alpha\n"), (second, b"alpha\n")])
                with self.assertRaisesRegex(ValueError, "duplicate|Unexpected"):
                    DOWNLOAD.install(archive, item, self.root)
                self.assert_no_paper_files()

    def test_archive_symlink_is_rejected(self):
        info = zipfile.ZipInfo("NecTo-main/data/paper/result_03/first.csv")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive, item = self.archive([(info, b"alpha\n")])
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            DOWNLOAD.install(archive, item, self.root)
        self.assert_no_paper_files()

    def test_existing_different_file_refuses_whole_preflight(self):
        target = self.root / "data/paper/result_04/second.csv"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"local edits\n")
        archive, item = self.archive()
        with self.assertRaises(FileExistsError):
            DOWNLOAD.install(archive, item, self.root)
        self.assertEqual(target.read_bytes(), b"local edits\n")
        self.assertFalse((self.root / "data/paper/result_03/first.csv").exists())

    def test_symlink_parent_cannot_escape_root(self):
        outside = self.work / "outside"
        outside.mkdir()
        (self.root / "data").mkdir()
        try:
            os.symlink(outside, self.root / "data/paper", target_is_directory=True)
        except OSError as error:
            self.skipTest("Directory symlinks unavailable: "+str(error))
        archive, item = self.archive()
        with self.assertRaisesRegex(ValueError, "Unsafe destination"):
            DOWNLOAD.install(archive, item, self.root)
        self.assertEqual(list(outside.iterdir()), [])


class DownloadTests(Fixture):
    def test_verified_download_and_cached_idempotence(self):
        archive, item = self.archive()
        cache = self.work / "cache"
        opener = Opener(archive.read_bytes())
        with patch.object(DOWNLOAD.urllib.request, "build_opener", return_value=opener):
            path = DOWNLOAD.download(item, {"tag":"fixture"}, cache)
            self.assertEqual(path.read_bytes(), archive.read_bytes())
            self.assertEqual(DOWNLOAD.download(item, {"tag":"fixture"}, cache), path)
        self.assertEqual(len(opener.requests), 1)

    def test_corrupt_cached_archive_is_preserved_and_rejected(self):
        _, item = self.archive()
        cache = self.work / "cache"; cache.mkdir()
        target = cache / item["file"]; target.write_bytes(b"local cache edits")
        with self.assertRaisesRegex(ValueError, "Cached archive differs"):
            DOWNLOAD.download(item, {"tag":"fixture"}, cache)
        self.assertEqual(target.read_bytes(), b"local cache edits")

    def test_download_checksum_failure_cleans_temporary(self):
        archive, item = self.archive()
        cache = self.work / "cache"
        opener = Opener(b"x" * item["bytes"])
        with patch.object(DOWNLOAD.urllib.request, "build_opener", return_value=opener):
            with self.assertRaisesRegex(ValueError, "verification"):
                DOWNLOAD.download(item, {"tag":"fixture"}, cache)
        self.assertEqual(list(cache.iterdir()), [])

    def test_insecure_asset_url_is_rejected_without_request(self):
        _, item = self.archive(); item["url"] = "http://example.invalid/assets.zip"
        opener = Opener()
        with patch.object(DOWNLOAD.urllib.request, "build_opener", return_value=opener):
            with self.assertRaisesRegex(ValueError, "HTTPS"):
                DOWNLOAD.download(item, {"tag":"fixture"}, self.work/"cache")
        self.assertEqual(opener.requests, [])

    def test_cache_filename_cannot_escape_cache_directory(self):
        archive, original = self.archive()
        paths = ["../escape.zip", str(self.work/"absolute-escape.zip"), "subdir/archive.zip", "subdir\\archive.zip", "C:archive.zip", "", ".", ".."]
        for index, filename in enumerate(paths):
            with self.subTest(filename=filename):
                item = dict(original, file=filename)
                opener = Opener(archive.read_bytes())
                with patch.object(DOWNLOAD.urllib.request, "build_opener", return_value=opener):
                    with self.assertRaises(ValueError):
                        DOWNLOAD.download(item, {"tag":"fixture"}, self.work/f"cache{index}")
                self.assertEqual(opener.requests, [])
        self.assertFalse((self.work/"escape.zip").exists())
        self.assertFalse((self.work/"absolute-escape.zip").exists())

    def test_private_asset_metadata_is_checked_before_download(self):
        archive, item = self.archive()
        asset = dict(name=item["file"],size=item["bytes"],digest="sha256:"+item["sha256"],
                     url="https://api.github.com/repos/Showmake2/NecTo/releases/assets/123")
        opener = Opener(json.dumps({"assets":[asset]}).encode(), archive.read_bytes())
        with patch.object(DOWNLOAD.urllib.request, "build_opener", return_value=opener):
            result = DOWNLOAD.download(item, {"tag":"fixture"}, self.work/"cache", token="unit-test-token")
        self.assertEqual(DOWNLOAD.sha256(result), item["sha256"])
        self.assertEqual(len(opener.requests), 2)
        self.assertEqual(opener.requests[0].get_header("Authorization"), "Bearer unit-test-token")
        self.assertEqual(opener.requests[1].full_url, asset["url"])
        bad = dict(asset, digest="sha256:"+"0"*64)
        opener = Opener(json.dumps({"assets":[bad]}).encode())
        with patch.object(DOWNLOAD.urllib.request, "build_opener", return_value=opener):
            with self.assertRaisesRegex(ValueError, "metadata differs"):
                DOWNLOAD.download(item, {"tag":"fixture"}, self.work/"bad-cache", token="unit-test-token")
        self.assertEqual(len(opener.requests), 1)


class RedirectTests(unittest.TestCase):
    def test_cross_host_redirect_strips_authorization(self):
        request = Request("https://api.github.com/assets/123", headers={"Authorization":"Bearer unit-test-token"})
        result = DOWNLOAD.SafeRedirect().redirect_request(request, None, 302, "Found", {}, "https://release-assets.githubusercontent.com/file.zip")
        self.assertIsNone(result.get_header("Authorization"))

    def test_same_host_redirect_keeps_authorization(self):
        request = Request("https://api.github.com/assets/123", headers={"Authorization":"Bearer unit-test-token"})
        result = DOWNLOAD.SafeRedirect().redirect_request(request, None, 302, "Found", {}, "https://api.github.com/assets/456")
        self.assertEqual(result.get_header("Authorization"), "Bearer unit-test-token")

    def test_https_to_http_redirect_is_rejected(self):
        request = Request("https://api.github.com/assets/123")
        with self.assertRaisesRegex(ValueError, "non-HTTPS"):
            DOWNLOAD.SafeRedirect().redirect_request(request, None, 302, "Found", {}, "http://example.invalid/file.zip")


if __name__ == "__main__":
    unittest.main()
