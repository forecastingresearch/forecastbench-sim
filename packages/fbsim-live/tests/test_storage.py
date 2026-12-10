"""Local and GCS storage, the latter on a fake bucket."""

import os
import stat

import pytest
from fbsim_live.storage import ABSENT, ANY, Conflict, GcsStorage, LocalStorage
from google.api_core.exceptions import PreconditionFailed


def test_local_files_get_the_usual_mode(tmp_path):
    old = os.umask(0o022)
    try:
        s = LocalStorage(tmp_path)
        s.write("a/new.json", b"{}", expect=ABSENT)
        s.write("a/replaced.json", b"{}", expect=ANY)
    finally:
        os.umask(old)
    for name in ("new.json", "replaced.json"):
        assert stat.S_IMODE((tmp_path / "a" / name).stat().st_mode) == 0o644


class FakeBlob:
    def __init__(self, bucket, name):
        self.bucket, self.name = bucket, name

    @property
    def generation(self):
        return self.bucket.objects[self.name][1]

    def download_as_bytes(self, if_generation_match=None):
        return self.bucket.objects[self.name][0]

    def upload_from_string(self, data, content_type=None, if_generation_match=None):
        current = self.bucket.objects.get(self.name)
        if if_generation_match is not None and (current[1] if current else 0) != if_generation_match:
            raise PreconditionFailed("412")
        self.bucket.objects[self.name] = (data, (current[1] if current else 0) + 1)
        if self.bucket.lose_response:  # the create landed; its response did not, so the client retries
            self.bucket.lose_response = False
            self.upload_from_string(data, content_type, if_generation_match)


class FakeBucket:
    def __init__(self):
        self.objects, self.lose_response = {}, False

    def blob(self, name):
        return FakeBlob(self, name)

    def get_blob(self, name):
        return FakeBlob(self, name) if name in self.objects else None


def _gcs():
    s = object.__new__(GcsStorage)
    s.root, s.prefix, s.bucket = "gs://b", "", FakeBucket()
    return s


def test_gcs_create_retried_after_a_lost_response_succeeds():
    s = _gcs()
    s.bucket.lose_response = True
    s.write("x.json", b"mine", expect=ABSENT)
    assert s.read("x.json")[0] == b"mine"


def test_gcs_create_over_other_content_conflicts():
    s = _gcs()
    s.write("x.json", b"theirs", expect=ABSENT)
    with pytest.raises(Conflict):
        s.write("x.json", b"mine", expect=ABSENT)
    s.write("x.json", b"theirs", expect=ABSENT)  # identical content: already there


def test_gcs_update_with_a_stale_token_conflicts():
    s = _gcs()
    s.write("x.json", b"a", expect=ABSENT)
    token = s.read("x.json")[1]
    s.write("x.json", b"b", expect=token)
    with pytest.raises(Conflict):
        s.write("x.json", b"b", expect=token)
