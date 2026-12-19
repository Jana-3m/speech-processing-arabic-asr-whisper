from arasr.train import upload_checkpoint


class FakeApi:
    def __init__(self, fail=False): self.calls, self.fail = [], fail
    def create_repo(self, repo, **kw): self.calls.append(("create", repo, kw["private"]))
    def upload_folder(self, **kw):
        if self.fail: raise RuntimeError("network down")
        self.calls.append(("upload", kw["repo_id"], kw["path_in_repo"], kw["folder_path"]))


def test_upload_ok_private_and_overwrites_latest(tmp_path):
    api = FakeApi()
    assert upload_checkpoint(api, "me/state", str(tmp_path / "checkpoint-500")) is True
    assert api.calls[0] == ("create", "me/state", True)
    assert api.calls[1][2] == "latest-checkpoint"


def test_upload_failure_never_raises(tmp_path):
    assert upload_checkpoint(FakeApi(fail=True), "me/state", str(tmp_path)) is False
