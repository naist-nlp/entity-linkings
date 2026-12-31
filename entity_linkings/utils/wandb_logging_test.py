import sys
import types

from .wandb_logging import log_evaluation_to_wandb


def test_log_evaluation_to_wandb_puts_settings_in_config_and_metrics_in_one_log(monkeypatch) -> None:
    # wandb is optional, so a stand-in records what would be sent. Leaving out project and
    # name lets wandb.init() take them from WANDB_PROJECT / WANDB_NAME.
    calls = {}

    class FakeRun:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            calls["finished"] = True

        def log(self, data):
            calls.setdefault("logs", []).append(data)

    def fake_init(**kwargs):
        calls["init"] = kwargs
        return FakeRun()

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=fake_init))

    log_evaluation_to_wandb({"retriever_id": "bm25"}, {"recall@1": 0.5, "mrr": 0.6})

    assert calls["init"] == {"config": {"retriever_id": "bm25"}, "job_type": "evaluation"}
    assert calls["logs"] == [{"recall@1": 0.5, "mrr": 0.6}]
    assert calls["finished"]
