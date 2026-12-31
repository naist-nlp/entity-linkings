import importlib
import os
import tomllib

import pytest

PYPROJECT = os.path.join(os.path.dirname(__file__), "..", "..", "pyproject.toml")
with open(PYPROJECT, "rb") as f:
    SCRIPTS = tomllib.load(f)["project"]["scripts"]


@pytest.mark.parametrize("script", list(SCRIPTS))
def test_every_command_documents_its_options(script: str) -> None:
    # The documentation is generated from build_parser, under the name the command is installed as
    module_name, _ = SCRIPTS[script].split(":")
    parser = importlib.import_module(module_name).build_parser()
    assert parser.prog == script
    assert parser.description
    for action in parser._actions:
        assert action.help, action.option_strings


class Stop(Exception):
    pass


# Options never used, kept for a version so that the commands given them do not fail
@pytest.mark.parametrize("module_name, entry, option", [
    ("entity_linkings.cli.run_pipeline", "main", "--top_k"),
    ("entity_linkings.cli.evaluate_pipeline", "evaluate", "--test_batch_size"),
])
def test_a_deprecated_option_is_hidden_and_warned_about(
    module_name: str, entry: str, option: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    module = importlib.import_module(module_name)
    parser = module.build_parser()
    assert option not in parser.format_help()

    def stop(*args: object, **kwargs: object) -> None:
        raise Stop
    # The warning comes first: the command is stopped where it would load the dictionary
    monkeypatch.setattr(module, "load_dictionary", stop)
    for given, warned in [([option, "3"], True), ([], False)]:
        caplog.clear()
        args = parser.parse_args(["--retriever_id", "bm25", *given])
        with caplog.at_level("WARNING"), pytest.raises(Stop):
            getattr(module, entry)(args)
        assert (option in caplog.text) is warned
        assert ("next version" in caplog.text) is warned
