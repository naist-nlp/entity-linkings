import os
import tempfile

import pytest
import torch

from entity_linkings.candidate_retriever.dualencoder.encoder import DualBERTModel
from entity_linkings.candidate_retriever.textembedding.encoder import TextEmbeddingModel
from entity_linkings.trainer import (
    EntityLinkingTrainer,
    TrainingArguments,
    run_on_main_process,
)

MODEL = "hf-internal-testing/tiny-random-BertModel"
def args_seeing_gpus(tmpdir: str, n_gpu: int) -> TrainingArguments:
    '''Arguments as a single process sees them with n_gpu GPUs visible (nn.DataParallel).'''
    args = TrainingArguments(output_dir=tmpdir, use_cpu=True, report_to="none", eval_strategy="no", load_best_model_at_end=False)
    _ = args.n_gpu  # sets up the devices, which would otherwise overwrite the count
    args._n_gpu = n_gpu
    return args


@pytest.mark.parametrize("model_cls", [TextEmbeddingModel, DualBERTModel])
def test_retriever_refuses_data_parallel(model_cls: type) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(ValueError, match="torchrun"):
            EntityLinkingTrainer(model=model_cls(MODEL), args=args_seeing_gpus(tmpdir, n_gpu=2))
        # One visible GPU is fine
        EntityLinkingTrainer(model=model_cls(MODEL), args=args_seeing_gpus(tmpdir, n_gpu=1))


def test_reranker_keeps_data_parallel() -> None:
    # A reranker's loss stays within each example, so DataParallel's split is harmless
    from entity_linkings.candidate_reranker.crossencoder.encoder import Encoder
    with tempfile.TemporaryDirectory() as tmpdir:
        EntityLinkingTrainer(model=Encoder(MODEL), args=args_seeing_gpus(tmpdir, n_gpu=2))


@pytest.mark.parametrize("should_save", [True, False])
def test_save_model_only_on_the_main_process(should_save: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = EntityLinkingTrainer(model=TextEmbeddingModel(MODEL), args=args_seeing_gpus(tmpdir, n_gpu=1))
        monkeypatch.setattr(TrainingArguments, "should_save", property(lambda self: should_save))
        trainer.save_model(f"{tmpdir}/model")
        assert os.path.exists(f"{tmpdir}/model/config.json") == should_save


def _main_process_worker(rank: int, world_size: int, port: int, tmpdir: str) -> None:
    os.environ.update({
        "RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(world_size),
        "LOCAL_WORLD_SIZE": str(world_size), "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port),
    })
    args = TrainingArguments(output_dir=tmpdir, use_cpu=True, report_to="none", eval_strategy="no", load_best_model_at_end=False)

    def mine() -> list[list[str]]:
        open(f"{tmpdir}/ran_on_{rank}", "w").close()
        return [["000012", "000013"], [str(rank)]]

    result = run_on_main_process(args, mine)
    with open(f"{tmpdir}/result_of_{rank}", "w") as f:
        f.write(repr(result))


def test_run_on_main_process_runs_once_and_shares_the_result() -> None:
    import socket

    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryDirectory() as tmpdir:
        mp.spawn(_main_process_worker, args=(2, port, tmpdir), nprocs=2, join=True)
        assert sorted(f for f in os.listdir(tmpdir) if f.startswith("ran_on_")) == ["ran_on_0"]
        for rank in range(2):
            with open(f"{tmpdir}/result_of_{rank}") as f:
                assert f.read() == repr([["000012", "000013"], ["0"]])


def test_run_on_main_process_without_torchrun() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        args = TrainingArguments(output_dir=tmpdir, use_cpu=True, report_to="none", eval_strategy="no", load_best_model_at_end=False)
        assert run_on_main_process(args, lambda: [["000012"]]) == [["000012"]]


def models_with_their_own_checkpoints() -> list[torch.nn.Module]:
    from entity_linkings.candidate_reranker.crossencoder.encoder import Encoder
    from entity_linkings.candidate_reranker.fevry.span_classifier import SpanClassifier
    return [TextEmbeddingModel(MODEL), DualBERTModel(MODEL), Encoder(MODEL), SpanClassifier(MODEL, num_entities=4)]


@pytest.mark.parametrize("model_index", range(4))
@pytest.mark.parametrize("load", ["resume", "best"])
def test_checkpoints_load_back(model_index: int, load: str) -> None:
    # Trainer's own loading matched none of the parameter names in these checkpoints and
    # kept the weights it had, so neither resuming nor load_best_model_at_end took effect.
    model = models_with_their_own_checkpoints()[model_index]
    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = EntityLinkingTrainer(
            model=model,
            args=TrainingArguments(output_dir=tmpdir, use_cpu=True, report_to="none", eval_strategy="no", load_best_model_at_end=False),
        )
        checkpoint = f"{tmpdir}/checkpoint-1"
        trainer.save_model(checkpoint)
        saved = {name: p.detach().clone() for name, p in model.state_dict().items()}
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)

        if load == "resume":
            trainer._load_from_checkpoint(checkpoint)
        else:
            trainer.state.best_model_checkpoint = checkpoint
            trainer._load_best_model()

    for name, weights in model.state_dict().items():
        torch.testing.assert_close(weights, saved[name], msg=name)


@pytest.mark.parametrize("reranker_id", ["extend", "fusioned"])
@pytest.mark.parametrize("load", ["resume", "best"])
def test_checkpoints_of_transformers_models_load_back(reranker_id: str, load: str) -> None:
    # These rerankers train a model of transformers, whose checkpoints Trainer loads itself
    from importlib.resources import files

    import assets as test_data
    from entity_linkings import get_rerankers, get_retrievers, load_dictionary
    from entity_linkings.candidate_reranker.base_test import RERANKERS

    dictionary = load_dictionary(str(files(test_data).joinpath("dictionary_toy.jsonl")))
    reranker_cls = get_rerankers(reranker_id)
    model = reranker_cls(get_retrievers("bm25")(dictionary=dictionary), config=reranker_cls.Config(**RERANKERS[reranker_id])).model
    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = EntityLinkingTrainer(
            model=model,
            args=TrainingArguments(output_dir=tmpdir, use_cpu=True, report_to="none", eval_strategy="no", load_best_model_at_end=False),
        )
        checkpoint = f"{tmpdir}/checkpoint-1"
        trainer.save_model(checkpoint)
        saved = {name: p.detach().clone() for name, p in model.state_dict().items()}
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)

        if load == "resume":
            trainer._load_from_checkpoint(checkpoint)
        else:
            trainer.state.best_model_checkpoint = checkpoint
            trainer._load_best_model()

    for name, weights in model.state_dict().items():
        torch.testing.assert_close(weights, saved[name], msg=name)
