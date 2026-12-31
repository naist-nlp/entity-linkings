# entity-linkings

<p align="left">
<i>entity-linkings</i> is a unified library for entity linking.
</p>

<p align="left">
<a href="https://pypi.org/project/entity-linkings"><img alt="PyPi" src="https://img.shields.io/pypi/v/entity-linkings"></a>
<a href="https://github.com/naist-nlp/entity-linkings/blob/main/LICENSE"><img alt="GitHub" src="https://img.shields.io/github/license/naist-nlp/entity-linkings"></a>
<a href=""><img src="https://github.com/naist-nlp/entity-linkings/actions/workflows/ci.yaml/badge.svg"></a>
<a href="https://entity-linkings.readthedocs.io/"><img alt="Documentation" src="https://readthedocs.org/projects/entity-linkings/badge/?version=latest"></a>
</p>

The documentation is at [entity-linkings.readthedocs.io](https://entity-linkings.readthedocs.io/).

> [!IMPORTANT]
> Development of *entity-linkings* has moved to [YuSawan/entity-linkings](https://github.com/YuSawan/entity-linkings), and this repository is archived. Please open issues and pull requests there. The package keeps its name on PyPI, so `pip install entity-linkings` keeps working.


## Installation
```
# from PyPi
pip install entity-linkings

# from the source
git clone git@github.com:naist-nlp/entity-linkings.git
cd entity-linkings
pip install .

# for uv users
git clone git@github.com:naist-nlp/entity-linkings.git
cd entity-linkings
uv sync
```

If you intend to use the pipeline system, please download the spaCy en_core_web_sm model beforehand.
```
python -m spacy download en_core_web_sm
```


## Quick Start
entity-linkings provides two interfaces: command-line interface (CLI) and Python API.

### CLI
Command-line interface enables you to train/evaluate/run Entity Linkings system from command-line.
To set up an EL system, you need to train a candidate retriever using ```entitylinkings-train-retrieval``` and then build its index using ```entitylinkings-build-index```. For retrieval models that do not require training, such as BM25 or Prior, you can skip the training step and directly build the index using ```entitylinkings-build-index```.

In this example, e5bm25 can be executed with custom dataset.

```sh
entitylinkings-train-retrieval \
    --retriever_id  e5bm25 \
    --train_file train.jsonl \
    --validation_file validation.jsonl \
    --dictionary_id_or_path dictionary.jsonl \
    --output_dir save_model/ \
    --num_hard_negatives 4 \
    --num_train_epochs 10 \
    --train_batch_size 8 \
    --validation_batch_size 16 \
    --retriever_config e5bm25.yaml \
    --indexer_config indexer.yaml \
    --training_config training_args.yaml

entitylinkings-build-index \
    --retriever_id  e5bm25 \
    --retriever_model_name_or_path save_model/ \
    --dictionary_id_or_path dictionary.jsonl \
    --output_dir e5bm25_index/ \
    --indexer_config indexer.yaml
```

A retriever is set up from three things:
- `--retriever_config` (`e5bm25.yaml`) sets what the model is and is trained to do: tokens, prefixes, lengths, pooling, loss and so on. Training saves it with the model as `retriever_config.json`, and a trained model is then loaded with that file, so evaluating, indexing or running it takes no `--retriever_config` (passing one is an error). Training from it keeps that config too, and a `--retriever_config` given then changes only the values it sets. Models that are not trained here (BM25, Prior, a base model on the Hub such as `intfloat/e5-base`) still take `--retriever_config`.
- `--indexer_config` (`indexer.yaml`) sets how the index is built and searched: batch sizes, HNSW and `fp16`. It is one file under an `indexer:` key, shared by all retrievers, each of which takes the fields its indexer has. It is not saved, and any command can take it.
- `--attn_implementation` (e.g. `kernels-community/flash-attn2`) sets the attention the encoders are loaded with. Which ones work depends on the machine, so it is not saved either.

#### Training a Retriever in Two Rounds
Hard negatives are searched for with the retriever being trained, so before its first training they are little better than random. A dense retriever (e.g. `dualencoder`, `textembedding`) is therefore trained in two rounds, as in BLINK: first with in-batch negatives only, then with hard negatives from the index of the first round.
```sh
# Round 1: in-batch negatives only
entitylinkings-train-retrieval \
    --retriever_id dualencoder \
    --dictionary_id_or_path dictionary.jsonl \
    --train_file train.jsonl \
    --num_hard_negatives 0 \
    --output_dir round1/ \
    --retriever_config dualencoder.yaml \
    --training_config training_args.yaml

# Index the dictionary with the model of round 1
entitylinkings-build-index \
    --retriever_id dualencoder \
    --retriever_model_name_or_path round1/ \
    --dictionary_id_or_path dictionary.jsonl \
    --output_dir round1_index/

# Round 2: from the model of round 1, with hard negatives from its index
entitylinkings-train-retrieval \
    --retriever_id dualencoder \
    --retriever_model_name_or_path round1/ \
    --retriever_index_dir round1_index/ \
    --dictionary_id_or_path dictionary.jsonl \
    --train_file train.jsonl \
    --num_hard_negatives 4 \
    --output_dir round2/ \
    --training_config training_args.yaml
```
Round 2 keeps the config saved by round 1, so it takes no `--retriever_config`. A file given there changes only the values it sets, e.g. a lower `temperature` for round 2 alone.

Next, candidate reranker can trained with ```entitylinkings-train-reranker```.
This example is the FEVRY with custom candidate retriever.

```sh
entitylinkings-train-reranker \
    --reranker_id fevry \
    --reranker_model_name_or_path google-bert/bert-base-uncased \
    --retriever_id e5bm25 \
    --retriever_model_name_or_path save_model/ \
    --retriever_index_dir e5bm25_index/ \
    --dictionary_id_or_path dictionary.jsonl \
    --train_file train.jsonl \
    --validation_file validation.jsonl \
    --num_candidates 30 \
    --num_train_epochs 2 \
    --train_batch_size 8 \
    --validation_batch_size 16 \
    --output_dir save_fevry/ \
    --reranker_config fevry.yaml \
    --training_config training_args.yaml
```

A trained reranker is saved with its config as `reranker_config.json`, as a retriever is, so evaluating it takes no `--reranker_config`, and training from it changes only the values a `--reranker_config` sets.

Finally, you can evaluate Retriever or Reranker with ```entitylinkings-eval-retrieval``` or ```entitylinkings-eval-reranker```, respectively.
```sh
entitylinkings-eval-retrieval \
    --retriever_id e5bm25 \
    --retriever_model_name_or_path save_model/ \
    --retriever_index_dir e5bm25_index/ \
    --dictionary_id_or_path dictionary.jsonl \
    --test_file test.jsonl \
    --indexer_config indexer.yaml \
    --output_dir result/ \
    --test_batch_size 256 \
    --wandb
```

```sh
entitylinkings-eval-reranker \
    --reranker_id fevry \
    --reranker_model_name_or_path save_fevry/ \
    --retriever_id e5bm25 \
    --retriever_model_name_or_path save_model/ \
    --dictionary_id_or_path dictionary.jsonl \
    --test_file test.jsonl \
    --indexer_config indexer.yaml \
    --output_dir result/ \
    --test_batch_size 256 \
    --wandb
```

To log to W&B, set `report_to: wandb` in `training_args.yaml` for training, and pass `--wandb`
for evaluation. Either way, the run is configured with W&B's environment variables, such as
`WANDB_PROJECT` and `WANDB_NAME`.

You can change the arguments (e.g., context length) using configuration files.
One file per model holds its own settings, and `training_args.yaml` holds the training
arguments, which are the same whatever the model. Both are generated with their default
values by `entitylinkings-gen-config`.
```sh
entitylinkings-gen-config
```

### Sharing Models on the Hugging Face Hub
A trained retriever or reranker can be uploaded with `push_to_hub`. It uploads what `save_pretrained` writes: the weights, the tokenizer and `retriever_config.json` (`reranker_config.json` for a reranker). Log in with `hf auth login`, or set `HF_TOKEN`, beforehand.
```python
from entity_linkings import get_retrievers, load_dictionary

dictionary = load_dictionary("dictionary.jsonl")
retriever_cls = get_retrievers("e5bm25")
retriever = retriever_cls.from_pretrained("save_model/", dictionary)
retriever.push_to_hub("your-name/e5bm25-custom", private=True)
```

The repository id can then be given wherever the directory of a trained model can: `--retriever_model_name_or_path` and `--reranker_model_name_or_path` of every command, `from_pretrained`, and `Config(model_name_or_path=...)`. The model is downloaded and used as a local directory would be: the commands and `from_pretrained` load it with its saved config, and training from it starts from its weights and keeps that config but for the values a `--retriever_config` (or `--reranker_config`) sets. `Config(model_name_or_path=...)` takes its weights with the values of that `Config`.
```sh
entitylinkings-eval-retrieval \
    --retriever_id e5bm25 \
    --retriever_model_name_or_path your-name/e5bm25-custom \
    --dictionary_id_or_path dictionary.jsonl \
    --test_file test.jsonl \
    --output_dir result/
```

- The dictionary is not uploaded. Pass the one the model was trained with when loading it. FEVRY holds a weight for each entity, so it refuses a dictionary with a different number of entities.
- The index is not uploaded either. Build it with `entitylinkings-build-index`.
- BM25, Prior and ChatEL have no weights to save, so they cannot be pushed.
- A private repository is loaded with the same login or `HF_TOKEN`.

### Python API
This is an example of ChatEL over the candidates of Prior, with the ZELDA dictionary, via the API.
Valid IDs for `get_retrievers()` and `get_rerankers()` can be found with `get_retriever_ids()` and `get_reranker_ids()` respectively.
```python
from entity_linkings import (
    ELPipeline,
    get_retrievers,
    get_rerankers,
    load_dictionary
)

# Load Dictionary from dictionary_id or local path
dictionary = load_dictionary('zelda')

# Load Candidate Retriever
retriever_cls = get_retrievers('prior')
retriever = retriever_cls(
    dictionary,
    config=retriever_cls.Config(
        model_name_or_path="mention_counter.json"
    )
)

# Load Candidate Reranker (Optional), which reranks the candidates of the retriever
reranker_cls = get_rerankers('chatel')
reranker = reranker_cls(
    retriever,
    config=reranker_cls.Config(
        model_name_or_path="gpt-4o",
        token="<API_KEY>"
    )
)

# Create Pipeline with the reranker, or with the retriever alone
pipeline = ELPipeline(reranker)

# Prediction
sentence = "NAIST is in Ikoma."
spans = [(0, 5)]
predictions = pipeline.predict(sentence, spans)

print("Span: ", predictions[0].start, predictions[0].end)
print("ID: ", predictions[0].id)
print("Name: ", dictionary(predictions[0].id)["name"])
```
Without `spans`, `predict` finds the mentions with spaCy (`en_core_web_sm`).

## Available Models
### Candidate Retriever
* BM25
* Prior
* Dual Encoder Model ([Wu et al., 2020](https://aclanthology.org/2020.emnlp-main.519/))
* Text Embedding Model
* E5+BM25 ([Nakatani et al., 2025](https://aclanthology.org/2025.coling-main.486/))

### Candidate Reranker
* FEVRY ([Févry et al.,2020](https://arxiv.org/abs/2005.14253))
* Cross Encoder ([Wu et al., 2020](https://aclanthology.org/2020.emnlp-main.519/))
* ExtEnD ([Barba et al., 2022](https://aclanthology.org/2022.acl-long.177))
* FusionED ([Wang et al., 2024](https://aclanthology.org/2024.naacl-long.363))
* ChatEL ([Ding et al., 2024](https://aclanthology.org/2024.lrec-main.275))


## Entity Dictionary
### Available Dictionaries
The following dictionaries can be used directly by specifying the dictionary_id via the CLI. If you are using the Python API, you can download the dictionaries from the [Official Hugging Face Collection](https://huggingface.co/collections/naist-nlp/entity-linkings) using the ``load_dictionary()`` .

| dictionary_id | Dataset | Language | Domain |
| :-----  | :-----  | :----- | :------- |
| `kilt` | KILT ([Petroni et al., 2021](https://github.com/facebookresearch/KILT/)) | English | Wikipedia |
| `zelda`| ZELDA ([Milich and Akbik, 2023](https://github.com/flairNLP/zelda)) | English | Wikipedia |
| `zeshel`| ZeshEL ([Logeswaran et al., 2019](https://github.com/lajanugen/zeshel)) | English | Wikia |

### Custom Entity Dictionary
If you want to use our packages with your custom dictionaries, you need to convert to the following format:
```
{
  "id": "000011",
  "name": "NAIST",
  "description": "NAIST is located in Ikoma."
}
```

## Datasets
### Public datasets
The following datasets can be used directly by specifying the dataset_id via the CLI. If you are using the Python API, you can download datasets from the [Official Hugging Face Collection](https://huggingface.co/collections/naist-nlp/entity-linkings) using the ``load_dataset()`` from the Hugging Face datasets library.

| dataset_id | Dataset | Domain | Language | Ontology | Train | Licence |
| :----- | :----- | :----- | :------- | :------- | :------- | :-------|
| `kilt` | KILT ([Petroni et al., 2021](https://github.com/facebookresearch/KILT/)) | Wikipedia | English | Wikipedia | ✅ | Unknown* |
| `zelda` | ZELDA ([Milich and Akbik, 2023](https://github.com/flairNLP/zelda)) | Wikimedia | English | Wikipedia | ✅ | Unknown* |
| `msnbc` | MSNBC ([Cucerzan, 2007](http://research.microsoft.com/en-us/um/people/silviu/WebAssistant/TestData/)) | News | English | Wikipedia |  | Unknown* |
| `aquaint` | AQUAINT ([Milne and Witten, 2008](https://community.nzdl.org/wikification/)) | News | English | Wikipedia | | Unknown* |
| `ace2004` | ACE2004 ([Ratinov et al., 2011](https://cogcomp.seas.upenn.edu/page/resource_view/4)) | News | English | Wikipedia | | Unknown* |
| `kore50` | KORE50 ([Hoffart et al., 2012](https://www.mpi-inf.mpg.de/departments/databases-and-information-systems/research/ambiverse-nlu/aida/downloads)) | News | English | Wikipedia | | CC BY-SA 3.0 |
| `n3-r128` | N3-Reuters-128 ([Röder et al., 2014](https://github.com/dice-group/n3-collection)) | News | English | Wikipedia | | GNU AGPL-3.0 |
| `n3-r500` | N3-RSS-500 ([Röder et al., 2014](https://github.com/dice-group/n3-collection)) | RSS | English | Wikipedia | | GNU AGPL-3.0 |
| `derczynski` | Derczynski ([Derczynski et al., 2015](https://huggingface.co/datasets/strombergnlp/ipm_nel)) | Twitter | English | Wikipedia | | CC-BY 4.0 |
| `oke-2015` | OKE-2015 ([Nuzzolese et al., 2015](https://github.com/anuzzolese/oke-challenge)) | News | English | Wikipedia | | Unknown* |
| `oke-2016` | OKE-2016 ([Nuzzolese et al., 2016](https://github.com/anuzzolese/oke-challenge-2016)) | News | English | Wikipedia | ✅ | Unknown* |
| `wned-wiki` | WNED-WIKI ([Guo and Barbosa, 2018](https://github.com/U-Alberta/wned)) | Wikipedia | English | Wikipedia | ✅ | Unknown* |
| `wned-cweb` | WNED-CWEB ([Guo and Barbosa, 2018](https://github.com/U-Alberta/wned)) | Web | English | Wikipedia | | Apache License 2.0 |
| `unseen` | WikilinksNED Unseen-Mentions ([Onoe and Durrett, 2020](https://github.com/yasumasaonoe/ET4EL)) | News | English | Wikipedia | ✅ | CC-BY 3.0* |
| `tweeki`| Tweeki EL ([Harandizadeh and Singh, 2020](https://ucinlp.github.io/tweeki/)) | Twitter | English | Wikipedia | | Apache License 2.0 |
| `reddit-comments`| Reddit EL ([Botzer et al., 2021](https://doi.org/10.5281/zenodo.3970806)) | Reddit | English | Wikipedia | ✅ | CC-BY 4.0 |
| `reddit-posts`| Reddit EL ([Botzer et al., 2021](https://doi.org/10.5281/zenodo.3970806)) | Reddit | English | Wikipedia | | CC-BY 4.0 |
| `shadowlink-shadow` | ShadowLink ([Provatorova et al., 2021](https://huggingface.co/datasets/vera-pro/ShadowLink)) | Wikipedia | English | Wikipedia | | Unknown* |
| `shadowlink-top` | ShadowLink ([Provatorova et al., 2021](https://huggingface.co/datasets/vera-pro/ShadowLink)) | Wikipedia | English | Wikipedia | | Unknown* |
| `shadowlink-tail` | ShadowLink ([Provatorova et al., 2021](https://huggingface.co/datasets/vera-pro/ShadowLink)) | Wikipedia | English | Wikipedia | | Unknown* |
| `zeshel` | Zeshel ([Logeswaran et al., 2019](https://github.com/lajanugen/zeshel)) | Wikia | English | Wikia | ✅ | CC-BY-SA |
| `docred` | Linked-DocRED ([Genest et al., 2023](https://github.com/alteca/Linked-DocRED/)) | News | English | Wikipedia | ✅ | CC-BY 4.0 |

* Original MSNBC ([Cucerzan, 2007](https://borealisdata.ca/dataset.xhtml?persistentId=doi:10.7939/DVN/10968)) is not available due to expiration of the official link. You can download the dataset at [GERBIL official code](https://github.com/dice-group/gerbil/).
* ShadowLink and OKE-{2015,2016} are uncertain to use publicly, but they are provided at official repositories.
* WikilinksNED Unseen-Mentions is created by splitting the [WikilinksNED](https://github.com/yotam-happy/NEDforNoisyText). The WikilinksNED is derived from the [Wikilinks corpus](https://code.google.com/archive/p/wiki-links/downloads), which is made available under CC-BY 3.0.
* The following datasets are not publicly available, or uncertain to use. To evaluate on them, obtain them under their agreements and convert them to our format.
  * AIDA CoNLL-YAGO ([Hoffart et al., 2011](https://www.mpi-inf.mpg.de/departments/databases-and-information-systems/research/ambiverse-nlu/aida/downloads)): You must sign the agreement to use [Reuter Corpus](https://trec.nist.gov/data/reuters/reuters.html)
  * TACKBP-2010 ([Ji et al., 2011](https://blender.cs.illinois.edu/paper/kbp2011.pdf)): You must sign Text Analysis Conference (TAC) Knowledge Base Population Evaluation License Agreement.

### Custom Dataset
If you want to use our packages with the your private dataset, you must convert it to the following format:
```
{
  "id": "doc-001-P1",
  "text": "She graduated from NAIST.",
  "entities": [{"start": 19, "end": 24, "label": ["000011"]}],
}
```
