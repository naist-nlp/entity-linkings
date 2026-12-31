Training a Retriever in Two Rounds
==================================

Hard negatives are searched for with the retriever being trained, so before its first
training they are little better than random. A dense retriever (e.g. ``dualencoder``,
``textembedding``) is therefore trained in two rounds, as in BLINK: first with in-batch
negatives only, then with hard negatives from the index of the first round.

.. code-block:: sh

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

Round 2 keeps the config saved by round 1, so it takes no ``--retriever_config``. A file
given there changes only the values it sets, e.g. a lower ``temperature`` for round 2
alone.

E5BM25 takes its hard negatives from BM25 rather than from its own index, so it needs no
first round.

Training on several GPUs
------------------------

Launch one process per GPU with ``torchrun``:

.. code-block:: sh

   torchrun --nproc_per_node 4 --no-python entitylinkings-train-retrieval ...

The main process searches for the hard negatives and builds the index, and hands them to
the others. A single process that sees several GPUs is refused, as ``nn.DataParallel``
would break the in-batch negatives of the retrievers. Select the GPUs with
``CUDA_VISIBLE_DEVICES``.
