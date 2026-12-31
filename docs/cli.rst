Command Line
============

The commands installed with the package. Every option is also shown by ``--help``.

entitylinkings-train-retrieval
------------------------------

.. argparse::
   :module: entity_linkings.cli.train_retrieval
   :func: build_parser
   :prog: entitylinkings-train-retrieval

entitylinkings-build-index
--------------------------

.. argparse::
   :module: entity_linkings.cli.build_index
   :func: build_parser
   :prog: entitylinkings-build-index

entitylinkings-eval-retrieval
-----------------------------

.. argparse::
   :module: entity_linkings.cli.evaluate_retrieval
   :func: build_parser
   :prog: entitylinkings-eval-retrieval

entitylinkings-train-reranker
-----------------------------

.. argparse::
   :module: entity_linkings.cli.train_reranker
   :func: build_parser
   :prog: entitylinkings-train-reranker

entitylinkings-eval-reranker
----------------------------

.. argparse::
   :module: entity_linkings.cli.evaluate_reranker
   :func: build_parser
   :prog: entitylinkings-eval-reranker

entitylinkings-run-pipeline
---------------------------

.. argparse::
   :module: entity_linkings.cli.run_pipeline
   :func: build_parser
   :prog: entitylinkings-run-pipeline

entitylinkings-eval-pipeline
----------------------------

.. argparse::
   :module: entity_linkings.cli.evaluate_pipeline
   :func: build_parser
   :prog: entitylinkings-eval-pipeline

entitylinkings-gen-config
-------------------------

.. argparse::
   :module: entity_linkings.cli.gen_default_config
   :func: build_parser
   :prog: entitylinkings-gen-config
