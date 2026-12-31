Dictionaries and Datasets
=========================

Entity dictionaries
-------------------

A dictionary is given by its id or as a local file, to the ``--dictionary_id_or_path`` of
every command, or to :func:`~entity_linkings.load_dictionary`. The public ones are in the
`Hugging Face collection <https://huggingface.co/collections/naist-nlp/entity-linkings>`__.

.. list-table::
   :header-rows: 1

   * - dictionary_id
     - Dataset
     - Language
     - Domain
   * - ``kilt``
     - KILT (`Petroni et al., 2021 <https://github.com/facebookresearch/KILT/>`__)
     - English
     - Wikipedia
   * - ``zelda``
     - ZELDA (`Milich and Akbik, 2023 <https://github.com/flairNLP/zelda>`__)
     - English
     - Wikipedia
   * - ``zeshel``
     - ZeshEL (`Logeswaran et al., 2019 <https://github.com/lajanugen/zeshel>`__)
     - English
     - Wikia

A custom dictionary is a JSON Lines file, one entity per line:

.. code-block:: json

   {"id": "000011", "name": "NAIST", "description": "NAIST is located in Ikoma."}

An entity with no description is encoded by the models with ``"<name> is an entity in
this dictionary."`` in its place. The dictionary itself keeps it without one.
The NIL entity, with the id ``-1``, is added to every dictionary: a mention of an entity
missing from it links to NIL, and so does a gold label missing from it.

Datasets
--------

A dataset is given by its id to ``--dataset_id``, or as local files to ``--train_file``,
``--validation_file`` and ``--test_file``. The public ones are in the same collection.

.. list-table::
   :header-rows: 1

   * - dataset_id
     - Dataset
     - Domain
     - Language
     - Ontology
     - Train
     - Licence
   * - ``kilt``
     - KILT (`Petroni et al., 2021 <https://github.com/facebookresearch/KILT/>`__)
     - Wikipedia
     - English
     - Wikipedia
     - ✅
     - Unknown*
   * - ``zelda``
     - ZELDA (`Milich and Akbik, 2023 <https://github.com/flairNLP/zelda>`__)
     - Wikimedia
     - English
     - Wikipedia
     - ✅
     - Unknown*
   * - ``msnbc``
     - MSNBC (`Cucerzan, 2007 <http://research.microsoft.com/en-us/um/people/silviu/WebAssistant/TestData/>`__)
     - News
     - English
     - Wikipedia
     - 
     - Unknown*
   * - ``aquaint``
     - AQUAINT (`Milne and Witten, 2008 <https://community.nzdl.org/wikification/>`__)
     - News
     - English
     - Wikipedia
     - 
     - Unknown*
   * - ``ace2004``
     - ACE2004 (`Ratinov et al., 2011 <https://cogcomp.seas.upenn.edu/page/resource_view/4>`__)
     - News
     - English
     - Wikipedia
     - 
     - Unknown*
   * - ``kore50``
     - KORE50 (`Hoffart et al., 2012 <https://www.mpi-inf.mpg.de/departments/databases-and-information-systems/research/ambiverse-nlu/aida/downloads>`__)
     - News
     - English
     - Wikipedia
     - 
     - CC BY-SA 3.0
   * - ``n3-r128``
     - N3-Reuters-128 (`Röder et al., 2014 <https://github.com/dice-group/n3-collection>`__)
     - News
     - English
     - Wikipedia
     - 
     - GNU AGPL-3.0
   * - ``n3-r500``
     - N3-RSS-500 (`Röder et al., 2014 <https://github.com/dice-group/n3-collection>`__)
     - RSS
     - English
     - Wikipedia
     - 
     - GNU AGPL-3.0
   * - ``derczynski``
     - Derczynski (`Derczynski et al., 2015 <https://huggingface.co/datasets/strombergnlp/ipm_nel>`__)
     - Twitter
     - English
     - Wikipedia
     - 
     - CC-BY 4.0
   * - ``oke-2015``
     - OKE-2015 (`Nuzzolese et al., 2015 <https://github.com/anuzzolese/oke-challenge>`__)
     - News
     - English
     - Wikipedia
     - 
     - Unknown*
   * - ``oke-2016``
     - OKE-2016 (`Nuzzolese et al., 2016 <https://github.com/anuzzolese/oke-challenge-2016>`__)
     - News
     - English
     - Wikipedia
     - ✅
     - Unknown*
   * - ``wned-wiki``
     - WNED-WIKI (`Guo and Barbosa, 2018 <https://github.com/U-Alberta/wned>`__)
     - Wikipedia
     - English
     - Wikipedia
     - ✅
     - Unknown*
   * - ``wned-cweb``
     - WNED-CWEB (`Guo and Barbosa, 2018 <https://github.com/U-Alberta/wned>`__)
     - Web
     - English
     - Wikipedia
     - 
     - Apache License 2.0
   * - ``unseen``
     - WikilinksNED Unseen-Mentions (`Onoe and Durrett, 2020 <https://github.com/yasumasaonoe/ET4EL>`__)
     - News
     - English
     - Wikipedia
     - ✅
     - CC-BY 3.0*
   * - ``tweeki``
     - Tweeki EL (`Harandizadeh and Singh, 2020 <https://ucinlp.github.io/tweeki/>`__)
     - Twitter
     - English
     - Wikipedia
     - 
     - Apache License 2.0
   * - ``reddit-comments``
     - Reddit EL (`Botzer et al., 2021 <https://doi.org/10.5281/zenodo.3970806>`__)
     - Reddit
     - English
     - Wikipedia
     - ✅
     - CC-BY 4.0
   * - ``reddit-posts``
     - Reddit EL (`Botzer et al., 2021 <https://doi.org/10.5281/zenodo.3970806>`__)
     - Reddit
     - English
     - Wikipedia
     - 
     - CC-BY 4.0
   * - ``shadowlink-shadow``
     - ShadowLink (`Provatorova et al., 2021 <https://huggingface.co/datasets/vera-pro/ShadowLink>`__)
     - Wikipedia
     - English
     - Wikipedia
     - 
     - Unknown*
   * - ``shadowlink-top``
     - ShadowLink (`Provatorova et al., 2021 <https://huggingface.co/datasets/vera-pro/ShadowLink>`__)
     - Wikipedia
     - English
     - Wikipedia
     - 
     - Unknown*
   * - ``shadowlink-tail``
     - ShadowLink (`Provatorova et al., 2021 <https://huggingface.co/datasets/vera-pro/ShadowLink>`__)
     - Wikipedia
     - English
     - Wikipedia
     - 
     - Unknown*
   * - ``zeshel``
     - Zeshel (`Logeswaran et al., 2019 <https://github.com/lajanugen/zeshel>`__)
     - Wikia
     - English
     - Wikia
     - ✅
     - CC-BY-SA
   * - ``docred``
     - Linked-DocRED (`Genest et al., 2023 <https://github.com/alteca/Linked-DocRED/>`__)
     - News
     - English
     - Wikipedia
     - ✅
     - CC-BY 4.0

* Original MSNBC (`Cucerzan, 2007 <https://borealisdata.ca/dataset.xhtml?persistentId=doi:10.7939/DVN/10968>`__) is not available due to expiration of the official link. You can download the dataset at `GERBIL official code <https://github.com/dice-group/gerbil/>`__.

* ShadowLink and OKE-{2015,2016} are uncertain to use publicly, but they are provided at official repositories.

* WikilinksNED Unseen-Mentions is created by splitting the `WikilinksNED <https://github.com/yotam-happy/NEDforNoisyText>`__. The WikilinksNED is derived from the `Wikilinks corpus <https://code.google.com/archive/p/wiki-links/downloads>`__, which is made available under CC-BY 3.0.

* The following datasets are not publicly available, or uncertain to use. To evaluate on them, obtain them under their agreements and convert them to our format.

  * AIDA CoNLL-YAGO (`Hoffart et al., 2011 <https://www.mpi-inf.mpg.de/departments/databases-and-information-systems/research/ambiverse-nlu/aida/downloads>`__): You must sign the agreement to use `Reuter Corpus <https://trec.nist.gov/data/reuters/reuters.html>`__

  * TACKBP-2010 (`Ji et al., 2011 <https://blender.cs.illinois.edu/paper/kbp2011.pdf>`__): You must sign Text Analysis Conference (TAC) Knowledge Base Population Evaluation License Agreement.

A custom dataset is a JSON Lines file, one text per line, with its mentions as character
offsets and the ids of their entities:

.. code-block:: json

   {"id": "doc-001-P1", "text": "She graduated from NAIST.", "entities": [{"start": 19, "end": 24, "label": ["000011"]}]}

A gold label missing from the dictionary counts as NIL, and is reported once when the
dataset is loaded. ``--remove_nil`` leaves the NIL labels out.
