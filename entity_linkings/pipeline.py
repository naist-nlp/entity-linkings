import abc
from typing import Optional

import spacy
from datasets import Dataset
from tqdm.auto import tqdm

from .candidate_reranker import RerankerBase
from .candidate_retriever import RetrieverBase
from .utils import BaseSystemOutput, calculate_inkb_f1


class ELPipeline(abc.ABC):
    '''Entity linking of raw text: the mentions found by spaCy, then linked by a model.

    Args:
        model: A reranker, which reranks the candidates of its own retriever, or a
            retriever alone, whose top candidate is taken.

    It loads spaCy's ``en_core_web_sm``, which has to be downloaded beforehand
    (``python -m spacy download en_core_web_sm``).
    '''
    def __init__(self, model: RetrieverBase | RerankerBase) -> None:
        self.model = model
        self.nlp = spacy.load("en_core_web_sm")

    def ner_predict(self, sentence: str) -> list[tuple[int, int]]:
        '''The spans of the named entities spaCy finds in sentence, as (start, end) character offsets.'''
        doc = self.nlp(sentence)
        spans = [(ent.start_char, ent.end_char) for ent in doc.ents]
        return spans

    def evaluate(self, dataset: Dataset, num_candidates: int = 30) -> dict[str, float]:
        '''Link the mentions spaCy finds in each text of dataset, and score them against its gold ones.

        Args:
            dataset: Texts with their gold mentions, in the format of a custom dataset.
            num_candidates: Candidates per mention, from the retriever, for the reranker
                to rank.

        Returns:
            The in-KB precision, recall and F1, under which a mention is right if its span
            and its entity both match a gold mention's. The NIL predictions and the NIL
            gold mentions are left out.
        '''
        pbar = tqdm(total=len(dataset), desc='Evaluate')
        all_predictions, all_golds = [], []
        for data in dataset:
            pbar.update()
            all_golds.append([ent for ent in data['entities'] if ent['label'] != ['-1']])
            # Mention detection
            text = data['text']
            pred_spans = self.ner_predict(text)
            if not pred_spans:
                all_predictions.append([])
                continue
            predictions = self.predict(text, spans=pred_spans, num_candidates=num_candidates)
            all_predictions.append([{'start': pred.start, 'end': pred.end, 'label': [pred.id]} for pred in predictions if pred.id != '-1'])
        pbar.close()
        metric = calculate_inkb_f1(all_predictions, all_golds)
        return metric

    def predict(self, sentence: str, spans: Optional[list[tuple[int, int]]] = None, num_candidates: int = 30) -> list[BaseSystemOutput]:
        '''Link the mentions of sentence.

        Args:
            sentence: The text.
            spans: The mentions, as (start, end) character offsets. Found by spaCy if left out.
            num_candidates: Candidates per mention, from the retriever, for the reranker
                to rank. Without a reranker, the top one is taken.

        Returns:
            One prediction per mention, in the order of spans.

        Raises:
            ValueError: If spans are left out and spaCy finds none.
        '''
        if not spans:
            spans = self.ner_predict(sentence)
            if not spans:
                raise ValueError("No spans found using SpaCy. Please ensure the sentence contains named entities.")
        if isinstance(self.model, RetrieverBase):
            predictions = self.model.predict(sentence, spans, top_k=num_candidates)
            top1_predictions = [preds[0] for preds in predictions]
        elif isinstance(self.model, RerankerBase):
            top1_predictions = self.model.predict(sentence, spans, num_candidates=num_candidates)
        else:
            raise ValueError("The model should be either a RetrieverBase or RerankerBase instance.")
        return top1_predictions
