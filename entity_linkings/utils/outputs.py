from dataclasses import dataclass


@dataclass
class BaseSystemOutput:
    '''A mention linked by a model.

    Attributes:
        query: The text of the mention.
        start: Where the mention starts in the text, as a character offset.
        end: Where the mention ends in the text, as a character offset.
        id: The id of the entity it is linked to (the NIL entity's for none). Look it up
            with ``dictionary(id)``.
    '''
    query: str
    start: int
    end: int
    id: str
