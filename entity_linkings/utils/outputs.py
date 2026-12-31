from dataclasses import dataclass


@dataclass
class BaseSystemOutput:
    query: str
    start: int
    end: int
    id: str
