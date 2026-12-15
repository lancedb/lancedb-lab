"""The Functions for the Functions lab (functions_lab.ipynb).

@function reads the function's source code to package it, so a Function must live in a
.py file like this one, not in a notebook cell.

The training table's columns are nullable, so each input is annotated Optional[str]: a plain
`str` parameter binds only a non-nullable column. Each Function returns a value for a null input.
"""
import time
from typing import Optional

from lancedb import function


@function
def title_display(title: Optional[str]) -> str:
    """Exercise 1 (manual refresh): turn 'Fresno,_California' into 'Fresno, California'."""
    return (title or "").replace("_", " ")


@function
def question_words(question: Optional[str]) -> int:
    """Exercise 2 (automatic refresh): count the words in a question."""
    return len((question or "").split())


@function(max_concurrency=1, batch_size=10)
def slow_title(title: Optional[str]) -> str:
    """Exercise 4 (cancel a job): title_display, but one second per row and one call at a time.

    11,873 rows at one second each would take over three hours, so the refresh is still
    running when you cancel it. Small batches keep each call well inside the per-call deadline.
    """
    time.sleep(1.0)
    return (title or "").replace("_", " ")
