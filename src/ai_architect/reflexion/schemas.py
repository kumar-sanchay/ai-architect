from typing import List

from pydantic import BaseModel, Field


class Reflection(BaseModel):
    missing: str = Field(description='Critique of what is missing')
    superfluous: str = Field(description='Critique of what is superfluous detail')


class AnswerQuestion(BaseModel):
    answer: str = Field(description='~250 words detailed answer to the question')
    reflection: Reflection = Field(description='Your relection to the initial answer')
    search_queries: List[str] = Field(
        description='1-3 search queries for researching improvements to address the critique of the current answer'
    )


class ReviseAnswer(AnswerQuestion):
    references: List[str] = Field(description="All references for the answer")