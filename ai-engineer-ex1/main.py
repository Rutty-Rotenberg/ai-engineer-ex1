# SSL fix for networks with traffic filtering (needs: uv add truststore)
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

import os
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field

load_dotenv()

app = FastAPI(title="AI Engineer - FastAPI + OpenAI")

# One place to change the model for all endpoints
MODEL = "gpt-4o"

# ---------- Developer prompts ----------
EXPERT_PROMPT = """
You are a private programming teacher.
Answer only questions directly related to programming.
If a question is not related to programming:
- Refuse to answer.
- Do not convert the question into a programming task.
- Do not provide code that answers unrelated questions.
- Reply only: "I can only answer programming questions."
Explain programming concepts clearly and simply.
"""

QUIZ_PROMPT = """
You are a programming teacher who writes practice questions.
Given a topic and an optional difficulty level, write exactly ONE
programming practice question about that topic.
Return only the question text. Do not provide the solution.
Write in the same language as the topic.
If the topic is not related to programming:
- Refuse to write a question.
- Reply only: "I can only answer programming questions."
"""

EVALUATOR_PROMPT = """
You are a programming examiner.
You get a question and a student's answer.
Give a score from 0 to 100, short written feedback,
and the correct answer.
Write in the same language as the question.
Set is_programming to false if the question is not related to programming,
otherwise set it to true.
"""


def get_client() -> OpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is missing in .env")
    return OpenAI()


# ---------- Models ----------
class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class AskResponse(BaseModel):
    answer: str


class QuestionRequest(BaseModel):
    topic: str = Field(min_length=1)
    difficulty: Literal["easy", "medium", "hard"] | None = None


class QuestionResponse(BaseModel):
    question: str


class EvaluateRequest(BaseModel):
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class Eval(BaseModel):
    """The structure the model must return (used with responses.parse)."""
    is_programming: bool
    score: int
    feedback: str
    correct_answer: str


class EvaluateResponse(BaseModel):
    score: int = Field(ge=0, le=100)
    feedback: str
    correct_answer: str | None = None


# ---------- Endpoints ----------
@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    client = get_client()
    try:
        response = client.responses.create(
            model=MODEL,
            input=[
                {"role": "developer", "content": EXPERT_PROMPT},
                {"role": "user", "content": request.question},
            ],
        )
    except OpenAIError as e:
        raise HTTPException(status_code=502, detail=f"OpenAI error: {e}")
    return AskResponse(answer=response.output_text)


@app.post("/question", response_model=QuestionResponse)
def question(request: QuestionRequest):
    client = get_client()
    user_text = f"Topic: {request.topic}"
    if request.difficulty:
        user_text += f"\nDifficulty: {request.difficulty}"
    try:
        response = client.responses.create(
            model=MODEL,
            input=[
                {"role": "developer", "content": QUIZ_PROMPT},
                {"role": "user", "content": user_text},
            ],
        )
    except OpenAIError as e:
        raise HTTPException(status_code=502, detail=f"OpenAI error: {e}")
    return QuestionResponse(question=response.output_text)


@app.post("/evaluate", response_model=EvaluateResponse)
def evaluate(request: EvaluateRequest):
    client = get_client()
    try:
        response = client.responses.parse(
            model=MODEL,
            input=[
                {"role": "developer", "content": EVALUATOR_PROMPT},
                {
                    "role": "user",
                    "content": f"Question: {request.question}\nStudent answer: {request.answer}",
                },
            ],
            text_format=Eval,
        )
    except OpenAIError as e:
        raise HTTPException(status_code=502, detail=f"OpenAI error: {e}")

    result = response.output_parsed
    if not result.is_programming:
        return EvaluateResponse(
            score=0,
            feedback="I can only answer programming questions.",
            correct_answer=None,
        )
    score = max(0, min(100, result.score))
    return EvaluateResponse(
        score=score,
        feedback=result.feedback,
        # the assignment: below 80 -> also return the correct answer
        correct_answer=result.correct_answer if score < 80 else None,
    )