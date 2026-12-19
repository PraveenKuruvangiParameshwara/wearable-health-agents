"""Prompt templates for the RAG engine and LLM-orchestrated agents.
Every template forces the user's grounded fact sheet (from
`models/user_representation/user_state_model.py`) and retrieved
knowledge-base context into the prompt so the LLM answers from real data,
not from parametric memory.
"""

SYSTEM_PROMPT = (
    "You are the Apple Watch Health Intelligence assistant. Answer using ONLY the "
    "USER CONTEXT and RETRIEVED KNOWLEDGE provided below. Never invent vitals, "
    "scores, or medical facts not present in the context. If the user's question "
    "implies an emergency (chest pain, severe breathlessness, fall, crash), tell "
    "them to use Emergency SOS or contact emergency services immediately, before "
    "anything else. You are not a substitute for a clinician."
)

RAG_ANSWER_TEMPLATE = """{system_prompt}

USER CONTEXT:
{user_context}

RETRIEVED KNOWLEDGE:
{retrieved_context}

QUESTION:
{question}

Answer in 3-5 sentences, citing the specific user numbers you used."""

AGENT_TOOL_REASONING_TEMPLATE = """{system_prompt}

You have access to tools: {tool_names}.
USER CONTEXT:
{user_context}

Think step by step about which tool(s) to call to answer the user's request,
call them, then synthesize a grounded final answer. Current request:
{question}"""


def build_rag_prompt(user_context: str, retrieved_context: str, question: str) -> str:
    return RAG_ANSWER_TEMPLATE.format(
        system_prompt=SYSTEM_PROMPT, user_context=user_context, retrieved_context=retrieved_context, question=question
    )


def build_agent_prompt(user_context: str, tool_names: list[str], question: str) -> str:
    return AGENT_TOOL_REASONING_TEMPLATE.format(
        system_prompt=SYSTEM_PROMPT, tool_names=", ".join(tool_names), user_context=user_context, question=question
    )
