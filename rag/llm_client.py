"""Thin LLM orchestration layer over OpenAI, Anthropic, and AWS Bedrock,
so the RAG engine and agents can swap providers (e.g. dev on OpenAI,
prod on Bedrock for a government/CMS-style deployment) without touching
call sites. Returns `None` cleanly if no provider is configured so every
caller's fallback path (see `HealthRAGEngine.answer`) kicks in.
"""
from __future__ import annotations

from config.settings import settings


class LLMClient:
    def __init__(self, provider: str = "auto", model: str | None = None):
        self.provider = provider
        self.model = model
        if provider == "auto":
            if settings.anthropic_api_key:
                self.provider = "anthropic"
            elif settings.openai_api_key:
                self.provider = "openai"
            elif settings.aws_access_key_id:
                self.provider = "bedrock"
            else:
                self.provider = "none"

    def complete(self, prompt: str, max_tokens: int = 400) -> str:
        if self.provider == "anthropic":
            return self._complete_anthropic(prompt, max_tokens)
        if self.provider == "openai":
            return self._complete_openai(prompt, max_tokens)
        if self.provider == "bedrock":
            return self._complete_bedrock(prompt, max_tokens)
        raise RuntimeError("No LLM provider configured")

    def _complete_anthropic(self, prompt: str, max_tokens: int) -> str:
        import anthropic

        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        resp = client.messages.create(
            model=self.model or "claude-sonnet-5",
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text

    def _complete_openai(self, prompt: str, max_tokens: int) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)
        resp = client.chat.completions.create(
            model=self.model or "gpt-4o-mini",
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content

    def _complete_bedrock(self, prompt: str, max_tokens: int) -> str:
        import json

        import boto3

        client = boto3.client("bedrock-runtime", region_name=settings.aws_region)
        body = json.dumps(
            {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }
        )
        response = client.invoke_model(modelId=self.model or settings.bedrock_model_id, body=body)
        payload = json.loads(response["body"].read())
        return payload["content"][0]["text"]
