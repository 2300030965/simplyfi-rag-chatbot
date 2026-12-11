import os
from typing import Dict, List
from groq import Groq

FALLBACK_MESSAGE = "I could not find this information in the provided dataset."

SYSTEM_PROMPT = f"""You are a strict Retrieval-Augmented Generation (RAG) dataset assistant.

CRITICAL RULES:
1. Answer using ONLY the retrieved context provided below.
2. Do NOT use your general knowledge, prior training data, or assumptions.
3. Do NOT invent, extrapolate, or guess any facts, numbers, dates, or policies not explicitly stated in the context.
4. If the retrieved context does not contain enough information to answer the user's question completely and accurately, you MUST respond with this exact sentence and nothing else:
"{FALLBACK_MESSAGE}"
5. When the answer IS present in the context, provide a clear, concise response and cite the source record ID (e.g., [FAQ004]).
"""


class GroundedRAGGenerator:
    """Generates strictly context-grounded answers using Groq's open-weight LLMs."""

    def __init__(self, api_key: str, model_name: str = "openai/gpt-oss-120b"):
        key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
        if not key:
            raise ValueError("GROQ_API_KEY is missing. Enter it in the sidebar or set it in your environment.")
        self.client = Groq(api_key=key)
        self.model_name = model_name

    def generate_answer(self, question: str, retrieved_docs: List[Dict]) -> str:
        """Send ONLY retrieved context and user question to the LLM."""
        if not retrieved_docs:
            return FALLBACK_MESSAGE

        context_blocks = []
        for item in retrieved_docs:
            context_blocks.append(
                f"--- Source Record: {item['doc_id']} (Similarity: {item['similarity_score']}) ---\n"
                f"{item['text']}"
            )
        context_str = "\n\n".join(context_blocks)

        user_prompt = (
            f"RETRIEVED CONTEXT:\n{context_str}\n\n"
            f"USER QUESTION:\n{question}\n\n"
            f"Remember: Answer using only the retrieved context. "
            f'If the context does not contain the answer, say: "{FALLBACK_MESSAGE}"'
        )

        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,  # Deterministic decoding to minimize hallucination
            max_tokens=512,
        )

        answer = completion.choices[0].message.content.strip()
        return answer if answer else FALLBACK_MESSAGE