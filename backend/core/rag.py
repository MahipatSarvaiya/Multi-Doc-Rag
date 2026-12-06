#retriver file

import os

from dotenv import load_dotenv
from openai import OpenAI

from .vectorstore import get_vector_store


load_dotenv()


# Groq client
openai_client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)


MODEL_NAME = "openai/gpt-oss-120b"


def ask_question(user_query, k=4):

    vector_db = get_vector_store()

    if vector_db is None:

        return {
            "answer": "No documents have been uploaded yet.",
            "sources": []
        }


    # Retrieve relevant chunks
    search_results = vector_db.similarity_search(
        query=user_query,
        k=k
    )


    if not search_results:

        return {
            "answer": "I could not find relevant information in the uploaded documents.",
            "sources": []
        }


    # Build context
    context_parts = []

    sources = []

    for result in search_results:

        page = result.metadata.get(
            "page",
            result.metadata.get(
                "page_label",
                "Unknown"
            )
        )

        source = result.metadata.get(
            "source",
            "Unknown"
        )

        context_parts.append(
            f"""
Page Content:
{result.page_content}

Page Number:
{page}

File:
{source}
"""
        )

        sources.append({
            "file": source,
            "page": page
        })


    context = "\n\n---\n\n".join(
        context_parts
    )


    SYSTEM_PROMPT = f"""
You are a helpful document question-answering assistant.

Answer the user's question ONLY using the provided context.

If the answer cannot be found in the context,
say that the information is not available in
the uploaded documents.

Always mention the relevant document name
and page number when possible.

CONTEXT:

{context}
"""


    response = openai_client.chat.completions.create(

        model=MODEL_NAME,

        messages=[

            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },

            {
                "role": "user",
                "content": user_query
            }

        ]
    )


    answer = response.choices[0].message.content


    return {
        "answer": answer,
        "sources": sources
    }