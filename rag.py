import ollama

def generate_answer(query, retrieved_docs):

    context = "\n\n".join([
        f"[{i+1}] {doc['text']}"
        for i, doc in enumerate(retrieved_docs)
    ])

    prompt = f'''
You are a technical question answering assistant.

Use ONLY the provided context.

Question:
{query}

Context:
{context}

Requirements:
- Answer in 3-5 sentences only
- Be concise and direct
- Avoid unnecessary details
- Use only the provided context
- Cite sources like [1], [2]
'''

    response = ollama.chat(
        model='phi3',
        messages=[
            {
                'role': 'user',
                'content': prompt
            }
        ]
    )

    answer = response['message']['content']

    answer = answer.replace("\\n", "\n")

    return answer