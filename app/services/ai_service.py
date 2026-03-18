import os
from openai import OpenAI

def analyze_text(text: str):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set. Please create a .env file with your API key.")

    client = OpenAI(api_key=api_key)

    prompt = f"""
    Analyze the following document and return:
    1. Summary
    2. Key points
    3. Sentiment

    Document:
    {text}
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful AI analyst."},
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content
