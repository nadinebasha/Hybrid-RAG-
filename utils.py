import json
import re
from pathlib import Path

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def load_documents(data_folder="data"):

    documents = []

    data_path = Path(data_folder)

    for file in data_path.glob("*.json"):

        with open(file, "r", encoding="utf-8") as f:

            data = json.load(f)

            if isinstance(data, list):

                for item in data:

                    if isinstance(item, dict):

                        title = item.get("title", "")
                        body = item.get("body", "")

                        text = f"{title} {body}"

                        if text.strip():

                            documents.append({
                                "source": file.name,
                                "title": title,
                                "text": clean_text(text)
                            })

    return documents