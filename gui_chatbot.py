import json
from tkinter import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import difflib

# Load Knowledge Base 
with open("knowledge.json", "r", encoding="utf-8") as f:
    kb = json.load(f)

texts = [item["content"] for item in kb]
titles = [item["title"] for item in kb]

#  Priority Map 
priority_map = {
    "process": "process",
    "thread": "thread",
    "program": "program",
    "algorithm": "algorithm",
    "sorting": "sorting",
    "searching": "searching",
    "big data": "big data",
    "machine learning": "machine learning",
    "artificial intelligence": "artificial intelligence",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "operating system": "operating systems",
    "os": "operating systems"
}

# TF-IDF 
vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 3),
    min_df=1
)

kb_vectors = vectorizer.fit_transform(texts)

# Semantic Search
def semantic_search(query, threshold=0.05):
    query_norm = (
        query.lower()
        .strip()
        .replace("؟", "")
        .replace("?", "")
    )

    #  1) Priority Matching 
    for key, value in priority_map.items():
        if key in query_norm:
            for i, title in enumerate(titles):
                if value in title.lower():
                    return f"{titles[i]}:\n{texts[i]}"

    #  2) TF-IDF Similarity 
    query_vec = vectorizer.transform([query_norm])
    similarities = cosine_similarity(kb_vectors, query_vec).flatten()
    idx = int(np.argmax(similarities))

    if similarities[idx] >= threshold:
        return f"{titles[idx]}:\n{texts[idx]}"

    #  3) Spelling Mistakes 
    for i, title in enumerate(titles):
        for word in title.lower().split():
            if difflib.SequenceMatcher(None, query_norm, word).ratio() > 0.5:
                return f"{titles[i]}:\n{texts[i]}"

    return "للأسف مش لاقي إجابة مناسبة، جربي تعيدي صياغة السؤال ❤️"

# Send Message
def send_message(event=None):
    user_input = entry.get().strip()
    if not user_input:
        return

    chat_box.insert(END, f"أنت: {user_input}\n\n")
    entry.delete(0, END)

    normalized = user_input.lower().replace(" ", "")
    greetings = [
        "السلامعليكم",
        "السلامعليكمورحمةالله",
        "سلامعليكم",
        "مرحبا",
        "هلا",
        "hi",
        "hello"
    ]

    if normalized in greetings:
        answer = "وعليكم السلام 🌸"
    else:
        answer = semantic_search(user_input)

    chat_box.insert(END, f"البوت:\n{answer}\n\n")
    chat_box.see(END)

# GUI
window = Tk()
window.title("Student Helper Bot")
window.geometry("550x500")

window.bind("<Return>", send_message)

chat_box = Text(window, font=("Arial", 12), wrap=WORD)
chat_box.pack(padx=10, pady=10, fill=BOTH, expand=True)

entry = Entry(window, font=("Arial", 12))
entry.pack(padx=10, pady=5, fill=X)

send_btn = Button(window, text="إرسال", command=send_message, font=("Arial", 12))
send_btn.pack(pady=5)

chat_box.insert(
    END,
    "مرحباً! اسألني عن أي موضوع دراسي بالعربي أو الإنجليزي 🌸\n\n"
)

window.mainloop()


