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

# Better TF-IDF settings for Arabic + English
vectorizer = TfidfVectorizer(
    analyzer='word',
    ngram_range=(1, 3),     # يفهم كلمات + عبارات
    min_df=1
)

kb_vectors = vectorizer.fit_transform(texts)

def semantic_search(query, threshold=0.05):
    # Normalize query
    query_norm = query.lower().strip()
    
    # Transform query to vector
    query_vec = vectorizer.transform([query_norm])
    similarities = cosine_similarity(kb_vectors, query_vec).flatten()
    
    # احصل على أعلى تشابه
    idx = int(np.argmax(similarities))
    
    if similarities[idx] >= threshold:
        return f"{titles[idx]}:\n{texts[idx]}"
    
    # لو التشابه قليل جداً، نجرب مطابقة شبهية بالكلمات
    for i, title in enumerate(titles):
        words = title.lower().split()
        for word in words:
            if difflib.SequenceMatcher(None, query_norm, word).ratio() > 0.6:
                return f"{titles[i]}:\n{texts[i]}"
    
    return "للأسف مش لاقية إجابة مناسبة. جربي تعيدي صياغة السؤال ❤️"

def send_message(event=None):
    user_input = entry.get().strip()
    if not user_input:
        return
    
    chat_box.insert(END, f"أنت: {user_input}\n\n")
    entry.delete(0, END)
    chat_box.see(END)

    # === الردود على التحيات بشكل مرن ===
    normalized_input = user_input.lower().replace(" ", "")
    greetings = ["السلامعليكم", "سلامعليكم", "السلامعليكمورحمةالله", "مرحبا", "هلا"]
    if normalized_input in greetings:
        answer = "وعليكم السلام 🌸"
    else:
        # === البحث في knowledge.json ===
        answer = semantic_search(user_input)

    chat_box.insert(END, f"البوت:\n{answer}\n\n")
    chat_box.see(END)

# GUI Window
window = Tk()
window.title("Student Helper Bot")
window.geometry("550x500")

# bind ENTER (مكانه الصحيح)
window.bind('<Return>', send_message)

chat_box = Text(window, font=("Arial", 12), wrap=WORD)
chat_box.pack(padx=10, pady=10, fill=BOTH, expand=True)

entry = Entry(window, font=("Arial", 12))
entry.pack(padx=10, pady=5, fill=X)

send_btn = Button(window, text="إرسال", command=send_message, font=("Arial", 12))
send_btn.pack(pady=5)

chat_box.insert(END, "مرحباً! اسألني عن أي موضوع من المحاضرات بالعربي أو الإنجليزي.\n")

window.mainloop()
