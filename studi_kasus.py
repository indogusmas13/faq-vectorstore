import re

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

# ---------------------------------------------------------------------------
# 1. Embedding
# Simple bag-of-words embedding so the example runs offline.
# The vocabulary is built automatically from the documents.
# In production, replace with: from langchain_openai import OpenAIEmbeddings
# ---------------------------------------------------------------------------
STOPWORDS = {"a", "an", "the", "is", "are", "to", "of", "in", "on", "for", "and",
             "or", "my", "your", "i", "you", "it", "do", "does", "can", "how",
             "what", "when", "with", "by", "be", "at", "if", "me", "we"}


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class BowEmbeddings(Embeddings):
    def __init__(self, texts):
        self.vocab = sorted({w for t in texts for w in tokenize(t)})

    def _e(self, text):
        words = set(tokenize(text))
        return [float(w in words) for w in self.vocab]

    def embed_documents(self, texts):
        return [self._e(t) for t in texts]

    def embed_query(self, text):
        return self._e(text)


# ---------------------------------------------------------------------------
# 2. Documents (FAQ)
# ---------------------------------------------------------------------------
faqs = [
    ("account", "Forgot your password? Click 'Forgot password' on the login page to reset your account password."),
    ("account", "To change your email address, open Account Settings and edit the email field."),
    ("account", "To delete your account, contact customer support and confirm the request by email."),
    ("payment", "Refund: money back within 3-5 business days after the payment is cancelled."),
    ("payment", "We accept payment by credit card, debit card, bank transfer and e-wallet."),
    ("payment", "If your payment failed, check your card balance and try again, or use another payment method."),
    ("payment", "Invoices can be downloaded from the Orders menu after the payment is confirmed."),
    ("shipping", "Track your package with the tracking number in the Orders menu."),
    ("shipping", "Free shipping on orders over $10."),
    ("shipping", "Standard shipping takes 2-4 business days. Express shipping takes 1 business day."),
    ("shipping", "To change the shipping address, edit the order before it is shipped."),
    ("order", "To cancel an order, open the Orders menu and click Cancel before the order is shipped."),
    ("order", "Returns are accepted within 7 days of delivery if the product is unused."),
    ("order", "If you received a damaged product, send a photo to customer support within 2 days."),
    ("general", "Store opening hours: 8 AM - 9 PM, Monday to Saturday."),
    ("general", "Contact customer support by live chat, email or phone at 021-555-0100."),
]

docs = [
    Document(id=str(i), page_content=text, metadata={"category": cat})
    for i, (cat, text) in enumerate(faqs, start=1)
]

# ---------------------------------------------------------------------------
# 3. Vector store
# ---------------------------------------------------------------------------
embeddings = BowEmbeddings([d.page_content for d in docs])
store = InMemoryVectorStore(embedding=embeddings)
store.add_documents(docs)
print(f"Loaded {len(store.store)} documents, vocabulary size {len(embeddings.vocab)}\n")


# ---------------------------------------------------------------------------
# 4. Search based on user input
# ---------------------------------------------------------------------------
def search(query, k=3, category=None, min_score=0.1):
    # A query with no known words gives a zero vector -> cosine similarity fails (NaN).
    if not any(embeddings.embed_query(query)):
        return []
    filter_fn = (lambda doc: doc.metadata["category"] == category) if category else None
    results = store.similarity_search_with_score(query, k=k, filter=filter_fn)
    return [(doc, score) for doc, score in results if score >= min_score]


categories = sorted({d.metadata["category"] for d in docs})
print("Type a question to search the FAQ.")
print(f"Optional category filter: start with 'category: question', e.g. 'shipping: how long'")
print(f"Categories: {', '.join(categories)}")
print("Type 'exit' to quit.\n")

while True:
    try:
        text = input("Question: ").strip()
    except EOFError:
        print()
        break
    if not text:
        continue
    if text.lower() == "exit":
        break

    category = None
    prefix, sep, rest = text.partition(":")
    if sep and prefix.strip().lower() in categories:
        category, text = prefix.strip().lower(), rest.strip()

    results = search(text, category=category)
    if not results:
        print("  No matching FAQ found. Try other words.\n")
        continue
    for doc, score in results:
        print(f"  [{score:.3f}] ({doc.metadata['category']}) {doc.page_content}")
    print()

# ---------------------------------------------------------------------------
# 5. Save the store to a file
# ---------------------------------------------------------------------------
store.dump("faq.json")
print("Saved store to faq.json. Bye!")