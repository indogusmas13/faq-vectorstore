# FAQ Search with LangChain InMemoryVectorStore

A small case study of LangChain's `InMemoryVectorStore`: a customer types a question and the store returns the most similar FAQ entry.

Tested with `langchain-core==1.9.2` and `numpy==2.5.5` on Python 3.

## Project structure

```
faq-vectorstore/
├── Dockerfile
├── README.md
├── requirements.txt
└── studi_kasus.py
```

| File | Purpose |
| --- | --- |
| `studi_kasus.py` | The case study script |
| `requirements.txt` | Python dependencies (`langchain-core==1.9.2`, `numpy==2.5.5`) |
| `Dockerfile` | Container setup (`python:3.12-slim`) |

## Run without Docker

```bash
pip install -r requirements.txt
python studi_kasus.py
```

## Run with Docker

```bash
docker build -t faq-vectorstore .
docker run -it --rm faq-vectorstore
```

`-it` is required: the program reads questions from the keyboard with `input()`. Without it, the program exits immediately.

To keep `faq.json` (written by `dump()` on exit) on your machine, mount the project folder:

```bash
# Linux / macOS
docker run -it --rm -v "$(pwd)":/app faq-vectorstore

# Windows PowerShell
docker run -it --rm -v "${PWD}:/app" faq-vectorstore
```

> Note: `numpy` is required. `langchain-core` does not install it, but `InMemoryVectorStore` needs it for cosine similarity search.

## How to use

Type a question and press Enter. The program shows up to 3 matching FAQ entries with their similarity score.

| Input | Result |
| --- | --- |
| `I forgot my password` | Search all categories |
| `shipping: change address` | Search only the `shipping` category |
| `exit` | Save the store to `faq.json` and quit |

Categories: `account`, `payment`, `shipping`, `order`, `general` (16 FAQ entries in total).
Results with a score below `0.1` are hidden. A question with no known words returns "No matching FAQ found".

## Example session

```
Question: I forgot my password
  [0.535] (account) Forgot your password? Click 'Forgot password' on the login page to reset your account password.

Question: shipping: change address
  [0.535] (shipping) To change the shipping address, edit the order before it is shipped.

Question: what is the weather today
  No matching FAQ found. Try other words.

Question: how to cancel order
  [0.500] (order) To cancel an order, open the Orders menu and click Cancel before the order is shipped.
  [0.267] (shipping) To change the shipping address, edit the order before it is shipped.

Question: exit
Saved store to faq.json. Bye!
```

## Adding FAQ entries

Add a `(category, text)` tuple to the `faqs` list in `studi_kasus.py`. The embedding vocabulary is built from the documents automatically.

## Embeddings

The script uses `BowEmbeddings`, a simple bag-of-words embedding whose vocabulary is built from the documents, so it runs offline without an API key. It matches words, not meaning.

For real use, replace it with a real embedding model, for example:

```bash
pip install langchain-openai
```

```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()
store = InMemoryVectorStore(embedding=embeddings)
```

`OpenAIEmbeddings` requires the `OPENAI_API_KEY` environment variable.

## Limitations

- Data lives in RAM and is lost when the program stops, unless saved with `dump()`.
- Search compares the query against every document, so it gets slower as data grows.
- Suitable for prototypes, tests and small datasets. For production, use a dedicated vector store such as FAISS, Chroma or pgvector.