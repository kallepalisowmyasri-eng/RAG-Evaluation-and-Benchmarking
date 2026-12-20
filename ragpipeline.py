
import os, uuid, pdfplumber
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models

load_dotenv()
key = os.getenv("GROQ_API_KEY")
if not key:
    raise ValueError("GROQ_API_KEY missing in .env")

client = Groq(api_key=key)
embedder = SentenceTransformer("all-MiniLM-L6-v2")
db = QdrantClient(url="http://localhost:6333")
COLLECTION = "rag_evaluation"


def process_pdf(path):
    docs = []
    with pdfplumber.open(str(path)) as pdf:
        for n, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            for table in page.extract_tables():
                if table:
                    text += "\n" + "\n".join(
                        " | ".join(str(x or "") for x in row)
                        for row in table)
            if text.strip():
                docs.append({"text": text, "page": n,
                             "file": os.path.basename(path)})
    return docs


def chunk_text(docs, size=1000, overlap=150):
    if not 0 <= overlap < size:
        raise ValueError("Invalid chunk settings")
    return [{"text": d["text"][i:i+size], "page": d["page"],
             "file": d["file"]}
            for d in docs
            for i in range(0, len(d["text"]), size-overlap)
            if d["text"][i:i+size].strip()]


def store(chunks):
    if db.collection_exists(COLLECTION):
        db.delete_collection(COLLECTION)
    db.create_collection(COLLECTION, vectors_config=
        models.VectorParams(size=384, distance=models.Distance.COSINE))
    points = [models.PointStruct(
        id=str(uuid.uuid4()), vector=embedder.encode(c["text"]).tolist(),
        payload=c) for c in chunks]
    if points:
        db.upsert(COLLECTION, points=points)
    print("Stored", len(points), "chunks")


def retrieve(question, limit=5):
    if not db.collection_exists(COLLECTION):
        raise ValueError("Process PDFs first")
    vector = embedder.encode(question).tolist()
    return db.query_points(COLLECTION, query=vector,
                           limit=limit, with_payload=True).points


def generate_answer(question, results):
    context = "\n\n".join(
        r.payload["text"] if hasattr(r, "payload") else r["text"]
        for r in results)
    if not context.strip():
        return "No relevant information found."

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content":
             "Answer only from context. Do not invent information. "
             "If missing, say not found."},
            {"role": "user", "content":
             f"Context:\n{context}\nQuestion: {question}"}
        ])
    return response.choices[0].message.content


