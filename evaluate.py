import time
import pandas as pd
from advancedrag import naive_rag, layout_rag, hybrid_rag
from ragpipeline import generate_answer

def evaluate(question, chunks):
    methods = [
        ("Naive RAG", naive_rag(question)),
        ("Layout RAG", layout_rag(question, chunks)),
        ("Hybrid RAG", hybrid_rag(question, chunks))
    ]

    results = []

    for name, contexts in methods:
        start = time.time()
        answer = generate_answer(question, contexts)
        latency = round(time.time() - start, 2)

        results.append({
            "Pipeline": name,
            "Latency": latency,
            "Answer": answer
        })

    print("\n===== THREE PIPELINE COMPARISON =====")

    for r in results:
        print("\nPipeline:", r["Pipeline"])
        print("Latency:", r["Latency"], "seconds")
        print("Answer:", r["Answer"])

    return pd.DataFrame(results)

