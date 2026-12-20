
from pathlib import Path
from ragpipeline import process_pdf, chunk_text, store
from evaluate import evaluate

files = list(Path("documents").glob("*.pdf"))

if not files:
    print("No PDF files found!")
    exit()

docs = []
for file in files:
    print("Processing:", file.name)
    docs.extend(process_pdf(file))

chunks = chunk_text(docs)
store(chunks)

print("\nPDF processing completed!")
print("Total PDFs:", len(files))
print("Total chunks:", len(chunks))

while True:
    question = input("\nEnter your question (or exit): ")

    if question.lower() == "exit":
        break

    evaluate(question, chunks)

