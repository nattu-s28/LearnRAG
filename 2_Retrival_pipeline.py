from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

persistent_directory = "db/chroma_db"

# Load embeddings and vector store
embedding_model = HuggingFaceEmbeddings(
    model_name="Qwen/Qwen3-Embedding-0.6B",
    model_kwargs={"device": "cuda"},
    encode_kwargs={
        "normalize_embeddings": True,
        "batch_size": 4
    },
    query_encode_kwargs={
        "prompt": "Instruct: Given a question, retrieve relevant passages that answer the question.\nQuery: ",
        "normalize_embeddings": True
    }
)

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

# Search for relevant documents
query = "Why is having enough money an important lesson in personal finance?"

retriever = db.as_retriever(search_kwargs={"k": 5})

# retriever = db.as_retriever(
#     search_type="similarity_score_threshold",
#     search_kwargs={
#         "k": 5,
#         "score_threshold": 0.3
#     }
# )

relevant_docs = retriever.invoke(query)

print(f"User Query: {query}")

# Display results
print("--- Context ---")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")


# Synthetic Questions:

# 1. "What is the main message of The Psychology of Money?"
# 2. "Why does Morgan Housel explain that financial success depends more on behavior than knowledge?"
# 3. "What does the author mean by the role of luck and risk in financial success?"
# 4. "Why is saving money important according to the author?"
# 5. "What is the importance of compounding in building wealth?"
# 6. "Why does the author say that getting wealthy and staying wealthy are two different skills?"
# 7. "What does the concept of financial freedom mean in the book?"
# 8. "Why is having enough money an important lesson in personal finance?"
