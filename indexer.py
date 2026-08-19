import json
import chromadb
from sentence_transformers import SentenceTransformer

PRODUCTS_PATH = "/Users/priyankam/Documents/AI/product-search/products.json"
CHROMA_DB_PATH = "/Users/priyankam/Documents/AI/product-search/chroma_db"
COLLECTION_NAME = "products"
EMBED_MODEL = "all-MiniLM-L6-v2"


def load_products():
    with open(PRODUCTS_PATH, "r") as f:
        return json.load(f)


def build_index():
    products = load_products()
    print(f"Loaded {len(products)} products")

    model = SentenceTransformer(EMBED_MODEL)

    # Embed name + description together for richer semantic matching
    texts = [f"{p['name']}. {p['description']}" for p in products]
    embeddings = model.encode(texts, show_progress_bar=True)

    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    collection.add(
        ids=[p["id"] for p in products],
        embeddings=embeddings.tolist(),
        documents=texts,
        metadatas=[{
            "name": p["name"],
            "category": p["category"],
            "price": p["price"]
        } for p in products]
    )

    print(f"Indexed {collection.count()} products into ChromaDB")


if __name__ == "__main__":
    build_index()
