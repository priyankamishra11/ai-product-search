import chromadb
from sentence_transformers import SentenceTransformer
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

CHROMA_DB_PATH = "/Users/priyankam/Documents/AI/product-search/chroma_db"
COLLECTION_NAME = "products"
EMBED_MODEL = "all-MiniLM-L6-v2"
N_RESULTS = 3


class ProductResult(BaseModel):
    product_id: str = Field(description="Product ID of the best match")
    product_name: str = Field(description="Name of the best matching product")
    category: str = Field(description="Category of the product")
    price_inr: int = Field(description="Price in INR")
    reason: str = Field(description="Why this product best matches the customer query")


def retrieve(query: str, collection, model) -> list[dict]:
    query_vector = model.encode([query])[0]
    results = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=N_RESULTS
    )
    products = []
    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        products.append({
            "id": results["ids"][0][i],
            "name": meta["name"],
            "category": meta["category"],
            "price": meta["price"],
            "description": results["documents"][0][i]
        })
    return products


def build_chain():
    llm = ChatAnthropic(model="claude-haiku-4-5-20251001")
    parser = JsonOutputParser(pydantic_object=ProductResult)

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a product search engine for an Indian e-commerce platform.
A customer has submitted a search query. You will be given the top matching products retrieved from the catalogue.
Pick the BEST match for the customer's query from the provided products only.
Do NOT invent products. Only choose from the list provided.
{format_instructions}"""),
        ("human", """Customer query: {query}

Retrieved products:
{products}

Return the best matching product as JSON.""")
    ]).partial(format_instructions=parser.get_format_instructions())

    return prompt | llm | parser


def search(query: str):
    pass  # kept for backwards compatibility — interactive mode in __main__


if __name__ == "__main__":
    # Load once, reuse across queries
    embed_model = SentenceTransformer(EMBED_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client.get_collection(COLLECTION_NAME)
    chain = build_chain()

    print("=== AI Product Search ===")
    print("Type a query to search. Type 'quit' to exit.\n")

    while True:
        query = input("Search: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue

        retrieved = retrieve(query, collection, embed_model)

        print("\nRetrieved:")
        for p in retrieved:
            print(f"  [{p['id']}] {p['name']} — ₹{p['price']}")

        products_text = "\n".join([
            f"ID: {p['id']} | Name: {p['name']} | Category: {p['category']} | Price: ₹{p['price']} | Description: {p['description']}"
            for p in retrieved
        ])

        result = chain.invoke({"query": query, "products": products_text})

        print(f"\nBest match: {result['product_name']} ({result['category']}) — ₹{result['price_inr']}")
        print(f"Why: {result['reason']}\n")
        print("-" * 50)
