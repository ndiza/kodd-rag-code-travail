import json
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

ARTICLES_PATH = Path("data/articles_code_travail.json")
CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "code_travail"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BATCH_SIZE = 64


def construire_texte_a_indexer(article: dict) -> str:
    numero = article.get("numero_article") or "Inconnu"
    titre = article.get("titre") or ""
    texte = article.get("texte") or ""

    if titre:
        return f"Article {numero} - {titre}\n{texte}".strip()
    return f"Article {numero}\n{texte}".strip()


def indexer_articles(
    articles_path: Path = ARTICLES_PATH,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL,
    batch_size: int = BATCH_SIZE,
) -> None:
    if not articles_path.exists():
        raise FileNotFoundError(f"Fichier JSON introuvable : {articles_path}")

    articles = json.loads(articles_path.read_text(encoding="utf-8"))
    articles_valides = [a for a in articles if (a.get("texte") or "").strip()]

    if not articles_valides:
        raise ValueError("Aucun article avec du texte valide trouvé dans le JSON.")

    print(f"Chargement du modèle d'embeddings : {model_name}...")
    modele = SentenceTransformer(model_name)

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))

    # Recrée proprement la collection si on relance l'indexation
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    total = len(articles_valides)
    for debut in range(0, total, batch_size):
        lot = articles_valides[debut : debut + batch_size]

        ids = [f"article_{a.get('id', debut + idx + 1)}" for idx, a in enumerate(lot)]
        documents = [construire_texte_a_indexer(a) for a in lot]
        metadatas = [
            {
                "id": int(a.get("id", debut + idx + 1)),
                "numero_article": str(a.get("numero_article") or ""),
                "titre": str(a.get("titre") or ""),
            }
            for idx, a in enumerate(lot)
        ]

        embeddings = modele.encode(
            documents,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).tolist()

        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        print(f"Indexé : {min(debut + batch_size, total)} / {total} articles")

    print(
        f"Indexation terminée : {collection.count()} vecteurs stockés dans "
        f"'{chroma_dir}' (collection '{collection_name}')."
    )


if __name__ == "__main__":
    indexer_articles()
