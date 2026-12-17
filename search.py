from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "code_travail"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K = 4

_MODELE_CACHE: SentenceTransformer | None = None
_COLLECTION_CACHE = None


def _get_modele() -> SentenceTransformer:
    global _MODELE_CACHE
    if _MODELE_CACHE is None:
        _MODELE_CACHE = SentenceTransformer(EMBEDDING_MODEL)
    return _MODELE_CACHE


def _get_collection():
    global _COLLECTION_CACHE
    if _COLLECTION_CACHE is None:
        if not CHROMA_DIR.exists():
            raise FileNotFoundError(
                f"Base vectorielle introuvable : {CHROMA_DIR}. Lancez d'abord index.py."
            )
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _COLLECTION_CACHE = client.get_collection(name=COLLECTION_NAME)
    return _COLLECTION_CACHE


def search(question: str, k: int = TOP_K) -> list[dict]:
    if not question or not question.strip():
        raise ValueError("La question ne peut pas être vide.")

    modele = _get_modele()
    collection = _get_collection()

    vecteur_question = modele.encode(
        [question.strip()],
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()

    resultats = collection.query(
        query_embeddings=vecteur_question,
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    articles_trouves = []
    ids = resultats.get("ids", [[]])[0]
    documents = resultats.get("documents", [[]])[0]
    metadatas = resultats.get("metadatas", [[]])[0]
    distances = resultats.get("distances", [[]])[0]

    for rank, (doc_id, doc, meta, dist) in enumerate(
        zip(ids, documents, metadatas, distances), start=1
    ):
        similarite = round(1.0 - float(dist), 4)
        articles_trouves.append(
            {
                "rang": rank,
                "id": doc_id,
                "numero_article": (meta or {}).get("numero_article", ""),
                "titre": (meta or {}).get("titre", ""),
                "distance": round(float(dist), 4),
                "similarite": similarite,
                "texte": doc or "",
            }
        )

    return articles_trouves


def tester_sur_5_questions() -> None:
    questions_test = [
        "Quelles sont les règles sur le contrat à durée déterminée (CDD) ?",
        "Quelle est la durée légale du travail et le paiement des heures supplémentaires ?",
        "Quelles sont les conditions de rupture du contrat et le préavis de licenciement ?",
        "Quels sont les droits au congé annuel payé et au congé maternité ?",
        "Comment fonctionne le salaire minimum (SMIG) et le paiement des salaires ?",
    ]

    for index, question in enumerate(questions_test, start=1):
        print("=" * 75)
        print(f"QUESTION {index} : {question}")
        print("=" * 75)

        resultats = search(question, k=TOP_K)
        for item in resultats:
            titre_aff = f" - {item['titre']}" if item["titre"] else ""
            extrait = " ".join(item["texte"].split())[:220]
            print(
                f"  [{item['rang']}] Article {item['numero_article']}{titre_aff} "
                f"(similarité: {item['similarite']})"
            )
            print(f"      Extrait : {extrait}...")
        print()


if __name__ == "__main__":
    tester_sur_5_questions()
