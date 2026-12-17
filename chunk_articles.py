import json
import re
from pathlib import Path

INPUT_PATH = Path("/home/ndiza/Documents/agent chercheur d'emploi/kodd-rag-code-travail/data/code_travail.txt")
OUTPUT_PATH = Path("/home/ndiza/Documents/agent chercheur d'emploi/kodd-rag-code-travail/data/articles_code_travail.json")

ARTICLE_PATTERN = re.compile(
    r"(?m)^[ \t]*Article\s+(?P<numero>[LDR]?\d+(?:\s*(?:bis|ter|quater|quinquies|sexies|septies|-[A-Za-z0-9]+))?)\b(?P<reste>[^\n]*)$"
)


def extraire_titre_et_corps(reste_ligne: str, corps_brut: str) -> tuple[str | None, str]:
    reste_nettoye = reste_ligne.strip(" \t:-–—")
    lignes = [ligne.strip() for ligne in corps_brut.strip().splitlines() if ligne.strip()]

    if reste_nettoye:
        titre = reste_nettoye
        texte = "\n".join(lignes).strip()
        return titre, texte

    if lignes and len(lignes[0]) <= 140 and not lignes[0].endswith((".", ";", ":")):
        titre = lignes[0]
        texte = "\n".join(lignes[1:]).strip()
        return titre, texte

    return None, "\n".join(lignes).strip()


def decouper_par_article(input_path: Path, output_path: Path) -> list[dict]:
    if not input_path.exists():
        raise FileNotFoundError(f"Fichier texte introuvable : {input_path}")

    texte_complet = input_path.read_text(encoding="utf-8")
    texte_sans_marqueurs_page = re.sub(r"(?m)^---\s*PAGE\s+\d+\s*---\s*$", "", texte_complet)

    matches = list(ARTICLE_PATTERN.finditer(texte_sans_marqueurs_page))
    articles = []

    for index, match in enumerate(matches):
        debut_corps = match.end()
        fin_corps = matches[index + 1].start() if index + 1 < len(matches) else len(texte_sans_marqueurs_page)

        numero = re.sub(r"\s+", " ", match.group("numero").strip())
        reste_ligne = match.group("reste") or ""
        corps_brut = texte_sans_marqueurs_page[debut_corps:fin_corps]

        titre, texte = extraire_titre_et_corps(reste_ligne, corps_brut)

        articles.append(
            {
                "id": index + 1,
                "numero_article": numero,
                "titre": titre,
                "texte": texte,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(articles, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Découpage terminé : {len(articles)} articles extraits -> {output_path}")
    return articles


if __name__ == "__main__":
    decouper_par_article(INPUT_PATH, OUTPUT_PATH)
