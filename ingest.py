from pathlib import Path
from pypdf import PdfReader

PDF_PATH = Path("/home/ndiza/Documents/agent chercheur d'emploi/kodd-rag-code-travail/data/code_travail_2026.pdf")
OUTPUT_PATH = Path("/home/ndiza/Documents/agent chercheur d'emploi/kodd-rag-code-travail/data/code_travail.txt")


def extraire_texte_pdf(pdf_path: Path, output_path: Path) -> None:
    if not pdf_path.exists():
        raise FileNotFoundError(f"Fichier PDF introuvable : {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages_texte = []

    for index, page in enumerate(reader.pages, start=1):
        texte = page.extract_text() or ""
        texte_nettoye = texte.strip()
        if texte_nettoye:
            pages_texte.append(f"--- PAGE {index} ---\n{texte_nettoye}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    contenu_final = "\n\n".join(pages_texte)
    output_path.write_text(contenu_final, encoding="utf-8")

    print(f"Extraction terminée : {len(reader.pages)} pages lues -> {output_path}")


if __name__ == "__main__":
    extraire_texte_pdf(PDF_PATH, OUTPUT_PATH)
