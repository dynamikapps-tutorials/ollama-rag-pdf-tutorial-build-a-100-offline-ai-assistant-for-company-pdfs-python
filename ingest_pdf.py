from pypdf import PdfReader
import sys

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 ingest_pdf.py <pdf>")
        sys.exit(1)
    pdf_path = sys.argv[1]
    reader = PdfReader(pdf_path)
    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        snippet = text.strip().replace("\\n", " ")[:500]
        print(f"--- Page {index} ---")
        print(snippet)
        print({"page": index})

if __name__ == "__main__":
    main()
