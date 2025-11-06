import hashlib
from typing import List
from pypdf import PdfReader
from langchain_core.documents import Document

def pdfs_to_documents(file_bytes_list) -> List[Document]:
    """Convert a list of uploaded PDF files (bytes) to LangChain Documents."""
    docs = []
    for file in file_bytes_list:
        reader = PdfReader(file)
        md5 = hashlib.md5()
        file.seek(0)
        md5.update(file.read())
        digest = md5.hexdigest()
        file.seek(0)

        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            metadata = {
                "source": getattr(file, "name", "uploaded.pdf"),
                "page": i + 1,
                "file_hash": digest,
            }
            if text.strip():
                docs.append(Document(page_content=text, metadata=metadata))
    return docs

def make_session_key_from_hashes(docs: List[Document]) -> str:
    """Create a simple key to detect content changes in the uploaded PDFs."""
    uniq = sorted({d.metadata.get("file_hash", "") for d in docs})
    joined = "|".join(uniq)
    return hashlib.sha256(joined.encode()).hexdigest()
