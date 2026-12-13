import os
import sys
import logfire
import uuid
import json

from qdrant_client import QdrantClient
from qdrant_client.http import models

from App.config import settings
from App.Services.Retrieval.embeddings import embed_texts, _get_embedding_dim
from App.Ingestion.Loaders.pdf import parse_pdf
from App.Ingestion.Loaders.text import parse_text
from App.Ingestion.Loaders.office import parse_office
from App.Ingestion.Loaders.html import parse_html
from App.Ingestion.Chunking.splitter import chunk_text

logfire.configure(service_name="enterprise-ingestion-service")

PROCESSED_DATA_DIR = "processed_data"

# Initialise Qdrant client
qdrant_client = QdrantClient(
    url = settings.QDRANT_URL,
    api_key = settings.QDRANT_API_KEY,
)

def save_processed_locally(data: dict, source_type: str, filename: str) -> str:
    """
    Saved parsed chunk metadata as JSON in processed_data/<source_type>/
    """
    folder = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, f"{filename}.json")
    with open(dest, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return dest

def process_file(file_path: str, filename: str, source_type: str) -> str:
    """
    Parse -> chunk -> save locally -> embed -> index in Qdrant
    """
    with logfire.span("Processing File", file = filename, source = source_type):
        try:
            # 1. Extract text based on file extension
            ext = filename.lower().rsplit(".", 1)[-1]
            if ext == "pdf":
                full_text = parse_pdf(file_path)
            elif ext in ("html", "htm"):
                full_text = parse_html(file_path)
            elif ext == "txt":
                full_text = parse_text(file_path)
            elif ext in ("docx", "pptx"):
                full_text = parse_office(file_path)
            else: 
                logfire.warning(f"Skipping unsupported file type: {filename}")
                return 

            if not full_text.strip():
                logfire.warning(f"No Text extracted from {filename} - skipping")
                return

            # 2. Chunk text
            chunks = chunk_text(full_text)
            if not chunks:
                return

            # 3. Save processed metadata locally
            processed_data = {
                "filename": filename,
                "source_type": source_type,
                "chunks": chunks,
            }
            local_path = save_processed_locally(processed_data, source_type, filename)
            logfire.info(f"Saved processed data → {local_path}")

            # 4. Embed and index in Qdrant
            with logfire.span("Vectorizing & Indexing"):
                embeddings = embed_texts(chunks)
                points = [
                    models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector=vector,
                        payload={
                            "text": chunk,
                            "source": filename,
                            "source_type": source_type,
                        },
                    )
                    for chunk, vector in zip(chunks, embeddings)
                ]

                qdrant_client.upsert(
                    collection_name=settings.QDRANT_COLLECTION,
                    points=points,
                )
                logfire.info(f"Indexed {len(points)} points to Qdrant from {filename}.")

        except Exception as e:
                logfire.error(f"Failed to process {filename}: {e}")

    
def process_directory(dir_path: str, source_type: str): 
    """
    Process every file in the directory
    """
    pass

def run_universal_ingestion(base_dir: str, explicit_source_type: str | None = None, wipe: bool = False):
    """
    Scan base_dir, map sub-folders to source-types, and ingest all documents,
    Pass --wipe to drop and recreate the Qdrant collection before ingestion.
    """
    pass