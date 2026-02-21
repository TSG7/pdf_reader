"""
run_pipeline.py
===============
One-click pipeline runner.

Run this ONCE after adding PDFs to data/pdfs/.
It chains all four steps automatically:

  Step 1-2 → pdf_processor.py   (extract + chunk)
  Step 3   → embedder.py        (generate embeddings)
  Step 4   → vector_store.py    (build FAISS index)

After this, start the API:
  uvicorn api.main:app --reload
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from scripts.pdf_processor import process_pdfs
from scripts.embedder import generate_embeddings
from scripts.vector_store import build_faiss_index


def run(
    pdf_folder:  str = "data/pdfs",
    chunks_path: str = "data/chunks.json",
    embed_dir:   str = "embeddings",
    model_name:  str = "all-MiniLM-L6-v2",
    chunk_size:  int = 300,
):
    print("\n" + "=" * 60)
    print("  PROPQUERY — PIPELINE")
    print("=" * 60)
    t_start = time.time()

    # ── Step 1-2: Extract & chunk ──────────────────────────────
    print("\n📄  STEP 1-2 — PDF Extraction & Chunking")
    print("-" * 40)
    chunks = process_pdfs(pdf_folder, chunks_path, chunk_size)
    if not chunks:
        print("\n❌  No chunks created. Add PDFs to data/pdfs/ and retry.")
        return

    # ── Step 3: Embed ──────────────────────────────────────────
    print("\n🤖  STEP 3 — Embedding Generation")
    print("-" * 40)
    embeddings, _ = generate_embeddings(chunks, model_name=model_name, output_dir=embed_dir)

    # ── Step 4: Index ──────────────────────────────────────────
    print("\n🔨  STEP 4 — FAISS Index Build")
    print("-" * 40)
    build_faiss_index(embeddings, index_path=f"{embed_dir}/faiss.index")

    elapsed = round(time.time() - t_start, 1)
    print(f"\n{'=' * 60}")
    print(f"  ✅  Pipeline complete in {elapsed} s")
    print(f"  📦  {len(chunks)} chunks indexed from {pdf_folder}")
    print(f"\n  Next steps:")
    print(f"    uvicorn api.main:app --reload")
    print(f"    → http://localhost:8000       (Web UI)")
    print(f"    → http://localhost:8000/docs  (Swagger)")
    print(f"    python tests/evaluate.py      (Metrics)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run()
