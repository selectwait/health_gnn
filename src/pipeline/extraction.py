import os
import time
import json
import logging
import google.generativeai as genai
from rich.progress import Progress

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

API_KEY = os.environ.get("GEMINI_API_KEY", "")
genai.configure(api_key=API_KEY)

# Use the requested model version
MODEL_NAME = "gemini-3.1-flash-lite-preview"

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Break text into overlapping chunks by words to preserve semantic meaning."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start += (chunk_size - overlap)
    return chunks

def extract_graph_from_chunk(chunk: str, max_retries=5) -> dict:
    prompt = f"""
    Extract a biological/health Knowledge Graph from the following text chunk.
    Output a strictly formatted JSON object containing "nodes" and "edges" arrays.
    
    Nodes should have the following properties: "id", "label", "category", "description".
    Edges should have the following properties: "source_id", "target_id", "relation_type", "context_snippet".
    
    Ensure that node "id" values are consistent, lowercase, and hyphenated (e.g. 'vitamin-c').
    Ensure edge source and target IDs exist in the nodes array.
    If the text contains no biological or health relationships, output empty arrays.

    Text Chunk:
    {chunk}
    """
    
    model = genai.GenerativeModel(MODEL_NAME)
    
    for attempt in range(max_retries):
        try:
            response = model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    response_mime_type="application/json",
                    temperature=0.1
                )
            )
            data = json.loads(response.text)
            return data
        except Exception as e:
            logger.warning(f"Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                sleep_time = max(5, 2 ** attempt * 5)
                logger.info(f"Retrying in {sleep_time} seconds...")
                time.sleep(sleep_time)
            else:
                logger.error(f"Failed to extract after {max_retries} attempts.")
                return {"nodes": [], "edges": []}
                
    return {"nodes": [], "edges": []}

def run_extraction(input_file: str, output_file: str):
    logger.info(f"Reading input file: {input_file}")
    
    if not os.path.exists(input_file):
        logger.error(f"Input file not found: {input_file}")
        return

    with open(input_file, 'r', encoding='utf-8') as f:
        text = f.read()

    chunks = chunk_text(text, chunk_size=800, overlap=100)
    logger.info(f"Split input text into {len(chunks)} chunks.")
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    extracted_total = 0
    with Progress() as progress:
        task = progress.add_task("[cyan]Extracting Knowledge Graph...", total=len(chunks))
        
        # We append directly to the JSONL format
        with open(output_file, 'w', encoding='utf-8') as out_f:
            for i, chunk in enumerate(chunks):
                if i > 0:
                    time.sleep(5) # rate limit prevention (5s between calls)
                
                result = extract_graph_from_chunk(chunk)
                
                if result.get("nodes") or result.get("edges"):
                    out_f.write(json.dumps(result) + "\n")
                    out_f.flush()
                
                progress.update(task, advance=1)
                extracted_total += 1
                
    logger.info(f"Extraction completed. {extracted_total} chunks proccessed.")

if __name__ == "__main__":
    INPUT_PATH = "/home/jian/workspace/github/epub_reader/python/output.md"
    OUTPUT_PATH = "data/raw_extraction.jsonl"
    
    run_extraction(INPUT_PATH, OUTPUT_PATH)
