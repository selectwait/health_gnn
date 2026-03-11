import os
import time
import json
import logging
from google import genai
from google.genai import types
from rich.progress import Progress
from absl import app
from absl import flags

FLAGS = flags.FLAGS
flags.DEFINE_string('input', '/home/jian/workspace/github/epub_reader/go/small_part.md', 'Path to input markdown file.')
flags.DEFINE_string('output', 'data/raw_extraction.jsonl', 'Path to output JSONL file.')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

API_KEY = os.environ.get("GEMINI_API_KEY", "")
client = genai.Client(api_key=API_KEY)

# Use the requested model version
MODEL_NAME = "gemini-3-flash-preview"

def chunk_text(text: str, chunk_size: int = 8000, overlap: int = 150) -> list[str]:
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
    Extract a highly detailed and granular biological/health Knowledge Graph from the following text chunk.
    Do NOT summarize or abstract away specific details. Extract specific foods, specific behaviors, specific chemicals, and specific diseases as individual nodes.
    Output a strictly formatted JSON object containing "nodes" and "edges" arrays.
    Cover almost all the relationships in the text without duplication.
    
    Nodes should have the following properties: "id", "label", "category", "description", "explanation".
    - "explanation" should briefly explain what the node is.
    Edges should have the following properties: "source_id", "target_id", "relation_type", "context_snippet".
    
    Ensure that node "id" values are consistent, lowercase, and hyphenated (e.g. 'vitamin-c', 'cycling', 'blueberries').
    Ensure edge source and target IDs exist in the nodes array.
    If the text contains no biological or health relationships, output empty arrays.
    
    The graph must broadly cover these categories, but nodes should be highly specific instances of them (e.g. "broccoli" instead of just "nutrition"):
        * exercise (e.g. cycling, running, resistance training)
        * nutrition (e.g. specific foods, diets, macronutrients)
        * sleep
        * mental health
        * disease (e.g. specific types, symptoms)
        * treatment
        * prevention
        * medication
        * supplement
        * biomarker (e.g. specific enzymes, hormones)
        * physiology
        * psychology
        * genetics
        * environment
        * lifestyle

    Extract as many valid nodes and edges as possible to create a dense, highly connected graph.

    Text Chunk:
    {chunk}
    """
    
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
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

    chunks = chunk_text(text, chunk_size=8000, overlap=100)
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

def main(argv):
    del argv  # Unused.
    run_extraction(FLAGS.input, FLAGS.output)

if __name__ == "__main__":
    app.run(main)
