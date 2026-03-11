import os
import json
import logging
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_raw_data(filepath: str):
    nodes = {}
    edges = []
    
    with open(filepath, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            for n in data.get("nodes", []):
                nodes[n["id"]] = n
            for e in data.get("edges", []):
                edges.append(e)
                
    return list(nodes.values()), edges

def resolve_entities(nodes: list[dict], threshold=0.92):
    if not nodes:
        return [], {}
        
    model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    labels = [n['label'] if 'label' in n else n['id'] for n in nodes]
    ids = [n['id'] for n in nodes]
    
    logger.info("Computing embeddings for entity resolution...")
    embeddings = model.encode(labels)
    
    logger.info("Computing similarity matrix...")
    sim_matrix = cosine_similarity(embeddings)
    
    G = nx.Graph()
    G.add_nodes_from(ids)
    
    for i in range(len(ids)):
        for j in range(i+1, len(ids)):
            if sim_matrix[i, j] > threshold:
                G.add_edge(ids[i], ids[j])
                
    components = list(nx.connected_components(G))
    id_mapping = {}
    unified_nodes = []
    
    logger.info(f"Collapsed {len(nodes)} raw nodes into {len(components)} canonical nodes.")
    
    for comp in components:
        comp = list(comp)
        comp.sort(key=len)
        canonical_id = comp[0]
        
        for old_id in comp:
            id_mapping[old_id] = canonical_id
            
        comp_nodes = [n for n in nodes if n['id'] in comp]
        descriptions = [n.get('description', '') for n in comp_nodes if n.get('description')]
        explanations = [n.get('explanation', '') for n in comp_nodes if n.get('explanation')]
        
        master_node = {
            "id": canonical_id,
            "label": comp_nodes[0].get('label', canonical_id),
            "category": comp_nodes[0].get('category', 'Unknown'),
            "description": " | ".join(set(descriptions)),
            "explanation": " | ".join(set(explanations))
        }
        unified_nodes.append(master_node)
        
    return unified_nodes, id_mapping

def build_and_clean_graph(unified_nodes, edges, id_mapping):
    G = nx.DiGraph()
    
    for n in unified_nodes:
        # filter out 'id' from attributes since n_id is the key
        attrs = {k: v for k, v in n.items() if k != 'id'}
        G.add_node(n["id"], **attrs)
        
    for e in edges:
        s = id_mapping.get(e["source_id"], e["source_id"])
        t = id_mapping.get(e["target_id"], e["target_id"])
        
        if s in G and t in G:
            if G.has_edge(s, t):
                curr_context = G[s][t].get('context', '')
                new_context = e.get('context_snippet', '')
                if new_context and new_context not in curr_context:
                    G[s][t]['context'] = curr_context + " | " + new_context
            else:
                G.add_edge(s, t, 
                           relation=e.get("relation_type", "related_to"), 
                           context=e.get("context_snippet", ""))
                           
    isolates = list(nx.isolates(G))
    G.remove_nodes_from(isolates)
    logger.info(f"Removed {len(isolates)} isolated nodes. Graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
    
    return G

def generate_base_features(G):
    # Target dim: 768
    logger.info("Generating base features vectors (768-dim)...")
    model = SentenceTransformer('sentence-transformers/all-mpnet-base-v2', device='cpu')
    
    descriptions = []
    node_order = list(G.nodes())
    
    for n_id in node_order:
        desc = G.nodes[n_id].get('description', '')
        descriptions.append(desc if desc else n_id)
        
    features = model.encode(descriptions)
    
    for i, n_id in enumerate(node_order):
        G.nodes[n_id]['x'] = features[i].tolist()
        
    return G, features

def run_resolution():
    INPUT_PATH = "data/raw_extraction.jsonl"
    OUTPUT_PATH = "data/cleaned_graph.json"
    
    if not os.path.exists(INPUT_PATH):
        logger.error("No extraction data found.")
        return
        
    raw_nodes, raw_edges = load_raw_data(INPUT_PATH)
    logger.info(f"Loaded {len(raw_nodes)} nodes and {len(raw_edges)} edges.")
    
    # We must have at least some nodes to process
    if not raw_nodes:
        logger.warning("No nodes extracted from text. Exiting resolution phase early.")
        return
        
    unified_nodes, mapping = resolve_entities(raw_nodes, threshold=0.92)
    G = build_and_clean_graph(unified_nodes, raw_edges, mapping)
    
    if len(G.nodes) == 0:
        logger.warning("Graph resulted in 0 nodes. Exiting.")
        return

    _, features = generate_base_features(G)
    
    data = nx.node_link_data(G)
    with open(OUTPUT_PATH, 'w') as f:
        json.dump(data, f)
        
    logger.info(f"Saved cleaned feature-rich graph to {OUTPUT_PATH}.")

if __name__ == "__main__":
    run_resolution()
