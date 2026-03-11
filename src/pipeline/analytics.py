import os
import json
import logging
import torch
import networkx as nx
from rich.console import Console
from rich.table import Table

from src.model.gnn import Model, prepare_dataset, device

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_analytics():
    GRAPH_PATH = "data/cleaned_graph.json"
    MODEL_PATH = "models/best_model.pt"
    
    if not os.path.exists(MODEL_PATH):
        logger.error("Model not found. Run training first.")
        return
        
    logger.info("Loading graph and preparing dataset...")
    train_data, _, _, original_nodes = prepare_dataset(GRAPH_PATH)
    
    with open(GRAPH_PATH, 'r') as f:
        data = json.load(f)
    G = nx.node_link_graph(data, directed=True)
    
    in_channels = train_data.x.size(1)
    hidden_channels = 256
    out_channels = 128
    
    model = Model(in_channels, hidden_channels, out_channels).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()
    
    logger.info("Generating structural node embeddings...")
    x = train_data.x.to(device)
    edge_index = train_data.edge_index.to(device)
    
    with torch.no_grad():
        z = model.encoder(x, edge_index)
        
    # Export final trained structural embeddings
    torch.save(z, "models/node_embeddings.pt")
    logger.info("Exported node_embeddings.pt")
        
    logger.info("Scoring unconnected node pairs...")
    
    num_nodes = len(original_nodes)
    predictions = []
    existing_edges = set(G.edges())
    
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i == j:
                continue
            
            src_str = original_nodes[i]
            dst_str = original_nodes[j]
            
            if (src_str, dst_str) in existing_edges:
                continue
                
            edge_label_index = torch.tensor([[i], [j]], dtype=torch.long).to(device)
            
            with torch.no_grad():
                out = model.predictor(z, edge_label_index).view(-1)
                prob = torch.sigmoid(out).item()
                
            predictions.append({
                "source": src_str,
                "target": dst_str,
                "source_label": G.nodes[src_str].get('label', src_str),
                "target_label": G.nodes[dst_str].get('label', dst_str),
                "probability": prob
            })
            
    predictions.sort(key=lambda x: x["probability"], reverse=True)
    
    console = Console()
    table = Table(title="Top Discovered Biological Linked Pathways")
    
    table.add_column("Rank", justify="right", style="cyan", no_wrap=True)
    table.add_column("Source Node", style="magenta")
    table.add_column("Target Node", style="green")
    table.add_column("Probability", justify="right", style="yellow")
    
    top_n = min(15, len(predictions))
    for idx in range(top_n):
        p = predictions[idx]
        table.add_row(
            str(idx + 1),
            f"{p['source_label']}\n({p['source']})",
            f"{p['target_label']}\n({p['target']})",
            f"{p['probability']:.4f}"
        )
        
    console.print()
    console.print(table)
    
if __name__ == "__main__":
    run_analytics()
