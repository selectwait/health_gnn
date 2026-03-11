import os
import json
import logging
import networkx as nx
import torch
import torch_geometric.transforms as T
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from sklearn.metrics import roc_auc_score

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

device = torch.device('cpu')

class GraphSAGEEncoder(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GraphSAGEEncoder, self).__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index)
        return x

class LinkPredictor(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels=1):
        super(LinkPredictor, self).__init__()
        self.lin1 = torch.nn.Linear(in_channels * 2, hidden_channels)
        self.lin2 = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, z, edge_label_index):
        z_src = z[edge_label_index[0]]
        z_dst = z[edge_label_index[1]]
        x = torch.cat([z_src, z_dst], dim=-1)
        x = self.lin1(x).relu()
        return self.lin2(x)

class Model(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(Model, self).__init__()
        self.encoder = GraphSAGEEncoder(in_channels, hidden_channels, out_channels)
        self.predictor = LinkPredictor(out_channels, hidden_channels)

    def forward(self, x, edge_index, edge_label_index):
        z = self.encoder(x, edge_index)
        return self.predictor(z, edge_label_index)

def prepare_dataset(filepath: str):
    with open(filepath, 'r') as f:
        data = json.load(f)
        
    G = nx.node_link_graph(data, directed=True)
    
    if len(G.nodes) == 0:
        raise ValueError("Graph contains no nodes.")

    # 1. Map string nodes to integers for edge index mapping
    original_nodes = list(G.nodes())
    mapping = {n: i for i, n in enumerate(original_nodes)}
    G_int = nx.relabel_nodes(G, mapping)
    
    # 2. Extract features tensor x
    x_list = []
    for n in G_int.nodes():
        node_feats = G_int.nodes[n].get('x')
        if not node_feats:
            # Fallback to zeros if missing
            node_feats = [0.0] * 768
        x_list.append(node_feats)
        
    x = torch.tensor(x_list, dtype=torch.float)
    
    # 3. Extract edge_index
    edges = list(G_int.edges())
    if not edges: # Graph has nodes but no edges
        edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    
    data_obj = Data(x=x, edge_index=edge_index)
    
    # 4. Perform Train/Val/Test random link split
    transform = T.RandomLinkSplit(
        num_val=0.1,
        num_test=0.1,
        is_undirected=False,
        add_negative_train_samples=True
    )
    
    train_data, val_data, test_data = transform(data_obj)
    
    # We return the original_nodes mapping array
    # list indices match the integer mapped nodes
    return train_data, val_data, test_data, original_nodes

def train_gnn():
    INPUT_PATH = "data/cleaned_graph.json"
    MODEL_DIR = "models/"
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    if not os.path.exists(INPUT_PATH):
        logger.error(f"File {INPUT_PATH} not found.")
        return
        
    logger.info("Preparing dataset...")
    try:
        train_data, val_data, test_data, mapping = prepare_dataset(INPUT_PATH)
    except Exception as e:
        logger.error(f"Failed to prepare dataset: {e}")
        return
    
    train_data = train_data.to(device)
    val_data = val_data.to(device)
    test_data = test_data.to(device)
    
    in_channels = train_data.x.size(1)
    hidden_channels = 256
    out_channels = 128
    
    model = Model(in_channels, hidden_channels, out_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    criterion = torch.nn.BCEWithLogitsLoss()
    
    logger.info("Starting GNN training...")
    best_val_auc = 0
    epochs = 100
    
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        
        out = model(train_data.x, train_data.edge_index, train_data.edge_label_index).view(-1)
        loss = criterion(out, train_data.edge_label.float())
        loss.backward()
        optimizer.step()
        
        # Eval
        model.eval()
        with torch.no_grad():
            try:
                val_out = model(val_data.x, val_data.edge_index, val_data.edge_label_index).view(-1)
                val_loss = criterion(val_out, val_data.edge_label.float())
                val_probs = torch.sigmoid(val_out).cpu().numpy()
                val_true = val_data.edge_label.cpu().numpy()
                
                # Handling case where there is only one class in validation set (small graphs)
                if len(set(val_true)) > 1:
                    val_auc = roc_auc_score(val_true, val_probs)
                else:
                    val_auc = 0.5
            except Exception as e:
                val_auc = 0.5
                val_loss = 0.0
            
        if epoch % 10 == 0:
            logger.info(f"Epoch {epoch:03d} | Train Loss: {loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}")
            
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "best_model.pt"))
            
    # Always save mapping array
    with open(os.path.join(MODEL_DIR, "node_mapping.json"), 'w') as f:
        json.dump(mapping, f)
        
    logger.info("Training complete. Models exported.")

if __name__ == "__main__":
    train_gnn()
