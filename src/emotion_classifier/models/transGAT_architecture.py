from utils.dataproc import StockemoDataset, GraphSizeSampler, collate_fn
import torch
from transformers import AutoModel
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GATv2Conv, global_add_pool
from torch_geometric.utils import scatter
import torch.nn.functional as F

class EmoWithOpinions(torch.nn.Module):

    """
    sample config:
    config = {
        'model_name': 'FacebookAI/roberta-base',
        'embedder_d': 768,
        'GNN_out_d_h': (256, 3), # for this to work the GNN_ATT_h * GNN_out_d = 768
        'n_class': 12,
        'lr': 5e-5,
        'epochs': 8,
        }
    """
    def __init__(self, configs):
        super(EmoWithOpinions, self).__init__()
        self.model_name = configs['model_name']
        self.d = configs['embedder_d']
        self.gnn_out_d = configs['GNN_out_d_h'][0]
        self.n_heads = configs['GNN_out_d_h'][1]
        self.n_class = configs['n_class']

        self.token_embedder = AutoModel.from_pretrained(self.model_name)
        self.dropout_embed = torch.nn.Dropout(p=0.1)
        self.graph_layer = GATv2Conv(in_channels=self.d, out_channels=self.gnn_out_d, heads=self.n_heads, edge_dim=3)
        
        #simple Fusion
        self.feature_fusion = torch.nn.Linear(self.d*2, self.d)
        self.dense_network = torch.nn.Linear(self.d, self.d)
        self.cls_layer = torch.nn.Linear(self.d, self.n_class)
        self.loss_fn = torch.nn.CrossEntropyLoss()

    @staticmethod
    def pick_up_word_represent(G_batch_list, tokens_batch):
        
        B, _, d = tokens_batch.shape
        assert len(G_batch_list) == B
        dtype = tokens_batch.dtype
        device = tokens_batch.device
        graph_mappings = []
        flat_graphs = []
        for i in range(B):
            pre_graphs = G_batch_list[i]
            sentence_features = tokens_batch[i, : , :]
            # distangling vectors    
            for Gj in pre_graphs:
                graph_mappings.append(i)
                vertex_instances = []
                for vs in Gj['vspans']: #
                    embed_collection = []
                    if len(vs) == 0:
                        embed_collection.append(torch.zeros((1, d), dtype=dtype, device=device))
                    else:
                        for l, r in vs:
                            embed_collection.append(sentence_features[l:r+1, :])
                    vertex_instances.append(torch.concat(embed_collection))
                flat_graphs.append({
                    'V': vertex_instances,
                    'edge_indx': Gj['edge_indx'].to(device),
                    'edge_features': Gj['edge_attr'].to(device)
                })

        return torch.tensor(graph_mappings, device=device), flat_graphs

    @staticmethod
    def graph_with_agg(flat_graphs, agg="mean"):
        graphs = []
        for g in flat_graphs:
            vertices = torch.vstack([v.mean(dim=0) for v in g['V']])
            eidx = g['edge_indx']
            efeat = g['edge_features']
            G = Data(
                x = vertices,
                edge_index=eidx,
                edge_attr=efeat
            )
            graphs.append(G)
        return graphs
    
    def forward(self, input_ids, attention_mask, pre_graphs, labels=None):
        
        encoder_op = self.token_embedder(input_ids=input_ids, 
                                                  attention_mask=attention_mask)
        tok_representations = self.dropout_embed(encoder_op.last_hidden_state)
        
        pooled_embed = (tok_representations * attention_mask.unsqueeze(dim=-1)).sum(1) / attention_mask.sum(1, keepdim=True)
        graph_maps, flat_graphs = self.pick_up_word_represent(pre_graphs, tok_representations) #graph_maps-> graph-to-sentence map
        
        
        g_list = self.graph_with_agg(flat_graphs)
        batch_G = Batch.from_data_list(g_list).to(input_ids.device)
        
        graph_out = self.graph_layer(batch_G.x, edge_index=batch_G.edge_index, edge_attr=batch_G.edge_attr) # number of nodes, features
        node_pooled = global_add_pool(graph_out, batch_G.batch)
        graph_sent_pooling = scatter(node_pooled, graph_maps, dim=0, reduce="mean")
        
        concat_sent_graph = torch.concat([pooled_embed, graph_sent_pooling], dim=-1)
        concat_sent_graph = F.dropout(concat_sent_graph, p=0.2, training=self.training)
        fused_features = F.gelu(self.feature_fusion(concat_sent_graph))
        residual_connect = pooled_embed + 0.5 * fused_features
        # residual_connect = F.gelu(self.dense_network(pooled_embed))
        # cls_features = self.cls_layer(residual_connect)
        cls_features = self.cls_layer(residual_connect)

        loss = None
        if labels is not None:
            loss = self.loss_fn(cls_features, labels)
        return cls_features, loss