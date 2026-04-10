from utils.dataproc import StockemoDataset, GraphSizeSampler, collate_fn
import torch
from transformers import AutoModel
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GATv2Conv, global_add_pool
from torch_geometric.utils import scatter
import torch.nn.functional as F



class GatedFusion(torch.nn.Module):
    def __init__(self, d):
        super(GatedFusion, self).__init__()
        self.gate = torch.nn.Linear(2*d, d)
    def forward(self, x, y):
        z = torch.cat([x, y], dim=-1)
        g = F.sigmoid(self.gate(z))
        return g * x + (1-g) * y

class BiggerGatedFusion(torch.nn.Module):
    def __init__(self, d):
        super(BiggerGatedFusion, self).__init__()
        self.gate = torch.nn.Sequential(
                        torch.nn.Linear(2*d, d),
                        torch.nn.ReLU(),
                        torch.nn.Linear(d, d)
                    )
        self.out = torch.nn.Linear(d, d)
    
    def forward(self, x, y):
        z = torch.cat([x, y], dim=-1)
        g = F.sigmoid(self.gate(z))
        return self.out(g * x + (1-g) * y)


class CrossAttention(torch.nn.Module):
    def __init__(self, d):
        # this assumes equality of embeddings
        super(CrossAttention, self).__init__()
    def forward(self, x, y): #K=textSeq, Q= gSeq
        K = x
        Q = y
        V = x
        attn = torch.softmax(Q @ K.transpose(-2, -1)  / (x.size(-1) ** 0.5), dim=-1)
        out = attn @ V
        return out

class CrossAttentionProj(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj_k = torch.nn.Linear(d, d)
        self.proj_q = torch.nn.Linear(d, d)
        self.proj_v = torch.nn.Linear(d, d)
        self.out_proj = torch.nn.Linear(d, d)

    def forward(self, x, y):  # y attends to x
        K = self.proj_k(x)     # source
        Q = self.proj_q(y)     # target
        V = self.proj_v(x)     # source

        attn = torch.softmax(Q @ K.transpose(-2, -1) / (Q.size(-1) ** 0.5), dim=-1)
        out = attn @ V
        return self.out_proj(out)

class ConcatFusion(torch.nn.Module):
    def __init__(self, d):
        super(ConcatFusion, self).__init__()
        self.fusion = torch.nn.Linear(2*d, d)
    def forward(self, x, y):
        concat_sent_graph = torch.concat([x, y], dim=-1)
        concat_sent_graph = F.dropout(concat_sent_graph, p=0.075, training=self.training)
        fused_features = F.gelu(self.fusion(concat_sent_graph))
        return fused_features
    

class AttnWGateFusion(torch.nn.Module):
    #for Bert - 
    def __init__(self, d):
        super(AttnWGateFusion, self).__init__()
        self.attn = CrossAttention(d)
        self.fuse_gate = GatedFusion(d)
    
    def forward(self, pool_x, graph_x):
        attn_output = self.attn(pool_x, graph_x)
        fused_output = self.fuse_gate(pool_x, attn_output)
        return fused_output

choices = {
    'gated': GatedFusion,
    'attn': CrossAttention,
    'cat': ConcatFusion,
    'attn_w_gate': AttnWGateFusion,
    'proj_attn': CrossAttentionProj,
    'big_gated': BiggerGatedFusion
}

def get_fusion_layer(choice):
    return choices[choice]
        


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
        'fuse_type': ['cat', 'attn', 'gated']
        }
    """
    def __init__(self, configs):
        super(EmoWithOpinions, self).__init__()
        self.model_name = configs['model_name']
        self.d = configs['embedder_d']
        self.gnn_out_d = configs['GNN_out_d_h'][0]
        self.n_heads = configs['GNN_out_d_h'][1]
        self.n_class = configs['n_class']
        self.alpha_res = configs['alpha_res']
        self.config_fuse_type = configs['fuse_type']

        self.token_embedder = AutoModel.from_pretrained(self.model_name)
        self.dropout_embed = torch.nn.Dropout(p=0.1)
        self.graph_layer = GATv2Conv(in_channels=self.d, out_channels=self.gnn_out_d, heads=self.n_heads, edge_dim=3)
        
        #simple Fusion
        # self.feature_fusion = torch.nn.Linear(self.d * 2, self.d)
        self.fusion = get_fusion_layer(self.config_fuse_type)(self.d)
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
        
        # concat_sent_graph = torch.concat([pooled_embed, graph_sent_pooling], dim=-1)
        # concat_sent_graph = F.dropout(concat_sent_graph, p=0.075, training=self.training)
        # fused_features = F.gelu(self.feature_fusion(concat_sent_graph))
        fused_features = self.fusion(pooled_embed, graph_sent_pooling)
        if self.config_fuse_type=='attn_w_gate':
            residual_connect = fused_features
        else:
            residual_connect = pooled_embed + self.alpha_res * fused_features
        cls_features = self.cls_layer(residual_connect)

        loss = None
        if labels is not None:
            loss = self.loss_fn(cls_features, labels)
        return cls_features, loss
    


        """Final Parameters:
        Attn Fusion:
            attention-type: proj_attn, GAT-Heads: (4), GAT-d: (192), BS: 64, Rec-factor: 0.75, LR: 1.882e-5
            attention-type: proj_attn, GAT-Heads: (3), GAT-d: (256), BS: 32, Rec-factor: 0.75, LR: 0.000005223730072409                    
            attention-type: attn, GAT-Heads: (4), GAT-d: (192), BS: 32/16, Rec-factor: 1, LR: 0.0000073918931354345/ 0.00000970137868704232                                        
        
        Gated Fusion:(it also needs 2 variants)
            GAT-Heads: (3), GAT-d: (256), BS: 32, Rec-factor: 1, LR: 0.00000312233861859199          
        """