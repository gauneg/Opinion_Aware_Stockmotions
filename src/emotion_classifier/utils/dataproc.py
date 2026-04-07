
from transformers import AutoTokenizer
from torch.utils.data import Dataset, DataLoader, Sampler
import torch
from rich.progress import Progress
from .span_matching import span_to_sentence_fetch

## Making (V, E, Ef), where E, Ef are model ready, v needs encoder/embedded sequences 
class GraphProcessor:    
    def __init__(self):
        self.pol_to_indx = {
            "Negative":0,
            "Neutral": 1,
            "Positive": 2
        }
        self.node_seq = ['hspan', 'sexp', 'tent', 'aterm', 'q']
        self.edge_path = [
            ('hspan', 'sexp'), 
            ('sexp', 'tent'), 
            ('tent', 'aterm'),
            ('sexp', 'q')
        ]
        self.edge_indices = torch.tensor([[0, 1, 1, 2], 
                                          [1, 2, 4, 3]], dtype=torch.long)     

    def pre_graph_proc(self, vdict):
        vertex_spans = []
        h_list = []
        t_list = []
        
        polarity_idx = self.pol_to_indx[vdict['spol']]
        

        for node_name in self.node_seq:
            spans = vdict[node_name]
            vertex_spans.append(spans)
        
        for i, (t, h) in enumerate(self.edge_path):
            head_val = vdict[t]
            
            if len(head_val) > 0:
                h, t = self.edge_indices[:, i]
                h_list.append(h)
                t_list.append(t)

        assert len(h_list)==len(t_list)
        edge_attr = torch.zeros((len(t_list), 3), dtype=torch.float)
        
        if len(t_list) > 0:
            edge_attr[:, polarity_idx] = 1.0
        return {
            'vspans': vertex_spans,
            'edge_indx': torch.tensor([h_list, t_list], dtype=torch.long),
            'edge_attr': edge_attr
        }

class StockemoDataset(Dataset):
    def __init__(self, datalist: list, tokenizer:AutoTokenizer, lab2id:dict, maxlen=128):
        super().__init__()
        self.raw_data = datalist
        self.tokenizer = tokenizer
        self.lab2ids = lab2id
        self.id2labs = {v: k for k, v in lab2id.items()}
        self.proc_data = []
        self.maxlen = maxlen
        self.graph_proc = GraphProcessor()
        self.proc_dataset()
    
    @staticmethod
    def get_word_subword_map(tokenized_seq):
        word_index_seq = tokenized_seq.word_ids()
        start = -1
        start_i = -1
        word_subword_map = []
        for i, indx in enumerate(word_index_seq):
            if indx is None:
                continue
            if start == -1:
                start = indx
                start_i = i
            if indx != start:
                word_subword_map.append([start_i, i-1])
                start = indx
                start_i = i
        return word_subword_map
    
    def proc_dataset(self):
        with Progress() as progress:
            task1 = progress.add_task('Dataloading', total=len(self.raw_data))
            for datapoint in self.raw_data:
                tokenized_seq = self.tokenizer(datapoint['processed'],
                                               max_length=self.maxlen,
                                               padding='max_length',
                                               truncation=True, 
                                               return_tensors="pt")
                emotion_lab = datapoint['emo_label']
                encoded_emo = self.lab2ids[emotion_lab]
                # word_subword_map = self.get_word_subword_map(tokenized_seq)
                pre_graph_text_dict, pre_graph_indx_dict = span_to_sentence_fetch(datapoint['processed'], tokenized_seq, datapoint['pred'])
                pre_graph_dicts = []

                for pre_graph in pre_graph_indx_dict:
                    pre_graph_dicts.append(self.graph_proc.pre_graph_proc(pre_graph))
                
                # if no graph was extracted we pad the results with an empty graph #all nodes are zeros
                if len(pre_graph_dicts)==0:
                    pre_graph_dicts.append({
                        'vspans': [[], [], [], [], []],
                        'edge_indx': torch.empty((2, 0), dtype=torch.long),
                        'edge_attr':torch.empty((0, 3), dtype=torch.float)
                    })

                self.proc_data.append({
                    **tokenized_seq,
                    "raw_text":datapoint['processed'],
                    'emotion_str': emotion_lab,
                    'emotion': encoded_emo,
                    # 'word2subword': word_subword_map,
                    'uocs': datapoint['pred'],
                    'raw_words': datapoint['processed'],
                    'uoc_pregraphs': pre_graph_dicts
                })

                progress.update(task1, advance=1)

    def __len__(self):
        return len(self.proc_data)
    
    def __getitem__(self, index):
        return self.proc_data[index]


class GraphSizeSampler(Sampler):
    def __init__(self, dataset, MaxGraphSize):
        self.dataset = dataset
        self.max_graph = MaxGraphSize
        self.batches = self.create_batches()

    def create_batches(self):
        batches = []
        current_batch = []
        counter = 0
        for i, item in enumerate(self.dataset):
            # print(item)
            if counter + len(item['uoc_pregraphs']) > self.max_graph:
                batches.append(current_batch)
                current_batch = []
                current_batch.append(i)
                counter = len(item['uoc_pregraphs'])
            else:
                current_batch.append(i)
                counter += len(item['uoc_pregraphs'])

        if current_batch:
            batches.append(current_batch)
        return batches

    def __iter__(self):
        for batch in self.batches:
            yield batch

    def __len__(self):
        return len(self.batches)

## Use -> GraphSizeSampler()

def collate_fn(batch):
    input_ids = []
    attn_masks = []
    emo_strs = []
    emotions = []
    word2subword_indices = []
    uocs = []
    sentences = []
    uoc_pregraphs = []
    for bitems in batch:
        # print(bitems.keys())
        input_ids.append(bitems['input_ids'])
        attn_masks.append(bitems['attention_mask'])
        emo_strs.append(bitems['emotion_str'])
        emotions.append(bitems['emotion'])
        # word2subword_indices.append(bitems['word2subword'])
        uocs.append(bitems['uocs'])
        sentences.append(bitems['raw_words'])
        uoc_pregraphs.append(bitems['uoc_pregraphs'])
    
    return {
        'raw_words': sentences,
        'raw_emotions': emo_strs,
        # 'word2subwords': word2subword_indices,
        'emotions': torch.tensor(emotions),
        'input_ids': torch.vstack(input_ids),
        'attention_masks': torch.vstack(attn_masks),
        'uocs': uocs,
        'pre_graphs': uoc_pregraphs
    }
