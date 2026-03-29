
from transformers import AutoTokenizer
from torch.utils.data import Dataset, DataLoader
import torch
from rich.progress import Progress

class StockemoDataset(Dataset):
    def __init__(self, datalist: list, tokenizer:AutoTokenizer, lab2id:dict, maxlen=128):
        super().__init__()
        self.raw_data = datalist
        self.tokenizer = tokenizer
        self.lab2ids = lab2id
        self.id2labs = {v: k for k, v in lab2id.items()}
        self.proc_data = []
        self.maxlen = maxlen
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
                word_subword_map = self.get_word_subword_map(tokenized_seq)
                self.proc_data.append({
                    **tokenized_seq,
                    "raw_text":datapoint['processed'],
                    'emotion_str': emotion_lab,
                    'emotion': encoded_emo,
                    'word2subword': word_subword_map
                })
                progress.update(task1, advance=1)

    def __len__(self):
        return len(self.proc_data)
    
    def __getitem__(self, index):
        return self.proc_data[index]


def collate_fn(batch):
    
    input_ids = []
    attn_masks = []
    emo_strs = []
    emotions = []
    word2subword_indices = []
    raw_texts = []


    for bitems in batch:
        # print(bitems.keys())
        input_ids.append(bitems['input_ids'])
        attn_masks.append(bitems['attention_mask'])
        emo_strs.append(bitems['emotion_str'])
        emotions.append(bitems['emotion'])
        word2subword_indices.append(bitems['word2subword'])
        raw_texts.append(bitems['raw_text'])
    
    return {
        'raw_emotions': emo_strs,
        'word2subwords': word2subword_indices,
        'emotions': torch.tensor(emotions),
        'input_ids': torch.vstack(input_ids),
        'attention_masks': torch.vstack(attn_masks),
        'raw_texts': raw_texts
    }
