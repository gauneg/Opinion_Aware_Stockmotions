#!/usr/bin/env python
# coding: utf-8

# In[1]:


import sys
sys.path.append('../')


# In[3]:
## these are outside the train for sweeping
from models.transGAT_architecture import EmoWithOpinions
from torch.utils.data import DataLoader
from utils.dataproc import StockemoDataset, GraphSizeSampler, collate_fn
import json
import torch
torch.set_float32_matmul_precision('highest')
from torch.optim import AdamW
from rich.progress import track
from utils.evaluations import evaluate
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
import wandb

with open('../../datasets/generated/dev.json', 'r') as f:
    dev_datalist = json.load(f)

with open('../../datasets/generated/test.json', 'r') as f:
    test_datalist = json.load(f)

with open('../../datasets/generated/train.json', 'r') as f:
    train_datalist = json.load(f)

with open('../../datasets/resources/lab2id.json', 'r') as f:
    lab2id = json.load(f)


# In[4]:

device = torch.device('cpu')
if torch.cuda.is_available():
    device = torch.device('cuda')
if torch.backends.mps.is_available():
    device = torch.device('mps')



# In[8]:

def train():
    
    with wandb.init() as run:
        config = wandb.config
        BS = config.batch_size
        EPOCHS = 50
        LR = config.learning_rate
        FUSE_TYPE = config.fuse_type
        ALPHA_RES = config.alpha_res
        model_name = 'FacebookAI/roberta-base'
        # model_name = "google-bert/bert-base-uncased"
        
        model_config = {
        'model_name': model_name,
        'n_class': 12,
        'GNN_out_d_h': config.GNN_out_d_h,
        'embedder_d' : 768,
        'fuse_type': FUSE_TYPE,
        'alpha_res': ALPHA_RES
        }


        model_gnn = EmoWithOpinions(model_config)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        dev_dataset = StockemoDataset(dev_datalist, tokenizer, lab2id)
        train_dataset = StockemoDataset(train_datalist, tokenizer, lab2id)

        dev_dataloader = DataLoader(dev_dataset, batch_sampler=GraphSizeSampler(dev_dataset, BS), collate_fn=collate_fn)
        train_dataloader = DataLoader(train_dataset, batch_sampler=GraphSizeSampler(train_dataset, BS), collate_fn=collate_fn)


        gpu_keys = ['input_ids', 'attention_masks', 'emotions']
        # optimizer = AdamW(model_gnn.parameters(), lr=LR)

        # optimizer = torch.optim.AdamW([
        #     # 1. The Pre-trained PLM (Very low learning rate)
        #     {'params': model_gnn.token_embedder.parameters(), 'lr': LR},
            
        #     # 2. The freshly initialized GNN and Dense layers (Higher learning rate)
        #     {'params': model_gnn.graph_layer.parameters(), 'lr': 1e-3},
        #     {'params': model_gnn.fusion.parameters(), 'lr': 1e-3},
        #     {'params': model_gnn.dense_network.parameters(), 'lr': 1e-3},
        #     {'params': model_gnn.cls_layer.parameters(), 'lr': 1e-3}
        # ], weight_decay=0.01)

        optimizer = torch.optim.AdamW([
            # 1. The Pre-trained PLM (Very low learning rate)
            {'params': model_gnn.token_embedder.parameters(), 'lr': LR},
            
            # 2. The freshly initialized GNN and Dense layers (Higher learning rate)
            {'params': model_gnn.graph_layer.parameters(), 'lr': 5e-4},
            {'params': model_gnn.fusion.parameters(), 'lr': 5e-4},
            {'params': model_gnn.dense_network.parameters(), 'lr': 5e-4},
            {'params': model_gnn.cls_layer.parameters(), 'lr': 5e-4}
        ], weight_decay=0.01)

        total_steps = len(train_dataloader) * EPOCHS
        warmup_steps = int(total_steps * 0.1) # 10% warmup
        scheduler = get_linear_schedule_with_warmup(
                    optimizer, 
                    num_warmup_steps=warmup_steps, 
                    num_training_steps=total_steps
                )

        model_gnn.to(device)


        # In[ ]:
        max_macro_f1 = -1
        for epoch in range(EPOCHS):
            epoch_loss = 0
            # steps = 0
            model_gnn.train()

            for batch in track(train_dataloader, description="training"):
                # steps += 1
                            # push tensors to the devices
                for key in gpu_keys:
                    batch[key] = batch[key].to(device)
                cls_features, loss = model_gnn(input_ids=batch['input_ids'], 
                                                attention_mask=batch['attention_masks'], 
                                                pre_graphs=batch['pre_graphs'], 
                                                labels=batch['emotions'])

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_gnn.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                epoch_loss += loss.item()

            eval_res = evaluate(model_gnn, dev_dataloader, dev_dataset.lab2ids, type="graph")
            classres = eval_res['cls_report']
            eval_loss = eval_res['loss']
            max_macro_f1 = max(max_macro_f1, classres['macro avg']['f1-score'])
            wandb.log({ 
                    'epoch': epoch,
                    'loss': eval_loss,
                    'acc': classres['accuracy'],
                    'macro_f1': classres['macro avg']['f1-score'],
                    'weight_f1': classres['weighted avg']['f1-score'],
                    'max_macro_f1': max_macro_f1
                    }
            )
        wandb.finish()

