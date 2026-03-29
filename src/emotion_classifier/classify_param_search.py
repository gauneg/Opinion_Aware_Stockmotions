#!/usr/bin/env python
# coding: utf-8

from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel, get_linear_schedule_with_warmup
import json
import os
from torch.utils.data import DataLoader
from utils.dataproc import StockemoDataset, collate_fn
from rich.progress import Progress
from utils.evaluations import evaluate

import torch
torch.set_float32_matmul_precision('highest')
# from optimi import StableAdamW
from torch.optim import AdamW
import wandb

from torch import nn
from sklearn.metrics import classification_report


# In[2]:

# model_name = 'answerdotai/ModernBERT-base'
# model_name="microsoft/deberta-v3-base"
# model_name = 'FacebookAI/roberta-base'
model_name = "google-bert/bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=12)


device = torch.device('cpu')
if torch.cuda.is_available():
    device = torch.device('cuda')
if torch.backends.mps.is_available():
    device = torch.device('mps')


# In[3]:


with open('../../datasets/stockemotions/dev.json', 'r') as f:
    dev_datalist = json.load(f)

with open('../../datasets/stockemotions/test.json', 'r') as f:
    test_datalist = json.load(f)

with open('../../datasets/stockemotions/train.json', 'r') as f:
    train_datalist = json.load(f)

with open('../../datasets/resources/lab2id.json', 'r') as f:
    lab2id = json.load(f)

dev_dataset = StockemoDataset(dev_datalist, tokenizer, lab2id)
test_dataset = StockemoDataset(test_datalist, tokenizer, lab2id)
train_dataset = StockemoDataset(train_datalist, tokenizer, lab2id)

# In[ ]:

def train():
    max_macro_f1 = 0
    with wandb.init() as run:
        config = wandb.config
        BS = config.batch_size

        dev_dataloader = DataLoader(dev_dataset, batch_size=BS, collate_fn=collate_fn)
        test_dataloader = DataLoader(test_dataset, batch_size=BS, collate_fn=collate_fn)
        train_dataloader = DataLoader(train_dataset, batch_size=BS, collate_fn=collate_fn)


        gpu_keys = ['input_ids', 'attention_masks', 'emotions']


        # In[5]:
        # preparing optimizers
        model.to(device)
        LR = config.learning_rate
        EPOCHS = config.epochs
        optimizer = AdamW(model.parameters(), lr=LR)

        # loss_fn = nn.CrossEntropyLoss()
        total_steps = len(train_dataloader) * EPOCHS
        warmup_steps = int(total_steps * 0.1) # 10% warmup

        scheduler = get_linear_schedule_with_warmup(
            optimizer, 
            num_warmup_steps=warmup_steps, 
            num_training_steps=total_steps
        )

        for epoch in range(EPOCHS):
            with Progress() as progress:
                epoch_loss = 0
                steps = 0
                train_track = progress.add_task("train", total=len(train_dataloader))
                model.train()
                for batch in train_dataloader:
                    steps += 1
                    # push tensors to the devices
                    for key in gpu_keys:
                        batch[key] = batch[key].to(device)
                    output = model(input_ids=batch['input_ids'], attention_mask=batch['attention_masks'], labels=batch['emotions'])
                    loss = output.loss
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    epoch_loss += loss.item()
                    progress.update(train_track, advance=1)
                # evaluation after each epoch
                eval_res = evaluate(model, dev_dataloader, dev_dataset.lab2ids)
                classres = eval_res['cls_report']
                loss = eval_res['loss']
                max_macro_f1 = max(max_macro_f1, classres['macro avg']['f1-score'])

                wandb.log({
                    'epoch': epoch,
                    'loss': loss,
                    'acc': classres['accuracy'],
                    'macro_f1': classres['macro avg']['f1-score'],
                    'weight_f1': classres['weighted avg']['f1-score'],
                    'max_macro_f1': max_macro_f1
                })

