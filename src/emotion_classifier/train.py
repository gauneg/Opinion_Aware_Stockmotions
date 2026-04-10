from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel, get_linear_schedule_with_warmup
import json
import os
from torch.utils.data import DataLoader
from utils.dataproc import StockemoDataset, collate_fn, GraphSizeSampler
from rich.progress import Progress
#  evaluate_base as evaluate
from utils.evaluations import evaluate

import torch
torch.set_float32_matmul_precision('highest')
# from optimi import StableAdamW
from torch.optim import AdamW
import wandb
from models.transGAT_architecture import EmoWithOpinions

from torch import nn
from sklearn.metrics import classification_report


# In[2]:

BS = 8#64 # 8
LR = 0.000011008089888015571#0.00001939958779817519#0.00003900919522860286#0.00000368715526086347
EPOCHS = 84
# MODEL_NAME = 'FacebookAI/roberta-base'
MODEL_NAME = "google-bert/bert-base-uncased"

config = {
        'model_name': MODEL_NAME,
        'embedder_d': 768,
        'GNN_out_d_h': (256, 3),#(384, 2),#(128, 6), # (96, 8)
        'n_class': 12,
        'lr': LR,
        'epochs': EPOCHS,
        'fuse_type': "gated",#"attn",#"cat",#"attn_w_gate",
        'alpha_res':0.75#0.25#0.75
        }



tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=12)
model = EmoWithOpinions(configs=config)


device = torch.device('cpu')
if torch.cuda.is_available():
    device = torch.device('cuda')
if torch.backends.mps.is_available():
    device = torch.device('mps')

with open('../../datasets/generated/dev.json', 'r') as f:
    dev_datalist = json.load(f)

with open('../../datasets/generated/test.json', 'r') as f:
    test_datalist = json.load(f)

with open('../../datasets/generated/train.json', 'r') as f:
    train_datalist = json.load(f)

with open('../../datasets/resources/lab2id.json', 'r') as f:
    lab2id = json.load(f)


dev_dataset = StockemoDataset(dev_datalist, tokenizer, lab2id)
train_dataset = StockemoDataset(train_datalist, tokenizer, lab2id)
dev_dataloader = DataLoader(dev_dataset, batch_sampler=GraphSizeSampler(dev_dataset, BS), collate_fn=collate_fn)
train_dataloader = DataLoader(train_dataset, batch_sampler=GraphSizeSampler(train_dataset, BS), collate_fn=collate_fn)



gpu_keys = ['input_ids', 'attention_masks', 'emotions']
model.to(device)
optimizer = AdamW(model.parameters(), lr=LR)

# loss_fn = nn.CrossEntropyLoss()
total_steps = len(train_dataloader) * EPOCHS
warmup_steps = int(total_steps * 0.1) # 10% warmup
scheduler = get_linear_schedule_with_warmup(
            optimizer, 
            num_warmup_steps=warmup_steps, 
            num_training_steps=total_steps
        )

mod = MODEL_NAME.split("/")[-1]
ftype = config['fuse_type']
runame = f"{mod}-{ftype}-{LR}-{BS}-{EPOCHS}"
wandb.init(
    # set the wandb project where this run will be logged
    project="finance_emo",
    name=runame,
    # track hyperparameters and run metadata
    config={
    "model": mod,
    "learning_rate": LR,
    "dataset": 'stockemotions',
    "epochs": EPOCHS,
    "batch_size": BS,
    "loss": "crossentropy",
    "optimizer": "AdamW"
    }
)
MOD_DIR = "../models"
model_savepath = os.path.join(MOD_DIR, "fin_emotions", runame)
os.makedirs(model_savepath)
agg_keys = ['macro avg', 'weighted avg']
res_path=None
max_macro_f1 = 0.35
for epoch in range(EPOCHS):
    with Progress() as progress:
        
        epoch_loss = 0
        train_track = progress.add_task("train", total=len(train_dataloader))
        model.train()

        for batch in train_dataloader:
            # push tensors to the devices
            for key in gpu_keys:
                    batch[key] = batch[key].to(device)
            cls_features, loss = model(input_ids=batch['input_ids'], 
                                            attention_mask=batch['attention_masks'], 
                                            pre_graphs=batch['pre_graphs'], 
                                            labels=batch['emotions'])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()
            progress.update(train_track, advance=1)

        eval_res = evaluate(model, dev_dataloader, dev_dataset.lab2ids, type="graph")
        eval_classres = eval_res['cls_report']
        eval_loss = eval_res['loss']
        wandb.log({
            'loss/train':epoch_loss/len(train_dataloader),
            'loss/eval':eval_loss
        }, step=epoch)
        wandb.log({
                    'val/epoch': epoch,
                    'val/acc': eval_classres['accuracy'],
                    'val/macro_f1': eval_classres['macro avg']['f1-score'],
                    'val/weight_f1': eval_classres['weighted avg']['f1-score'],
                }, step=epoch)
        
        if eval_classres['macro avg']['f1-score'] > max_macro_f1:
            max_macro_f1 = eval_classres['macro avg']['f1-score']
            # model.save_pretrained(model_savepath)
            # tokenizer.save_pretrained(model_savepath)
            torch.save({
                "model_state": model.state_dict(),
                "config": config,   # dict or dataclass → convert to dict
            }, f"{model_savepath}/checkpoint.pt")
# %%
