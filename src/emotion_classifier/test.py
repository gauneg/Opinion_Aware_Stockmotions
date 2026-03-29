from transformers import AutoTokenizer, AutoModelForSequenceClassification
import json
from torch.utils.data import DataLoader
from utils.dataproc import StockemoDataset, collate_fn
from utils.evaluations import evaluate
import wandb
import torch

device = torch.device('cpu')
if torch.cuda.is_available():
    device = torch.device('cuda')
if torch.backends.mps.is_available():
    device = torch.device('mps')

with open('../../datasets/stockemotions/test.json', 'r') as f:
    test_datalist = json.load(f)

with open('../../datasets/resources/lab2id.json', 'r') as f:
    lab2id = json.load(f)



LR = 0.00000131025717237903
EPOCHS = 84
BS = 32

model_path = "../models/fin_emotions/roberta-base-1.31025717237903e-06-32-84"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=12)

test_dataset = StockemoDataset(test_datalist, tokenizer, lab2id)
test_dataloader = DataLoader(test_dataset, batch_size=BS, collate_fn=collate_fn)


mod = model_path.split("/")[-1]
runame = f"{mod}-{LR}-{BS}-{EPOCHS}"
wandb.init(
    # set the wandb project where this run will be logged
    project="finance_emo",
    name=runame,
    # track hyperparameters and run metadata
    config={
    # "model": 'roberta-base',
    "learning_rate": LR,
    "dataset": 'stockemotions',
    "epochs": EPOCHS,
    "batch_size": BS,
    "loss": "crossentropy",
    "optimizer": "AdamW"
    }
)

model.to(device)
test_res = evaluate(model, test_dataloader, test_dataset.lab2ids)
test_classres = test_res['cls_report']
results = test_res['results']

for k,v in test_classres.items():
    # print(k, v)
    if k=="accuracy":
        wandb.log({
            "test/acc": v
        })
    else:
        
        wandb.log({
            f"test/{k}_f1": v['f1-score']
        })

with open(f'./artifacts/{runame}.json', '+w') as f:
    json.dump(results, f, indent=2)