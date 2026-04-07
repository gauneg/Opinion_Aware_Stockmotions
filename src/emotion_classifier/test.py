from transformers import AutoTokenizer, AutoModelForSequenceClassification
import json
from torch.utils.data import DataLoader
from utils.dataproc import StockemoDataset, collate_fn, GraphSizeSampler
from utils.evaluations import evaluate
from models.transGAT_architecture import EmoWithOpinions
# from utils.evaluations import evaluate_base as evaluate
import wandb
import torch

device = torch.device('cpu')
if torch.cuda.is_available():
    device = torch.device('cuda')
if torch.backends.mps.is_available():
    device = torch.device('mps')

with open('../../datasets/generated/test.json', 'r') as f:
    test_datalist = json.load(f)

with open('../../datasets/resources/lab2id.json', 'r') as f:
    lab2id = json.load(f)


BS = 16 # 8
LR = 0.00000978499696430675 #0.00000368715526086347
EPOCHS = 64

# model_path = "../models/fin_emotions/bert-base-uncased-0.00019032577702370697-32-64"
tokenizer = AutoTokenizer.from_pretrained('FacebookAI/roberta-base')
# model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=12)

checkpoint = torch.load("../models/fin_emotions/roberta-base-attn-9.78499696430675e-06-16-64/checkpoint.pt", map_location=device)


test_dataset = StockemoDataset(test_datalist, tokenizer, lab2id)
test_dataloader = DataLoader(test_dataset, batch_sampler=GraphSizeSampler(test_dataset, BS), collate_fn=collate_fn)


mod = "roberta-base-gnn-attn"
runame = f"{mod}-test-{LR}-{BS}-{EPOCHS}"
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
model = EmoWithOpinions(checkpoint['config'])
model.load_state_dict(checkpoint["model_state"])

model.to(device)
test_res = evaluate(model, test_dataloader, test_dataset.lab2ids, type="graph")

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