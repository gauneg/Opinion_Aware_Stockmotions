import torch
from sklearn.metrics import classification_report
from rich.progress import Progress

def evaluate(model_eval, dataloader, lab2ids, type=None):
    preds = []
    golds = []
    records = []
    id2labs = {v: k for k,v in lab2ids.items()}
    model_eval.eval()
    device = model_eval.token_embedder.device
    print('eval device', device)
    gpu_keys = ['input_ids', 'attention_masks', 'emotions']
    total_loss = 0.0
    with torch.no_grad(), Progress() as progress:
        evaltask = progress.add_task("evaluation", total=len(dataloader))
        for batch in dataloader:
            for key in gpu_keys:
                batch[key] = batch[key].to(device)
            
            y_preds=None
            if type=="graph":
                output_logits, loss = model_eval(input_ids=batch['input_ids'], 
                                    attention_mask=batch['attention_masks'], pre_graphs=batch['pre_graphs'], labels=batch['emotions'])
                y_preds = output_logits.argmax(dim=-1).tolist()
                total_loss += loss.item()
                
            else:
                y_outputs = model_eval(input_ids=batch['input_ids'], 
                                    attention_mask=batch['attention_masks'], labels=batch['emotions'])
                y_preds = y_outputs.logits.argmax(dim=-1).tolist()
                total_loss += y_outputs.loss.item()
            
            if y_preds is None:
                raise ValueError("No Predictions")
            for ti, ypred, ygold in zip(batch['raw_words'], y_preds, batch['emotions'].tolist()):
                pred_name = id2labs[ypred]
                gold_name = id2labs[ygold]
                preds.append(pred_name)
                golds.append(gold_name)
                records.append({'sent': ti, 'pred': pred_name, 'gold': gold_name})
            progress.update(evaltask, advance=1)
        
    return {
        'cls_report': classification_report(golds, preds, zero_division=0, output_dict=True),
        'loss': total_loss/len(dataloader),
        'results': records
    }

def evaluate_base(model_eval, dataloader, lab2ids):
    preds = []
    golds = []
    records = []
    id2labs = {v: k for k,v in lab2ids.items()}
    model_eval.eval()
    device = model_eval.device
    gpu_keys = ['input_ids', 'attention_masks', 'emotions']
    total_loss = 0.0
    with torch.no_grad(), Progress() as progress:
        evaltask = progress.add_task("evaluation", total=len(dataloader))
        for batch in dataloader:
            
            for key in gpu_keys:
                batch[key] = batch[key].to(device)
            y_outputs = model_eval(input_ids=batch['input_ids'], 
                                   attention_mask=batch['attention_masks'], labels=batch['emotions'])
            y_preds = y_outputs.logits.argmax(dim=-1).tolist()
            total_loss += y_outputs.loss.item()
            

            for ti, ypred, ygold in zip(batch['raw_words'], y_preds, batch['emotions'].tolist()):
                pred_name = id2labs[ypred]
                gold_name = id2labs[ygold]
                preds.append(pred_name)
                golds.append(gold_name)
                records.append({'sent': ti, 'pred': pred_name, 'gold': gold_name})
            progress.update(evaltask, advance=1)
        
    return {
        'cls_report': classification_report(golds, preds, zero_division=0, output_dict=True),
        'loss': total_loss/len(dataloader),
        'results': records
    }


if __name__ == "__main__":
    device = torch.device('cpu')
    if torch.cuda.is_available():
        device = torch.device('cuda')
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    model_path = "../../models/fin_emotions"
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    with open('../../datasets/stockemotions/test.json', 'r') as f:
        test_datalist = json.load(f)


    test_dataset = StockemoDataset(test_datalist, tokenizer, lab2id)


    dev_dataloader = DataLoader(dev_dataset, batch_size=BS, collate_fn=collate_fn)
    test_dataloader = DataLoader(test_dataset, batch_size=BS, collate_fn=collate_fn)

    model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=12)
    model.to(device)