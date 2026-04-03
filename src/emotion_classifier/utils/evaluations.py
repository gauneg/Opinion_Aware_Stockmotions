import torch
from sklearn.metrics import classification_report
from rich.progress import Progress

def evaluate(model_eval, dataloader, lab2ids, type=None):
    preds = []
    golds = []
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
            for ypred, ygold in zip(y_preds, batch['emotions'].tolist()):
                preds.append(id2labs[ypred])
                golds.append(id2labs[ygold])
            progress.update(evaltask, advance=1)
        
    return {
        'cls_report': classification_report(golds, preds, zero_division=0, output_dict=True),
        'loss': total_loss/len(dataloader)
    }