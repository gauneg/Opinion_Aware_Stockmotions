import torch
from sklearn.metrics import classification_report
from rich.progress import Progress

def evaluate(model_eval, dataloader, lab2ids):
    preds = []
    golds = []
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

            for ypred, ygold in zip(y_preds, batch['emotions'].tolist()):
                preds.append(id2labs[ypred])
                golds.append(id2labs[ygold])
            progress.update(evaltask, advance=1)
        
    return {
        'cls_report': classification_report(golds, preds, zero_division=0, output_dict=True),
        'loss': total_loss/len(dataloader)
    }