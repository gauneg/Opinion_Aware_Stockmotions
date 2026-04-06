import wandb 
from hyperparam_searcher.gat_cat_fusion_baseline import train
import os
from sweep_configs import sweep_config_gnn_attn
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"


def main():
    sweep_id = wandb.sweep(sweep=sweep_config_gnn_attn, project="fin-emo-gnn-atttype(roberta)")
    wandb.agent(sweep_id, function=train, count=64)

if __name__=='__main__':
    main()