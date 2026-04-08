import wandb 
from hyperparam_searcher.gat_cat_fusion_baseline import train
import os
import argparse
from sweep_configs import sweep_config_gnn_attn, sweep_config_gnn_gate, sweep_config_gnn_attn_gate, sweep_config_gnn_bert
parser = argparse.ArgumentParser(description="input args")
parser.add_argument('--sconfig', help="gate|attn_gate")
parser.add_argument('--cuda', help="visible device")

args = parser.parse_args()
cuda_device = args.cuda
sweep_conf_k = args.sconfig
os.environ['CUDA_VISIBLE_DEVICES']=cuda_device
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"


sweep_config_dict = {
    'gate': sweep_config_gnn_gate,
    'attn_gate': sweep_config_gnn_attn_gate,
    'sweep_bert': sweep_config_gnn_bert
}

sweep_config = sweep_config_dict[sweep_conf_k]
def main():
    sweep_id = wandb.sweep(sweep=sweep_config, project=f"fin-emo-gnn-{sweep_conf_k}(bert)")
    wandb.agent(sweep_id, function=train, count=64)

if __name__=='__main__':
    main()