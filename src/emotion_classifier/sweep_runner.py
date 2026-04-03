import wandb 
from hyperparam_searcher.gat_cat_fusion_baseline import train

sweep_config_baseline = {
    'method': 'bayes', # 'grid', 'random', or 'bayes'
    'metric': {
        'name': 'max_macro_f1',
        'goal': 'maximize'   
    },
    'parameters': {
        'learning_rate': {
            'distribution': 'log_uniform_values',
            'min': 1e-6,
            'max': 5e-4
        },
        'batch_size': {
            'values': [8, 16, 32, 64]
        },
        'epochs': {
            'value': 50 # Constant value
        }
    },
    "early_terminate": {
        "type": "hyperband",
        "min_iter": 10
    }
}

sweep_config_gnn_baseline = {
    'method': 'bayes', # 'grid', 'random', or 'bayes'
    'metric': {
        'name': 'max_macro_f1',
        'goal': 'maximize'   
    },
    'parameters': {
        'learning_rate': {
            'distribution': 'log_uniform_values',
            'min': 1e-6,
            'max': 1e-4
        },
        'batch_size': {
            'values': [8, 16, 32, 64]
        },
        'epochs': {
            'value': 50 # Constant value
        },
        'GNN_out_d_h': {
            'values':[(384, 2),  (256, 3), (192, 4), (128, 6), (96, 8)]
        }
    },
    "early_terminate": {
        "type": "hyperband",
        "min_iter": 10
    }
}

def main():
    sweep_id = wandb.sweep(sweep=sweep_config_gnn_baseline, project="fin-emo-gnn(roberta)")
    wandb.agent(sweep_id, function=train, count=64)

if __name__=='__main__':
    main()