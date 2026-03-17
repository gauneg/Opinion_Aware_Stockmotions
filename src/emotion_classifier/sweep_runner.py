import wandb 
from classify_param_search import train

sweep_config = {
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

def main():
    sweep_id = wandb.sweep(sweep=sweep_config, project="fin-emo(roberta)")
    wandb.agent(sweep_id, function=train, count=25)

if __name__=='__main__':
    main()