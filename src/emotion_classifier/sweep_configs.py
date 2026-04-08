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
        'GNN_out_d_h': {
            'values':[(384, 2),  (256, 3), (192, 4), (128, 6), (96, 8)]
        },
        'fuse_type': {
           'values': ['cat', 'attn', 'gated']
        },
        'alpha_res':{
            'values': [0.25, 0.5, 0.75, 1]
        }
    },
}

sweep_config_gnn_attn = {
    'method': 'bayes', # 'grid', 'random', or 'bayes'
    'metric': {
        'name': 'max_macro_f1',
        'goal': 'maximize'   
    },
    'parameters': {
        'learning_rate': {
            'distribution': 'log_uniform_values',
            'min': 1e-6,
            'max': 9e-5
        },
        'batch_size': {
            'values': [8, 16, 32, 64]
        },
        'GNN_out_d_h': {
            'values':[(384, 2),  (256, 3), (192, 4), (128, 6), (96, 8)]
        },
        'fuse_type': {
           'values': ['proj_attn', 'attn']
        },
        'alpha_res':{
            'values': [0.25, 0.5, 0.75, 1]
        }
    },
}

sweep_config_gnn_gate = {
    'method': 'bayes', # 'grid', 'random', or 'bayes'
    'metric': {
        'name': 'max_macro_f1',
        'goal': 'maximize'   
    },
    'parameters': {
        'learning_rate': {
            'distribution': 'log_uniform_values',
            'min': 1e-6,
            'max': 9e-5
        },
        'batch_size': {
            'values': [8, 16, 32, 64]
        },
        'GNN_out_d_h': {
            'values':[(384, 2),  (256, 3), (192, 4), (128, 6), (96, 8)]
        },
        'fuse_type': {
           'values': ['gated', 'big_gated']
        },
        'alpha_res':{
            'values': [0.25, 0.5, 0.75, 1]
        }
    },
}

sweep_config_gnn_attn_gate = {
    'method': 'bayes', # 'grid', 'random', or 'bayes'
    'metric': {
        'name': 'max_macro_f1',
        'goal': 'maximize'   
    },
    'parameters': {
        'learning_rate': {
            'distribution': 'log_uniform_values',
            'min': 1e-6,
            'max': 9e-5
        },
        'batch_size': {
            'values': [8, 16, 32, 64]
        },
        'GNN_out_d_h': {
            'values':[(384, 2),  (256, 3), (192, 4), (128, 6), (96, 8)]
        },
        'fuse_type': {
           'values': ['attn_w_gate']
        },
        'alpha_res':{
            'values': [0.25, 0.5, 0.75, 1]
        }
    },
}


sweep_config_gnn_bert = {
    'method': 'bayes', # 'grid', 'random', or 'bayes'
    'metric': {
        'name': 'max_macro_f1',
        'goal': 'maximize'   
    },
    'parameters': {
        'learning_rate': {
            'distribution': 'log_uniform_values',
            'min': 1e-5,
            'max': 5e-5
        },
        'batch_size': {
            'values': [8, 16, 32, 64]
        },
        'GNN_out_d_h': {
            'values':[(384, 2),  (256, 3), (192, 4), (128, 6), (96, 8)]
        },
        'fuse_type': {
           'values': ['cat', 'attn', 'gated', 'attn_w_gate']
        },
        'alpha_res':{
            'values': [0.25, 0.5, 0.75, 1]
        }
    },
}