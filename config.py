EXPERIMENT_CONFIG = {
    'base_model': "prajjwal1/bert-tiny",
    'training_epochs': 5,
    'batch_size': 16,
    'learning_rate': 2e-5,
    'test_size': 0.1,
    'random_seed': 42,
}

# ensemble parameters to sweep
ENSEMBLE_SWEEP_PARAMS = {
    'num_models': [1, 2, 3, 4, 5],
    'diseases_per_model': [2, 4, 6, 8, 12, 16, 20, 24],
    'voting_strategies': ['soft', 'hard', 'weighted']
}

# file paths
PATHS = {
    'original_data': "data.csv",
    'test_data': "test_data.csv",
    'base_output': "experiment_results"
}