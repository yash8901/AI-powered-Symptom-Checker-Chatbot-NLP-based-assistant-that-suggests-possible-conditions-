import os
import time
import json
import pandas as pd
from data_manager import DataManager
from model_trainer import ModelTrainer
from ensemble_predictor import EnsemblePredictor
from config import ENSEMBLE_SWEEP_PARAMS, PATHS


class ExperimentRunner:
    def __init__(self):
        self.data_mgr = DataManager()
        self.trainer = ModelTrainer()
        self.results = []

    def run_ensemble_experiment(self, num_models, diseases_per_model, voting_strategy):
        config_name = f"models_{num_models}_diseases_{diseases_per_model}_voting_{voting_strategy}"
        print(f"\nRunning: {config_name}")

        # create output
        ensemble_dir = os.path.join(PATHS['base_output'], config_name)
        os.makedirs(ensemble_dir, exist_ok=True)

        start_time = time.time()

        try:
            # get disease subsets
            disease_subsets = self.data_mgr.get_disease_subsets(num_models, diseases_per_model)

            # train ensemble models
            model_dirs = []
            for i, diseases in enumerate(disease_subsets):
                model_dir = os.path.join(ensemble_dir, f"model_{i}")
                self.trainer.train_single_model(self.data_mgr.train_df, diseases, model_dir)
                model_dirs.append(model_dir)

            # save
            with open(f"{ensemble_dir}/model_paths.json", "w") as f:
                json.dump(model_dirs, f, indent=2)

            # evaluate ensemble
            metrics = self.evaluate_ensemble(model_dirs, voting_strategy)

            # record results
            result = {
                'config_name': config_name,
                'num_models': num_models,
                'diseases_per_model': diseases_per_model,
                'voting_strategy': voting_strategy,
                'training_time': time.time() - start_time,
                'accuracy': metrics['accuracy'],
                'f1_macro': metrics['f1_macro'],
                'f1_weighted': metrics['f1_weighted'],
                'status': 'success'
            }

            self.results.append(result)
            print(f"  Completed - Accuracy: {metrics['accuracy']:.3f}, F1: {metrics['f1_macro']:.3f}")

            return result

        except Exception as e:
            print(f"  Failed: {e}")
            failed_result = {
                'config_name': config_name,
                'num_models': num_models,
                'diseases_per_model': diseases_per_model,
                'voting_strategy': voting_strategy,
                'training_time': 0,
                'accuracy': 0,
                'f1_macro': 0,
                'f1_weighted': 0,
                'status': 'failed'
            }
            self.results.append(failed_result)
            return failed_result

    def evaluate_ensemble(self, model_dirs, voting_strategy):
        from sklearn.metrics import accuracy_score, f1_score

        # load ensemble
        ensemble = EnsemblePredictor(model_dirs)

        # load test data
        test_df = self.data_mgr.test_df

        # get predictions
        true_labels = []
        predicted_labels = []

        for _, row in test_df.iterrows():
            predictions = ensemble.predict(row['text'], top_k=1, voting_strategy=voting_strategy)
            true_labels.append(row['label'])

            if predictions:
                predicted_labels.append(predictions[0]['disease'])
            else:
                predicted_labels.append("UNKNOWN")

        # calculate metrics
        accuracy = accuracy_score(true_labels, predicted_labels)
        f1_macro = f1_score(true_labels, predicted_labels, average='macro', zero_division=0)
        f1_weighted = f1_score(true_labels, predicted_labels, average='weighted', zero_division=0)

        return {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted
        }

    def run_full_sweep(self):
        print("Starting Ensemble Parameter Sweep")
        print("=" * 50)

        # load and prepare data
        self.data_mgr.load_and_split_data()

        # create output directory
        os.makedirs(PATHS['base_output'], exist_ok=True)

        # run all combinations
        total_configs = 0
        successful = 0

        for num_models in ENSEMBLE_SWEEP_PARAMS['num_models']:
            for diseases_per_model in ENSEMBLE_SWEEP_PARAMS['diseases_per_model']:
                for voting_strategy in ENSEMBLE_SWEEP_PARAMS['voting_strategies']:
                    result = self.run_ensemble_experiment(num_models, diseases_per_model, voting_strategy)
                    total_configs += 1
                    if result['status'] == 'success':
                        successful += 1

        # save results
        self.save_results()

        print(f"\nSweep completed: {successful}/{total_configs} successful")
        return self.results

    def save_results(self):
        if self.results:
            df = pd.DataFrame(self.results)
            results_path = os.path.join(PATHS['base_output'], "sweep_results.csv")
            df.to_csv(results_path, index=False)
            print(f"Results saved to: {results_path}")


def main():
    runner = ExperimentRunner()
    results = runner.run_full_sweep()

    # show summary
    successful = [r for r in results if r['status'] == 'success']
    if successful:
        best_config = max(successful, key=lambda x: x['accuracy'])
        print(f"\nBest configuration: {best_config['config_name']}")
        print(f"Best accuracy: {best_config['accuracy']:.3f}")


if __name__ == "__main__":
    main()