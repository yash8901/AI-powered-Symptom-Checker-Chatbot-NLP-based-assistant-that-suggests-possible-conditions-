import pandas as pd
from sklearn.model_selection import train_test_split
from config import PATHS, EXPERIMENT_CONFIG


class DataManager:
    def __init__(self):
        self.df = None
        self.train_df = None
        self.test_df = None

    def load_and_split_data(self):
        print("Loading and splitting data...")
        self.df = pd.read_csv(PATHS['original_data'])
        self.df = self.df[self.df["text"].str.strip() != ""].dropna(subset=["label"])

        # split
        self.train_df, self.test_df = train_test_split(
            self.df,
            test_size=EXPERIMENT_CONFIG['test_size'],
            random_state=EXPERIMENT_CONFIG['random_seed'],
            stratify=self.df["label"]
        )

        # save test
        self.test_df.to_csv(PATHS['test_data'], index=False)

        print(f"Data loaded: {len(self.train_df)} train, {len(self.test_df)} test samples")
        print(f"Unique diseases: {self.get_unique_diseases()}")

        return self.train_df, self.test_df

    def get_unique_diseases(self):
        return sorted(self.df['label'].unique())

    def get_disease_subsets(self, num_models, diseases_per_model):
        all_diseases = self.get_unique_diseases()

        # calculate minimum models needed
        min_models = (len(all_diseases) + diseases_per_model - 1) // diseases_per_model
        if num_models < min_models:
            num_models = min_models

        # create subsets with coverage
        subsets = []
        remaining = all_diseases.copy()

        for i in range(num_models):
            if not remaining:
                break
            take_count = min(diseases_per_model, len(remaining))
            subset = remaining[:take_count]
            remaining = remaining[take_count:]
            subsets.append(subset)

        # fill remaining with random subsets
        while len(subsets) < num_models:
            subset = all_diseases[:diseases_per_model]
            subsets.append(subset)

        # fill incomplete subsets
        for i in range(len(subsets)):
            if len(subsets[i]) < diseases_per_model:
                needed = diseases_per_model - len(subsets[i])
                available = [d for d in all_diseases if d not in subsets[i]]
                if available:
                    extra = available[:needed]
                    subsets[i].extend(extra)

        return subsets