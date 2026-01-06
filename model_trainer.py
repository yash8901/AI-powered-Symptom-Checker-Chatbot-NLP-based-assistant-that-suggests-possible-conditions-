import os
import json
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments
)
from sklearn.preprocessing import LabelEncoder
from datasets import Dataset
from config import EXPERIMENT_CONFIG


class ModelTrainer:
    def __init__(self):
        self.config = EXPERIMENT_CONFIG

    def train_single_model(self, train_df, diseases_subset, output_dir):
        os.makedirs(output_dir, exist_ok=True)

        # filter data for this model's diseases
        filtered_df = train_df[train_df['label'].isin(diseases_subset)].copy()

        if len(filtered_df) == 0:
            raise ValueError(f"No training data for diseases: {diseases_subset}")

        # encode labels
        le = LabelEncoder()
        filtered_df["label_encoded"] = le.fit_transform(filtered_df["label"])

        # save label mapping
        label_map = dict(enumerate(le.classes_))
        with open(f"{output_dir}/label_map.json", "w") as f:
            json.dump(label_map, f)

        # prepare datasets
        train_ds, eval_ds = self._prepare_datasets(filtered_df)

        # initialize
        tokenizer = AutoTokenizer.from_pretrained(self.config['base_model'])
        model = AutoModelForSequenceClassification.from_pretrained(
            self.config['base_model'],
            num_labels=len(label_map)
        )

        # training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.config['training_epochs'],
            per_device_train_batch_size=self.config['batch_size'],
            per_device_eval_batch_size=self.config['batch_size'],
            learning_rate=self.config['learning_rate'],
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_steps=50,
            report_to=None,
        )

        # train
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            tokenizer=tokenizer,
        )

        trainer.train()
        trainer.save_model()

        # save
        model_info = {
            "diseases": diseases_subset,
            "training_examples": len(filtered_df),
            "label_map": label_map
        }
        with open(f"{output_dir}/model_info.json", "w") as f:
            json.dump(model_info, f, indent=2)

        print(f"Model trained: {len(diseases_subset)} diseases, {len(filtered_df)} examples")
        return output_dir

    def _prepare_datasets(self, df):
        from sklearn.model_selection import train_test_split

        # split data
        train_df, eval_df = train_test_split(
            df, test_size=0.2, random_state=self.config['random_seed'],
            stratify=df['label_encoded']
        )

        # tokenize
        tokenizer = AutoTokenizer.from_pretrained(self.config['base_model'])

        def tokenize_function(examples):
            return tokenizer(
                examples["text"],
                padding="max_length",
                truncation=True,
                max_length=128
            )

        # create datasets
        train_ds = Dataset.from_pandas(train_df[["text", "label_encoded"]].rename(columns={'label_encoded': 'labels'}))
        eval_ds = Dataset.from_pandas(eval_df[["text", "label_encoded"]].rename(columns={'label_encoded': 'labels'}))

        # tokenize
        train_ds = train_ds.map(tokenize_function, batched=True)
        eval_ds = eval_ds.map(tokenize_function, batched=True)

        return train_ds, eval_ds