import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from collections import defaultdict, Counter


class EnsemblePredictor:
    def __init__(self, model_dirs):
        self.models = []
        self.model_info = []
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else
            "mps" if torch.backends.mps.is_available() else
            "cpu"
        )

        print("Loading ensemble models...")
        for i, model_dir in enumerate(model_dirs):
            try:
                # load model info
                with open(f"{model_dir}/model_info.json", "r") as f:
                    model_info = json.load(f)

                # load label map
                with open(f"{model_dir}/label_map.json", "r") as f:
                    label_map = json.load(f)

                # load tokenizer and model
                tokenizer = AutoTokenizer.from_pretrained(model_dir)
                model = AutoModelForSequenceClassification.from_pretrained(model_dir)
                model.to(self.device)
                model.eval()

                # convert label_map from index->name to name list in correct order
                num_labels = len(label_map)
                diseases = [label_map[str(i)] for i in range(num_labels)]

                self.models.append({
                    "model": model,
                    "tokenizer": tokenizer,
                    "diseases": diseases,
                    "label_map": label_map,
                    "dir": model_dir
                })

                self.model_info.append({
                    "model_id": i,
                    "diseases": diseases,
                    "num_diseases": len(diseases)
                })

                print(f"  Loaded model {i + 1}: {len(diseases)} diseases")

            except Exception as e:
                print(f"  Failed to load model {model_dir}: {e}")
                continue

        if not self.models:
            raise ValueError("No models were successfully loaded!")

        print(f"Ensemble ready with {len(self.models)} models")
        print(f"Using device: {self.device}")

    def predict(self, text, top_k=3, voting_strategy="soft"):
        all_predictions = []

        for model_info in self.models:
            try:
                # tokenize
                inputs = model_info["tokenizer"](
                    text,
                    padding="max_length",
                    truncation=True,
                    max_length=128,
                    return_tensors="pt"
                ).to(self.device)

                # get prediction
                with torch.no_grad():
                    outputs = model_info["model"](**inputs)
                    probabilities = torch.softmax(outputs.logits, dim=-1)[0]

                # get top k predictions from this model
                top_probs, top_indices = torch.topk(probabilities, min(top_k, len(probabilities)))

                for prob, idx in zip(top_probs, top_indices):
                    disease = model_info["diseases"][idx.item()]
                    all_predictions.append({
                        "disease": disease,
                        "probability": prob.item(),
                        "model_id": model_info["dir"]
                    })

            except Exception as e:
                print(f"Prediction error in model {model_info['dir']}: {e}")
                continue

        if not all_predictions:
            return []

        # apply voting
        if voting_strategy == "soft":
            return self._soft_voting(all_predictions, top_k)
        elif voting_strategy == "hard":
            return self._hard_voting(all_predictions, top_k)
        elif voting_strategy == "weighted":
            return self._weighted_voting(all_predictions, top_k)
        else:
            raise ValueError(f"Unknown voting strategy: {voting_strategy}")

    def _soft_voting(self, predictions, top_k):
        # average probabilities across models
        disease_probs = defaultdict(list)

        for pred in predictions:
            disease_probs[pred["disease"]].append(pred["probability"])

        results = []
        for disease, probs in disease_probs.items():
            avg_prob = sum(probs) / len(probs)
            results.append({
                "disease": disease,
                "probability": round(avg_prob, 4),
                "confidence": f"{avg_prob * 100:.1f}%",
                "support": len(probs),
                "total_models": len(self.models)
            })

        return sorted(results, key=lambda x: x["probability"], reverse=True)[:top_k]

    def _hard_voting(self, predictions, top_k):
        # count votes for each disease
        # get top prediction from each model
        model_top_preds = {}
        for pred in predictions:
            model_id = pred["model_id"]
            if model_id not in model_top_preds or pred["probability"] > model_top_preds[model_id]["probability"]:
                model_top_preds[model_id] = pred

        # count votes
        vote_counts = Counter([p["disease"] for p in model_top_preds.values()])

        results = []
        for disease, count in vote_counts.most_common(top_k):
            probability = count / len(self.models)
            results.append({
                "disease": disease,
                "probability": round(probability, 4),
                "confidence": f"{probability * 100:.1f}%",
                "support": count,
                "total_models": len(self.models)
            })

        return results

    def _weighted_voting(self, predictions, top_k):
        # sum probabilities as weights
        disease_scores = defaultdict(float)

        for pred in predictions:
            disease_scores[pred["disease"]] += pred["probability"]

        # normalize
        total_score = sum(disease_scores.values())
        if total_score > 0:
            disease_probs = {d: s / total_score for d, s in disease_scores.items()}
        else:
            disease_probs = {d: 0 for d in disease_scores.keys()}

        results = []
        for disease, prob in disease_probs.items():
            results.append({
                "disease": disease,
                "probability": round(prob, 4),
                "confidence": f"{prob * 100:.1f}%",
                "support": disease_scores[disease],
                "total_models": len(self.models)
            })

        return sorted(results, key=lambda x: x["probability"], reverse=True)[:top_k]