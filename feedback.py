"""Diagnostics built exclusively from measured training results."""
def build_feedback(record, detailed=True):
    if record.get("error"):
        return {"error": record["error"], "next_direction": "Return valid JSON within the fixed six-field search space."}
    minimal = {"validation_accuracy": record["validation_accuracy"], "validation_loss": record["validation_loss"]}
    if not detailed:
        return minimal
    history = record["training_history"]
    gap = history[-1]["train_accuracy"] - record["validation_accuracy"]
    directions = []
    if len(history) > 1 and history[-1]["train_loss"] >= history[0]["train_loss"]:
        directions.append("Training loss did not decrease. Consider adjusting learning_rate or optimizer.")
    if gap > 0.08:
        directions.append("Observed training-validation accuracy gap exceeds 0.08. Consider dropout or weight_decay.")
    if gap <= 0.03 and history[-1]["train_accuracy"] < 0.85:
        directions.append("Both training and validation accuracy are limited. Consider hidden_dim or learning_rate.")
    if not directions:
        directions.append("Compare the measured loss trend and try a bounded change in learning_rate or regularization.")
    return {**minimal, "current_strategy": record["candidate"], "parameter_config": record["candidate"],
            "training_loss_change": [row["train_loss"] for row in history],
            "training_history": history, "training_time": record["training_time"],
            "train_validation_accuracy_gap": gap, "error": None, "next_direction": directions}
