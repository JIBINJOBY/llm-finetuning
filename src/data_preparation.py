"""
Data Preparation Module
Streaming + Low RAM optimized loader
"""

from datasets import load_dataset


def prepare_datasets(dataset_name="timdettmers/openassistant-guanaco", max_samples=1000):
    """
    Streaming, low-memory dataset loader
    """
    print(f"Streaming dataset: {dataset_name}")

    dataset = load_dataset(dataset_name, split="train", streaming=True)

    # Only take what we need (prevents RAM overflow)
    dataset = dataset.take(max_samples)

    def format_example(example):
        if 'text' in example:
            text = example['text']
        elif 'instruction' in example and 'output' in example:
            text = f"### Instruction:\n{example['instruction']}\n\n### Response:\n{example['output']}"
        elif 'prompt' in example and 'completion' in example:
            text = f"{example['prompt']}\n{example['completion']}"
        else:
            for v in example.values():
                if isinstance(v, str):
                    text = v
                    break
            else:
                text = ""

        return {"text": text}

    dataset = dataset.map(format_example)
    print("Dataset ready.")
    return dataset


def create_train_val_split(dataset, val_split=0.1):
    """
    Streaming compatible train/validation split
    """
    val_size = int(max(1, val_split * 100))
    val_data = dataset.take(val_size)
    train_data = dataset.skip(val_size)
    return train_data, val_data
