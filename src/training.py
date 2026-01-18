"""
Training Module with Memory-Optimized Configuration
Streaming-safe QLoRA trainer
"""

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import torch
from transformers import TrainingArguments
from trl import SFTTrainer
import gc
import sys

# Disable HF caching (prevents WSL disk thrash)
from datasets import disable_caching
disable_caching()

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_preparation import prepare_datasets, create_train_val_split
from model_setup import setup_model_and_tokenizer, setup_lora_config, apply_lora


def create_training_args(output_dir="./outputs/results", batch_size=1, num_epochs=3):
    return TrainingArguments(
        output_dir=output_dir,
        max_steps=600,                        # REQUIRED for streaming datasets
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=4,

        optim="adamw_torch",
        learning_rate=2e-4,
        weight_decay=0.01,
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",

        gradient_checkpointing=True,
        fp16=True,

        logging_steps=10,
        logging_dir=f"{output_dir}/logs",

        eval_strategy="steps",
        eval_steps=50,
        save_steps=100,
        save_total_limit=2,

        dataloader_pin_memory=False,
        dataloader_num_workers=0,

        report_to="none",
        load_best_model_at_end=False,
    )


def train_model(
    model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    dataset_name="timdettmers/openassistant-guanaco",
    max_samples=500,
    output_dir="./outputs/model_finetuned"
):

    print("="*50)
    print("STARTING TRAINING PIPELINE")
    print("="*50)

    print("\n[1/5] Loading dataset...")
    dataset = prepare_datasets(dataset_name, max_samples=max_samples)
    train_data, val_data = create_train_val_split(dataset, val_split=0.1)

    print("\n[2/5] Setting up model...")
    model, tokenizer = setup_model_and_tokenizer(model_name, use_4bit=True)

    print("\n[3/5] Applying LoRA...")
    lora_config = setup_lora_config(r=8, lora_alpha=16)
    model = apply_lora(model, lora_config)

    print("\n[4/5] Configuring training...")
    training_args = create_training_args(output_dir=output_dir, batch_size=1)

    print("\n[5/5] Starting training...")

    def formatting_func(example):
     text = example["text"]
     if len(text) > 2048:
        text = text[:2048]
     return text


    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        processing_class=tokenizer,
        peft_config=lora_config,
        formatting_func=formatting_func,
    )

    gc.collect()

    print("\nTraining started...")
    trainer.train()

    print("\nSaving model...")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"\n✓ Training complete! Model saved to {output_dir}")
    return model, tokenizer


def test_inference(model, tokenizer, prompt="What is machine learning?"):
    print("\nPrompt:", prompt)
    inputs = tokenizer(f"### Instruction:\n{prompt}\n\n### Response:\n", return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=256)
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
