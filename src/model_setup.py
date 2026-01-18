"""
Model Setup with Memory Optimization
Configures small models with 4-bit quantization and LoRA
"""

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def setup_model_and_tokenizer(
    model_name="microsoft/phi-2",  # Options: "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "microsoft/phi-2"
    use_4bit=True
):
    """
    Load model with 4-bit quantization and prepare for LoRA training
    """
    
    print(f"Loading model: {model_name}")
    
    # 4-bit quantization config for memory efficiency
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        bnb_config = None
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="right"
    )
    
    # Set pad token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Load model with quantization
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config if use_4bit else None,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    )
    
    # Disable cache for gradient checkpointing
    model.config.use_cache = False
    model.config.pretraining_tp = 1
    
    # Prepare model for k-bit training
    if use_4bit:
        model = prepare_model_for_kbit_training(model)
    
    print(f"Model loaded successfully")
    print(f"Model parameters: {model.num_parameters() / 1e9:.2f}B")
    
    return model, tokenizer


def setup_lora_config(
    r=8,  # Rank
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=None
):
    """
    Configure LoRA (Low-Rank Adaptation) parameters
    """
    
    # Default target modules for most transformer models
    if target_modules is None:
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    
    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    return lora_config


def apply_lora(model, lora_config):
    """Apply LoRA adapters to model"""
    model = get_peft_model(model, lora_config)
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"\nTrainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    print(f"Total parameters: {total_params:,}")
    
    return model


if __name__ == "__main__":
    # Test model loading
    model, tokenizer = setup_model_and_tokenizer("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    lora_config = setup_lora_config()
    model = apply_lora(model, lora_config)
    
    # Test tokenization
    test_text = "Hello, how are you?"
    tokens = tokenizer(test_text, return_tensors="pt")
    print(f"\nTest tokenization: {tokens}")
    print(f"Token IDs: {tokens['input_ids']}")