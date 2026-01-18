"""
RLHF with PPO (Proximal Policy Optimization)
Implements preference optimization for alignment
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from trl.core import LengthSampler
from datasets import load_dataset
import gc


def setup_rlhf_models(base_model_path="./tinyllama-finetuned"):
    """
    Load fine-tuned model for RLHF training
    """
    print("Loading models for RLHF...")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model with value head for PPO
    model = AutoModelForCausalLMWithValueHead.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    
    # Reference model (frozen copy for KL divergence)
    ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    
    print("Models loaded successfully")
    return model, ref_model, tokenizer


def prepare_rlhf_dataset(max_samples=200):
    """
    Prepare dataset for RLHF training
    Using simple prompts for preference learning
    """
    print("Preparing RLHF dataset...")
    
    # Load a simple instruction dataset
    dataset = load_dataset("timdettmers/openassistant-guanaco", split="train")
    dataset = dataset.shuffle(seed=42).select(range(min(max_samples, len(dataset))))
    
    # Extract prompts
    def extract_prompt(example):
        text = example['text']
        # Extract instruction part
        if "### Human:" in text:
            prompt = text.split("### Human:")[1].split("### Assistant:")[0].strip()
        elif "### Instruction:" in text:
            prompt = text.split("### Instruction:")[1].split("### Response:")[0].strip()
        else:
            prompt = text[:100]  # Fallback
        
        return {"query": prompt}
    
    dataset = dataset.map(extract_prompt, remove_columns=dataset.column_names)
    
    print(f"Prepared {len(dataset)} prompts for RLHF")
    return dataset


def reward_function(responses, tokenizer):
    """
    Simple reward function based on response quality
    In practice, this should be a trained reward model
    """
    rewards = []
    
    for response in responses:
        # Decode if needed
        if isinstance(response, torch.Tensor):
            text = tokenizer.decode(response, skip_special_tokens=True)
        else:
            text = response
        
        # Simple heuristics for reward
        reward = 0.0
        
        # Reward length (not too short, not too long)
        length = len(text.split())
        if 10 <= length <= 100:
            reward += 0.5
        
        # Reward coherence (simple check)
        if text.count('.') > 0:
            reward += 0.2
        
        # Penalize repetition
        words = text.lower().split()
        if len(words) > 0:
            unique_ratio = len(set(words)) / len(words)
            reward += unique_ratio * 0.3
        
        # Reward helpful phrases
        helpful_phrases = ['help', 'assist', 'explain', 'understand', 'sure', 'happy']
        for phrase in helpful_phrases:
            if phrase in text.lower():
                reward += 0.1
                break
        
        rewards.append(reward)
    
    return [torch.tensor(r) for r in rewards]


def train_with_ppo(
    base_model_path="./tinyllama-finetuned",
    output_dir="./tinyllama-rlhf",
    max_samples=100,
    num_steps=200
):
    """
    Train model using PPO for RLHF
    """
    print("="*50)
    print("STARTING RLHF TRAINING WITH PPO")
    print("="*50)
    
    # Setup models
    model, ref_model, tokenizer = setup_rlhf_models(base_model_path)
    
    # Prepare dataset
    dataset = prepare_rlhf_dataset(max_samples=max_samples)
    
    # PPO Configuration (memory-optimized)
    ppo_config = PPOConfig(
        model_name=base_model_path,
        learning_rate=1e-5,
        batch_size=1,  # Very small for 8GB RAM
        mini_batch_size=1,
        gradient_accumulation_steps=4,
        ppo_epochs=4,
        max_grad_norm=0.5,
        optimize_device_cache=True,
        log_with=None,  # Disable logging
    )
    
    # Initialize PPO Trainer
    ppo_trainer = PPOTrainer(
        config=ppo_config,
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
    )
    
    # Generation settings
    generation_kwargs = {
        "max_new_tokens": 128,
        "temperature": 0.7,
        "top_p": 0.9,
        "do_sample": True,
        "pad_token_id": tokenizer.eos_token_id,
    }
    
    print(f"\nStarting PPO training for {num_steps} steps...")
    
    # Training loop
    for step, batch in enumerate(dataset):
        if step >= num_steps:
            break
        
        # Get query
        query = batch['query']
        query_tensors = tokenizer(query, return_tensors="pt", padding=True, truncation=True, max_length=128)
        query_tensors = {k: v.to(model.pretrained_model.device) for k, v in query_tensors.items()}
        
        # Generate response
        with torch.no_grad():
            response_tensors = ppo_trainer.generate(
                query_tensors['input_ids'],
                return_prompt=False,
                **generation_kwargs
            )
        
        # Decode responses
        responses = [tokenizer.decode(r.squeeze(), skip_special_tokens=True) for r in response_tensors]
        
        # Compute rewards
        rewards = reward_function(responses, tokenizer)
        
        # PPO step
        stats = ppo_trainer.step(
            [query_tensors['input_ids'][0]],
            response_tensors,
            rewards
        )
        
        # Log progress
        if step % 10 == 0:
            print(f"Step {step}/{num_steps} | Reward: {rewards[0]:.3f}")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    # Save model
    print(f"\nSaving RLHF model to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print("✓ RLHF training complete!")
    
    return model, tokenizer


if __name__ == "__main__":
    # Train with PPO
    model, tokenizer = train_with_ppo(
        base_model_path="./tinyllama-finetuned",
        output_dir="./tinyllama-rlhf",
        max_samples=100,
        num_steps=200
    )
    
    # Test the RLHF model
    from training import test_inference
    
    test_prompts = [
        "What is the capital of France?",
        "Explain quantum computing simply.",
        "How do I make a cake?"
    ]
    
    for prompt in test_prompts:
        test_inference(model.pretrained_model, tokenizer, prompt)