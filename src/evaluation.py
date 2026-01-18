"""
Evaluation Module
Benchmarks models using Perplexity, BLEU, ROUGE metrics
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
import numpy as np
from collections import Counter
import math


def calculate_perplexity(model, tokenizer, texts, max_length=512):
    """
    Calculate perplexity on a set of texts
    Lower perplexity = better model
    """
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    print("Calculating perplexity...")
    
    with torch.no_grad():
        for i, text in enumerate(texts):
            if i % 10 == 0:
                print(f"Processing {i}/{len(texts)}...")
            
            # Tokenize
            encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            input_ids = encodings.input_ids.to(model.device)
            
            # Calculate loss
            outputs = model(input_ids, labels=input_ids)
            loss = outputs.loss
            
            total_loss += loss.item() * input_ids.size(1)
            total_tokens += input_ids.size(1)
    
    perplexity = math.exp(total_loss / total_tokens)
    print(f"Perplexity: {perplexity:.2f}")
    
    return perplexity


def calculate_bleu(reference, candidate):
    """
    Calculate BLEU score between reference and candidate text
    BLEU measures n-gram overlap (0-1, higher is better)
    """
    # Simple BLEU-1 implementation
    ref_tokens = reference.lower().split()
    cand_tokens = candidate.lower().split()
    
    if len(cand_tokens) == 0:
        return 0.0
    
    # Count matches
    ref_counter = Counter(ref_tokens)
    cand_counter = Counter(cand_tokens)
    
    matches = sum((ref_counter & cand_counter).values())
    precision = matches / len(cand_tokens) if len(cand_tokens) > 0 else 0
    
    # Brevity penalty
    bp = 1.0 if len(cand_tokens) >= len(ref_tokens) else math.exp(1 - len(ref_tokens) / len(cand_tokens))
    
    bleu = bp * precision
    return bleu


def calculate_rouge_l(reference, candidate):
    """
    Calculate ROUGE-L score (Longest Common Subsequence)
    ROUGE measures recall (0-1, higher is better)
    """
    ref_tokens = reference.lower().split()
    cand_tokens = candidate.lower().split()
    
    # LCS algorithm
    m, n = len(ref_tokens), len(cand_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i-1] == cand_tokens[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    
    lcs_length = dp[m][n]
    
    # Calculate F1
    precision = lcs_length / n if n > 0 else 0
    recall = lcs_length / m if m > 0 else 0
    
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0
    
    return f1


def evaluate_generation_quality(model, tokenizer, test_prompts_and_references):
    """
    Evaluate model on generation tasks using BLEU and ROUGE
    """
    print("\n" + "="*50)
    print("EVALUATING GENERATION QUALITY")
    print("="*50)
    
    model.eval()
    bleu_scores = []
    rouge_scores = []
    
    for prompt, reference in test_prompts_and_references:
        # Format prompt
        formatted_prompt = f"### Instruction:\n{prompt}\n\n### Response:\n"
        
        # Generate response
        inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response.split("### Response:")[-1].strip()
        
        # Calculate metrics
        bleu = calculate_bleu(reference, response)
        rouge = calculate_rouge_l(reference, response)
        
        bleu_scores.append(bleu)
        rouge_scores.append(rouge)
        
        print(f"\nPrompt: {prompt}")
        print(f"Reference: {reference}")
        print(f"Generated: {response}")
        print(f"BLEU: {bleu:.3f} | ROUGE-L: {rouge:.3f}")
    
    avg_bleu = np.mean(bleu_scores)
    avg_rouge = np.mean(rouge_scores)
    
    print(f"\n{'='*50}")
    print(f"Average BLEU: {avg_bleu:.3f}")
    print(f"Average ROUGE-L: {avg_rouge:.3f}")
    print(f"{'='*50}")
    
    return avg_bleu, avg_rouge


def compare_models(base_model_path, finetuned_model_path):
    """
    Compare base model vs fine-tuned model
    """
    print("\n" + "="*50)
    print("COMPARING BASE vs FINE-TUNED MODEL")
    print("="*50)
    
    # Load models
    print("\nLoading base model...")
    base_tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    print("Loading fine-tuned model...")
    ft_tokenizer = AutoTokenizer.from_pretrained(finetuned_model_path)
    ft_model = AutoModelForCausalLM.from_pretrained(
        finetuned_model_path,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    # Prepare test data
    dataset = load_dataset("timdettmers/openassistant-guanaco", split="train")
    test_texts = [dataset[i]['text'] for i in range(min(50, len(dataset)))]
    
    # Test prompts with references
    test_prompts = [
        ("What is Python?", "Python is a high-level programming language known for its simplicity and readability."),
        ("Explain machine learning.", "Machine learning is a subset of AI that enables systems to learn from data."),
        ("How do you make coffee?", "To make coffee, you need coffee beans, water, and a brewing method like a coffee maker."),
    ]
    
    # Evaluate base model
    print("\n[BASE MODEL EVALUATION]")
    base_perplexity = calculate_perplexity(base_model, base_tokenizer, test_texts[:20])
    base_bleu, base_rouge = evaluate_generation_quality(base_model, base_tokenizer, test_prompts)
    
    # Evaluate fine-tuned model
    print("\n[FINE-TUNED MODEL EVALUATION]")
    ft_perplexity = calculate_perplexity(ft_model, ft_tokenizer, test_texts[:20])
    ft_bleu, ft_rouge = evaluate_generation_quality(ft_model, ft_tokenizer, test_prompts)
    
    # Print comparison
    print("\n" + "="*50)
    print("FINAL COMPARISON")
    print("="*50)
    print(f"{'Metric':<20} | {'Base Model':<15} | {'Fine-Tuned':<15} | {'Improvement':<15}")
    print("-" * 70)
    print(f"{'Perplexity':<20} | {base_perplexity:<15.2f} | {ft_perplexity:<15.2f} | {((base_perplexity - ft_perplexity) / base_perplexity * 100):<15.1f}%")
    print(f"{'BLEU Score':<20} | {base_bleu:<15.3f} | {ft_bleu:<15.3f} | {((ft_bleu - base_bleu) / max(base_bleu, 0.001) * 100):<15.1f}%")
    print(f"{'ROUGE-L Score':<20} | {base_rouge:<15.3f} | {ft_rouge:<15.3f} | {((ft_rouge - base_rouge) / max(base_rouge, 0.001) * 100):<15.1f}%")
    print("="*50)
    
    return {
        'base': {'perplexity': base_perplexity, 'bleu': base_bleu, 'rouge': base_rouge},
        'finetuned': {'perplexity': ft_perplexity, 'bleu': ft_bleu, 'rouge': ft_rouge}
    }


if __name__ == "__main__":
    # Compare models
    results = compare_models(
        base_model_path="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        finetuned_model_path="./tinyllama-finetuned"
    )