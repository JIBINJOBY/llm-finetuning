"""
Interactive Model Testing Script
Place this in the PROJECT ROOT
Run: python test_model.py
"""

import os
import sys
import torch

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from transformers import AutoTokenizer, AutoModelForCausalLM


def load_finetuned_model(model_path="./outputs/model_finetuned"):
    """Load the fine-tuned model"""
    print(f"Loading model from {model_path}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    
    model.eval()
    print("✓ Model loaded successfully!\n")
    
    return model, tokenizer


def generate_response(model, tokenizer, prompt, max_tokens=256):
    """Generate response for a prompt"""
    
    # Format prompt
    formatted_prompt = f"### Instruction:\n{prompt}\n\n### Response:\n"
    
    # Tokenize
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    # Decode
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = response.split("### Response:")[-1].strip()
    
    return response


def interactive_mode(model, tokenizer):
    """Interactive chat with the model"""
    print("="*70)
    print("  INTERACTIVE MODEL TESTING")
    print("="*70)
    print("\nType your questions below. Commands:")
    print("  'quit' or 'exit' - Exit the program")
    print("  'clear' - Clear screen")
    print("="*70 + "\n")
    
    while True:
        try:
            # Get user input
            prompt = input("\n🤔 You: ").strip()
            
            if not prompt:
                continue
            
            # Handle commands
            if prompt.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if prompt.lower() == 'clear':
                os.system('cls' if os.name == 'nt' else 'clear')
                continue
            
            # Generate response
            print("\n🤖 AI: ", end="", flush=True)
            response = generate_response(model, tokenizer, prompt)
            print(response)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


def batch_test_mode(model, tokenizer):
    """Test with predefined prompts"""
    print("="*70)
    print("  BATCH TESTING MODE")
    print("="*70 + "\n")
    
    test_prompts = [
        "What is machine learning?",
        "Explain Python programming in simple terms.",
        "How do neural networks work?",
        "What is the difference between AI and ML?",
        "How do I start learning data science?",
    ]
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\n[Test {i}/{len(test_prompts)}]")
        print(f"🤔 Prompt: {prompt}")
        print(f"🤖 Response: ", end="", flush=True)
        
        response = generate_response(model, tokenizer, prompt, max_tokens=150)
        print(response)
        print("\n" + "-"*70)


def main():
    """Main function"""
    # Load model
    model, tokenizer = load_finetuned_model()
    
    # Choose mode
    print("Select mode:")
    print("1. Interactive mode (chat with the model)")
    print("2. Batch test mode (test with predefined prompts)")
    print("3. Single prompt test")
    
    choice = input("\nEnter choice (1/2/3): ").strip()
    
    if choice == "1":
        interactive_mode(model, tokenizer)
    elif choice == "2":
        batch_test_mode(model, tokenizer)
    elif choice == "3":
        prompt = input("\nEnter your prompt: ").strip()
        if prompt:
            print(f"\n🤖 Response:")
            response = generate_response(model, tokenizer, prompt)
            print(response)
    else:
        print("Invalid choice. Running interactive mode by default.")
        interactive_mode(model, tokenizer)


if __name__ == "__main__":
    main()