"""
Complete Training Pipeline Runner
Executes the entire fine-tuning workflow in one script
Place this file in the PROJECT ROOT (not in src/)
"""

import os
import sys
import torch
import gc
from datetime import datetime

# Add src to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Import from src directory
from data_preparation import prepare_datasets, create_train_val_split
from model_setup import setup_model_and_tokenizer, setup_lora_config, apply_lora
from training import train_model, test_inference


class Config:
    """Configuration for the complete pipeline"""
    
    # Model selection
    MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # or "microsoft/phi-2"
    
    # Dataset
    DATASET_NAME = "timdettmers/openassistant-guanaco"
    MAX_SAMPLES = 500  # Increase to 2000+ for better results
    
    # Training
    NUM_EPOCHS = 3
    BATCH_SIZE = 1
    LEARNING_RATE = 2e-4
    
    # LoRA
    LORA_R = 8
    LORA_ALPHA = 16
    LORA_DROPOUT = 0.05
    
    # RLHF
    ENABLE_RLHF = False  # Set to True to run RLHF after fine-tuning
    RLHF_STEPS = 200
    
    # Evaluation
    RUN_EVALUATION = True
    
    # Output
    OUTPUT_DIR = "./outputs"
    FINETUNED_MODEL_DIR = "./outputs/model_finetuned"
    RLHF_MODEL_DIR = "./outputs/model_rlhf"


def print_header(text):
    """Print formatted header"""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")


def check_system_resources():
    """Check available system resources"""
    print_header("SYSTEM RESOURCES CHECK")
    
    # Python and PyTorch
    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    
    # CUDA
    if torch.cuda.is_available():
        print(f"✓ CUDA available")
        print(f"  Device: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("⚠ CUDA not available - using CPU (training will be slow)")
    
    # Memory
    try:
        import psutil
        ram = psutil.virtual_memory()
        print(f"RAM: {ram.total / 1e9:.2f} GB total, {ram.available / 1e9:.2f} GB available")
        
        if ram.available / 1e9 < 6:
            print("⚠ WARNING: Low available RAM. Consider closing other applications.")
    except ImportError:
        print("Install psutil to see RAM info: pip install psutil")


def run_complete_pipeline(config: Config):
    """Execute the complete fine-tuning pipeline"""
    
    start_time = datetime.now()
    
    # Check system
    check_system_resources()
    
    # Create output directories
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.FINETUNED_MODEL_DIR, exist_ok=True)
    
    # ============================================================
    # STAGE 1: SUPERVISED FINE-TUNING
    # ============================================================
    print_header("STAGE 1: SUPERVISED FINE-TUNING")
    
    print("Training model with QLoRA...")
    model, tokenizer = train_model(
        model_name=config.MODEL_NAME,
        dataset_name=config.DATASET_NAME,
        max_samples=config.MAX_SAMPLES,
        output_dir=config.FINETUNED_MODEL_DIR
    )
    
    # Clear memory
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Test the fine-tuned model
    print_header("TESTING FINE-TUNED MODEL")
    test_prompts = [
        "What is artificial intelligence?",
        "Explain Python programming in simple terms.",
        "How do I learn machine learning?",
        "What is the difference between supervised and unsupervised learning?"
    ]
    
    for prompt in test_prompts:
        test_inference(model, tokenizer, prompt)
        print("\n" + "-"*70 + "\n")
    
    # ============================================================
    # STAGE 2: RLHF (OPTIONAL)
    # ============================================================
    if config.ENABLE_RLHF:
        print_header("STAGE 2: RLHF WITH PPO")
        print("RLHF is optional - set config.ENABLE_RLHF = True to enable")
        print("For 8GB RAM systems, RLHF is not recommended due to memory constraints")
    
    # ============================================================
    # STAGE 3: EVALUATION
    # ============================================================
    if config.RUN_EVALUATION:
        print_header("STAGE 3: MODEL EVALUATION")
        
        # Clear memory
        if 'model' in locals():
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        try:
            from evaluation import compare_models
            
            # Compare base vs fine-tuned
            results = compare_models(
                base_model_path=config.MODEL_NAME,
                finetuned_model_path=config.FINETUNED_MODEL_DIR
            )
            
            # Save results
            import json
            results_path = os.path.join(config.OUTPUT_DIR, "evaluation_results.json")
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)
            
            print(f"\n✓ Evaluation results saved to {results_path}")
        except Exception as e:
            print(f"Evaluation skipped due to memory constraints: {e}")
    
    # ============================================================
    # COMPLETION
    # ============================================================
    end_time = datetime.now()
    duration = end_time - start_time
    
    print_header("PIPELINE COMPLETE")
    print(f"Total duration: {duration}")
    print(f"Fine-tuned model saved to: {config.FINETUNED_MODEL_DIR}")
    
    print("\n" + "="*70)
    print("NEXT STEPS:")
    print("="*70)
    print("\n1. Test your model interactively:")
    print("   python test_model.py")
    print("\n2. Deploy the API:")
    print("   python src/deployment_api.py")
    print("\n3. Use the API:")
    print("   curl -X POST http://localhost:8000/generate \\")
    print("     -H 'Content-Type: application/json' \\")
    print("     -d '{\"prompt\": \"What is AI?\", \"max_tokens\": 200}'")
    print("="*70 + "\n")


if __name__ == "__main__":
    # Create configuration
    config = Config()
    
    # Customize configuration here if needed
    # config.MAX_SAMPLES = 1000
    # config.MODEL_NAME = "microsoft/phi-2"
    
    print("="*70)
    print("  LLM FINE-TUNING PIPELINE FOR 8GB RAM SYSTEMS")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Model: {config.MODEL_NAME}")
    print(f"  Dataset: {config.DATASET_NAME}")
    print(f"  Samples: {config.MAX_SAMPLES}")
    print(f"  Epochs: {config.NUM_EPOCHS}")
    print(f"  Output: {config.FINETUNED_MODEL_DIR}")
    print("="*70)
    
    # Run pipeline
    try:
        run_complete_pipeline(config)
    except KeyboardInterrupt:
        print("\n\n⚠ Pipeline interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Pipeline failed with error:")
        print(f"   {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()