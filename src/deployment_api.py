"""
FastAPI Deployment for Fine-Tuned Model
Production-ready API with streaming support
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
from threading import Thread
import uvicorn
import json

app = FastAPI(title="LLM Fine-Tuned API", version="1.0")

# Global variables for model and tokenizer
model = None
tokenizer = None
device = None


class GenerationRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    stream: bool = False


class GenerationResponse(BaseModel):
    text: str
    tokens_generated: int


def load_model(model_path: str = "./tinyllama-finetuned"):
    """Load model and tokenizer"""
    global model, tokenizer, device
    
    print(f"Loading model from {model_path}...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    
    model.eval()
    print(f"✓ Model loaded successfully on {device}")


@app.on_event("startup")
async def startup_event():
    """Initialize model on startup"""
    load_model()


@app.get("/")
async def root():
    """API health check"""
    return {
        "status": "running",
        "model": "fine-tuned-llm",
        "version": "1.0",
        "device": str(device)
    }


@app.post("/generate", response_model=GenerationResponse)
async def generate(request: GenerationRequest):
    """Generate text completion (non-streaming)"""
    
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Format prompt
    formatted_prompt = f"### Instruction:\n{request.prompt}\n\n### Response:\n"
    
    # Tokenize
    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    # Decode
    response_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response_text = response_text.split("### Response:")[-1].strip()
    
    tokens_generated = outputs[0].size(0) - inputs['input_ids'].size(1)
    
    return GenerationResponse(
        text=response_text,
        tokens_generated=tokens_generated
    )


@app.post("/generate/stream")
async def generate_stream(request: GenerationRequest):
    """Generate text with streaming response"""
    
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    async def stream_generator():
        # Format prompt
        formatted_prompt = f"### Instruction:\n{request.prompt}\n\n### Response:\n"
        
        # Tokenize
        inputs = tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(device)
        
        # Create streamer
        streamer = TextIteratorStreamer(tokenizer, skip_special_tokens=True)
        
        # Generation config
        generation_kwargs = {
            **inputs,
            "max_new_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "do_sample": True,
            "pad_token_id": tokenizer.eos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "streamer": streamer
        }
        
        # Start generation in thread
        thread = Thread(target=model.generate, kwargs=generation_kwargs)
        thread.start()
        
        # Stream tokens
        for text in streamer:
            if "### Response:" in text:
                text = text.split("### Response:")[-1]
            
            yield f"data: {json.dumps({'text': text})}\n\n"
        
        thread.join()
        yield "data: [DONE]\n\n"
    
    return StreamingResponse(
        stream_generator(),
        media_type="text/event-stream"
    )


@app.get("/model/info")
async def model_info():
    """Get model information"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": str(device),
        "dtype": str(model.dtype),
        "config": model.config.to_dict()
    }


if __name__ == "__main__":
    # Run the API
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )