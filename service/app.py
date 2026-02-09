import os
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# --- CONFIGURATION ---
BASE_MODEL = "unsloth/llama-3-8b-Instruct-bnb-4bit"
ADAPTER_REPO = os.environ.get("ADAPTER_REPO", "Akshit-ja/cricket-llama3-adapter")

app = FastAPI(title='Cricket Inference Service', version='0.1.0')

model = None
tokenizer = None

class InferRequest(BaseModel):
    prompt: str
    max_tokens: int = 100
    temperature: float = 0.7

@app.on_event("startup")
async def startup_event():
    global model, tokenizer
    print(f"Loading Base Model: {BASE_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"Loading Adapter: {ADAPTER_REPO}...")
    hf_token = os.environ.get("HF_TOKEN")
    model = PeftModel.from_pretrained(base_model, ADAPTER_REPO, token=hf_token)
    print("Model loaded successfully!")

@app.get('/healthz')
def health():
    return {'status': 'ok'}

@app.get('/readyz')
def ready():
    if model is not None:
        return {'ready': True}
    raise HTTPException(status_code=503, detail="Model not initialized")

@app.post('/infer')
def infer(req: InferRequest):
    if not req.prompt:
        raise HTTPException(status_code=400, detail='Prompt required')
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    try:
        formatted_prompt = f"<|user|>\n{req.prompt}<|end_header_id|>\n<|assistant|>\n"
        inputs = tokenizer(formatted_prompt, return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=req.max_tokens,
                temperature=req.temperature,
                do_sample=True
            )
        response_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        if "<|assistant|>" in response_text:
            answer = response_text.split("<|assistant|>")[-1].strip()
        else:
            answer = response_text.replace(formatted_prompt, "").strip()

        return {'answer': answer}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)