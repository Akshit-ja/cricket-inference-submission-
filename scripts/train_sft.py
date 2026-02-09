import json
import glob
import os
import torch
from datasets import Dataset
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import FastLanguageModel

def train():
    # --- CONFIGURATION ---
    # Update this path if running locally
    base_path = "data" 
    model_name = "unsloth/llama-3-8b-Instruct-bnb-4bit"
    new_model_name = "cricket-llama3-adapter"
    output_dir = "outputs"

    print(f"--- STARTING TRAINING SCRIPT ---")
    
    # 1. LOAD MODEL
    max_seq_length = 2048
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = max_seq_length,
        dtype = None,
        load_in_4bit = True,
    )

    # 2. ADD LORA ADAPTERS
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj",],
        lora_alpha = 16,
        lora_dropout = 0,
        bias = "none",
        use_gradient_checkpointing = "unsloth", 
        random_state = 3407,
    )

    # 3. DATA PROCESSING (CONVERT RAW STATS TO Q&A)
    print(f"Scanning {base_path} for data...")
    all_data = []
    # Recursively find all JSON files
    json_files = glob.glob(f"{base_path}/**/*.json", recursive=True)

    for file_path in json_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)

            # Locate stats list
            items = []
            if "response" in raw_data and isinstance(raw_data["response"], dict):
                if "stats" in raw_data["response"]:
                    items = raw_data["response"]["stats"]
            
            if not items: continue

            # Generate Q&A
            for item in items:
                player_name = "Unknown Player"
                if "player" in item and "title" in item["player"]:
                    player_name = item["player"]["title"]
                elif "team" in item and "title" in item["team"]:
                     player_name = item["team"]["title"]
                else:
                    continue

                if "runs" in item:
                    all_data.append({
                        "question": f"How many runs did {player_name} score?",
                        "answer": f"{player_name} scored {item['runs']} runs."
                    })
                if "matches" in item:
                    all_data.append({
                        "question": f"How many matches did {player_name} play?",
                        "answer": f"{player_name} played {item['matches']} matches."
                    })
                if "average" in item:
                    all_data.append({
                        "question": f"What was the batting average of {player_name}?",
                        "answer": f"{player_name} had a batting average of {item['average']}."
                    })

        except Exception as e:
            pass

    print(f"Generated {len(all_data)} Q&A pairs.")
    if len(all_data) == 0:
        raise RuntimeError("No data found! Check data folder path.")

    # 4. CREATE DATASET
    dataset = Dataset.from_list(all_data)
    
    def formatting_prompts_func(examples):
        questions = examples["question"]
        answers = examples["answer"]
        texts = []
        for q, a in zip(questions, answers):
            texts.append(f"<|user|>\n{q}<|end_header_id|>\n<|assistant|>\n{a}<|end_header_id|>")
        return { "text": texts }

    dataset = dataset.map(formatting_prompts_func, batched = True)

    # 5. TRAIN
    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = dataset,
        dataset_text_field = "text",
        max_seq_length = max_seq_length,
        dataset_num_proc = 2,
        packing = False,
        args = TrainingArguments(
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4,
            warmup_steps = 5,
            max_steps = 60, 
            learning_rate = 2e-4,
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            logging_steps = 1,
            optim = "adamw_8bit",
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
            output_dir = output_dir,
        ),
    )

    trainer.train()
    
    # 6. SAVE
    print("Saving model...")
    model.save_pretrained(new_model_name)
    tokenizer.save_pretrained(new_model_name)
    print("Done!")

if __name__ == "__main__":
    train()