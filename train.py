import modal

app = modal.App("legalbench-training")

image = modal.Image.debian_slim().pip_install(
    "transformers",
    "peft",
    "trl",
    "bitsandbytes",
    "accelerate",
    "wandb",
    "datasets",
    "torch",
)

volume = modal.Volume.from_name("legalbench-data")

@app.function(
    gpu="A10G",
    image=image,
    timeout=7200,
    volumes={"/data": volume},
    secrets=[modal.Secret.from_name("wandb-secret")],
)
def train():
    import torch
    import json
    import wandb
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, TaskType
    from trl import DPOTrainer, DPOConfig
    from datasets import Dataset

    # Load data
    with open("/data/data/train.json") as f:
        train_data = json.load(f)
    with open("/data/data/val.json") as f:
        val_data = json.load(f)

    print(f"Train: {len(train_data)} | Val: {len(val_data)}")

    # Load model
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct",
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    print(f"Model loaded: {model.num_parameters():,} params")

    # LoRA
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Format data
    def format_for_dpo(samples):
        return Dataset.from_list([
            {"prompt": s["prompt"], "chosen": s["chosen"], "rejected": s["rejected"]}
            for s in samples
        ])

    train_dataset = format_for_dpo(train_data)
    val_dataset = format_for_dpo(val_data)

    # Train
    wandb.init(project="legalbench-agent", name="qwen-7b-lora-dpo-v1")

    dpo_config = DPOConfig(
        output_dir="/results/legalbench-lora",
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        beta=0.1,
        logging_steps=10,
        eval_strategy="no",
        save_strategy="epoch",
        report_to="wandb",
        bf16=True,
        fp16=False,
        remove_unused_columns=False,
        max_length=512,
    )

    trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
    )

    trainer.train()
    print("Training complete!")

    # Save adapter to volume
    model.save_pretrained("/data/data/legalbench-lora")
    tokenizer.save_pretrained("/data/data/legalbench-lora")
    print("Adapter saved to /data/data/legalbench-lora")

@app.local_entrypoint()
def main():
    train.remote()