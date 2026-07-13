# LegalBench Agent

Fine-tuning Qwen2.5-7B-Instruct on legal reasoning tasks from Stanford's [LegalBench](https://hazyresearch.stanford.edu/legalbench/) benchmark, using LoRA and Direct Preference Optimization (DPO).

## What this does

Legal reasoning tasks (contract clause classification, statutory interpretation, corporate lobbying prediction) need precise, consistent judgment, not fluent generation. This project fine-tunes a 7B open-weight model on preference pairs drawn from LegalBench so it learns to prefer the legally correct answer over a plausible-sounding wrong one, rather than just imitating a single reference completion the way standard SFT would.

## Tasks covered

The training data spans four LegalBench tasks:

| Task | Description | # Examples (train) |
|---|---|---|
| `corporate_lobbying` | Predict whether a company would lobby in support of a given bill, based on its business description and the bill summary | 389 |
| `cuad_governing_law` | Identify the governing law clause in a commercial contract | 717 |
| `contract_nli_confidentiality_of_agreement` | Natural language inference over confidentiality clauses | 75 |
| `contract_qa` | Question answering over contract text | 67 |

**Data split:** 1,248 train / 156 validation / 156 test examples, each formatted as a `(prompt, chosen, rejected)` preference triple for DPO.

## Method

- **Base model:** Qwen2.5-7B-Instruct
- **Quantization:** 4-bit (NF4, double quant) via `bitsandbytes`, so the 7B model fits comfortably on a single A10G
- **Fine-tuning:** LoRA (rank 16, alpha 32, dropout 0.05) on the attention projections (`q_proj`, `v_proj`, `k_proj`, `o_proj`)
- **Training objective:** DPO via `trl`'s `DPOTrainer`, 3 epochs, effective batch size 8 (2 per device x 4 gradient accumulation steps), learning rate 2e-4, beta 0.1
- **Infra:** Training job runs as a [Modal](https://modal.com/) function on an A10G GPU, with data and the resulting LoRA adapter persisted to a Modal volume, and run metrics logged to Weights & Biases

## Repo structure

```
.
├── data/            # LegalBench source data
├── train.json        # 1,248 preference-pair training examples
├── val.json           # 156 validation examples
├── test.json           # 156 held-out test examples
└── train.py             # Modal training entrypoint (LoRA + DPO fine-tuning)
```

## Running it

This is set up to train on [Modal](https://modal.com/), so no local GPU is required.

```bash
pip install modal
modal setup                     # authenticate
modal run train.py              # kicks off the remote A10G training job
```

You'll need a Modal `wandb-secret` configured with your Weights & Biases API key, since the script logs training runs there.

The resulting LoRA adapter is saved to the `legalbench-data` Modal volume at `/data/data/legalbench-lora` once training completes.

## Why LoRA + DPO instead of full fine-tuning or plain SFT

- **LoRA** keeps the trainable parameter count small enough to fine-tune a 7B model on a single consumer-class A10G, instead of needing multi-GPU full fine-tuning.
- **DPO** directly optimizes on which of two answers is preferred, which maps naturally onto legal tasks where there's often one correct classification and several tempting-but-wrong ones, and avoids the extra complexity of training a separate reward model that RLHF would require.

## Status

Training pipeline is functional and has been run end-to-end on the full dataset. Next steps: expand task coverage beyond the current four LegalBench tasks, and add an evaluation script benchmarking the fine-tuned adapter against baseline API models on accuracy, cost, and latency.
