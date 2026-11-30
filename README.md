# Evaluating LoRA Fine-Tuning for Tool-Call Reliability in Qwen3-1.7B

## The Problem
Small language models struggle to output structured API calls. According to the [Berkeley Function Calling Leaderboard (BFCL)](https://gorilla.cs.berkeley.edu/leaderboard.html), Qwen3-1.7B ranks 71st with only **28.41%** overall accuracy. It rambles inside `<think>` blocks and fails to format JSON.

## The Solution
We fine-tuned Qwen3-1.7B on the [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) dataset using Unsloth LoRA. 

This project evaluates whether LoRA fine-tuning improves structured tool-call generation by Qwen3-1.7B. It compares a base model with a fine-tuned model on 800 held-out prompts from xLAM, and includes notebooks for data preparation, evaluation, fine-tuning, and GGUF export.

This work was prepared by [Ayesha Saleem](https://www.linkedin.com/in/ayesha-saleem6/) for the [Qwen Local Hackathon 2026](https://luma.com/zymwkh7c), presented by [Qwen Pakistan](https://luma.com/qwenpakistan).

## Why this project

The [Berkeley Function Calling Leaderboard (BFCL)](https://gorilla.cs.berkeley.edu/leaderboard.html) screenshot included below shows Qwen3-1.7B with native function-calling support at rank 71 and 28.41% overall accuracy. It also reports 2.5% for Agentic Web Search, 6.02% for Agentic Memory, and 11% for Multi-Turn.

![Berkeley Function Calling Leaderboard screenshot showing the Qwen3-1.7B entry](assets/bfcl-leaderboard-qwen3-1.7b.png)

Screenshot credit: Berkeley Function Calling Leaderboard. The image is included for benchmark context; leaderboard figures are separate from this project's evaluation.

Those leaderboard figures describe a separate benchmark. The results below come from this project's evaluation on held-out examples from the xLAM dataset, so they should not be compared as if they were the same test.

## Results

The chart below compares the base model and the LoRA fine-tuned model on 800 unseen prompts. Values and percentage-point changes are shown to one decimal place, as in the chart.

| Metric             | Base model | Fine-tuned model |       Change |
| ------------------ | ---------: | ---------------: | -----------: |
| Parse rate         |      44.8% |            99.9% | +55.1 points |
| Tool-name accuracy |      40.6% |            97.1% | +56.5 points |
| Full call accuracy |      35.5% |            78.6% | +43.1 points |

![Bar chart comparing Qwen3-1.7B baseline and LoRA fine-tuned results on 800 unseen prompts](results/output.png)

In the notebook evaluation, parse rate counts prompts where at least one tool call could be extracted. Tool-name accuracy checks whether the predicted and expected tool names match. Full call accuracy checks whether both tool names and arguments match.

## What the notebooks do

1. [`part1_baseline.ipynb`](notebooks/part1_baseline.ipynb) loads the [Salesforce xLAM function-calling dataset](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), filters examples, creates train, validation, and evaluation splits, and measures the base model.
2. [`part2-finetune.ipynb`](notebooks/part2-finetune.ipynb) fine-tunes the model with Unsloth LoRA, evaluates it on 800 prompts, and creates the comparison chart. The notebook uses the first 4,000 training rows, a 500-row validation sample, 3 epochs, a learning rate of 0.0002, and a maximum sequence length of 4,096 tokens.
3. [`part3-qwen-adapter-download.ipynb`](notebooks/part3-qwen-adapter-download.ipynb) loads an adapter from a Kaggle input and exports a Q4_K_M GGUF file, then packages the export for download.

The dataset preparation notebook starts with 60,000 xLAM records. Its recorded run keeps 54,819 after filtering, caps the training split at 8,000 rows, and creates separate validation and evaluation splits. The fine-tuning notebook then uses 4,000 of those training rows.

The JSONL split files used in these experiments remain in the local `data/` folder and are not published in this repository. GitHub push protection flagged token-like text in some dataset prompts, so the files are excluded from Git and have not been modified. To reproduce the splits, access the [xLAM dataset](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), accept its access conditions, and run the data preparation notebook.

## Reproducibility

The data preparation, training, and evaluation pipeline is designed to be repeatable. Both models are evaluated under the same conditions.

### Fixed random seeds

Seed `42` is used for:

- Shuffling and the train/validation/evaluation split
- The 500-row validation sample and 800-row evaluation sample
- Training and LoRA initialization (`random_state=42`)

### Consistent evaluation

The base and fine-tuned models are evaluated on the same 800 held-out prompts, using the same system prompt, chat template, metric implementation, and greedy decoding with a 256-token limit.

### Recorded artifacts and environment

The notebooks save split statistics and SHA-256 hashes of the split files, training logs and metrics, and raw outputs from both evaluations. Evaluation metrics and outputs are available in the [evaluation run files](https://drive.google.com/drive/folders/13GnNL5NhrD6UlPU-ViI6CWYM4xSVnMJj?usp=sharing).

Key package versions are pinned, including `datasets==4.3.0`, `transformers==4.57.6`, and `trl==0.22.2`. The notebooks also report the Unsloth, PyTorch, and GPU versions used.

For notebook order and instructions to rerun the pipeline, see [What the notebooks do](#what-the-notebooks-do) and [Running the notebooks](#running-the-notebooks).

> **Reproducibility note:** Fixed seeds and pinned packages make the workflow easier to repeat, but do not guarantee bit-for-bit identical results across different GPUs, drivers, or software environments. For the closest comparison, use the same data files, package versions, hardware, and settings, and verify the saved SHA-256 hashes.

## Running the notebooks

These notebooks were written for hosted Linux GPU environments, with paths and setup cells for Google Colab or Kaggle. They are not configured as a local, one-command training pipeline. Before running them:

1. Open a compatible GPU notebook environment.
2. Install a PyTorch build compatible with that environment's CUDA runtime.
3. Review the notebook setup cells and update dataset, adapter, and output paths for your account.
4. Run the notebooks in order. The adapter export notebook requires a trained adapter to be available as a Kaggle input.

The root `requirements.txt` lists Python packages used by the notebooks. The notebooks also contain environment-specific install commands, which may need to take precedence if versions conflict.

## Repository layout

```text
qween/
├── assets/
│   └── bfcl-leaderboard-qwen3-1.7b.png
├── notebooks/
│   ├── part1_baseline.ipynb
│   ├── part2-finetune.ipynb
│   └── part3-qwen-adapter-download.ipynb
├── results/
│   └── output.png
├── .gitignore
├── README.md
└── requirements.txt
```

Model weights, adapters, checkpoints, and GGUF exports are not included in this repository.

## References and credits

- **Fine-tuned Model:** [qwen3-1.7b-toolcall-lora-gguf](https://huggingface.co/AyshSaleem/qwen3-1.7b-toolcall-lora-gguf)
- **Base model:** [Qwen3-1.7B model card](https://huggingface.co/Qwen/Qwen3-1.7B). The notebooks load the [Unsloth 4-bit checkpoint](https://huggingface.co/unsloth/Qwen3-1.7B-unsloth-bnb-4bit).
- **Training data:** [Salesforce xLAM Function Calling 60k dataset](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k). The dataset card links to the [APIGen paper](https://arxiv.org/abs/2406.18518), which describes its data generation and verification pipeline.
- **Fine-tuning method:** LoRA, introduced in [Hu et al. (2021)](https://arxiv.org/abs/2106.09685), using the [Unsloth library](https://github.com/unslothai/unsloth).
- **Benchmark context and screenshot:** [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html). The screenshot is a visual reference; it is not the source of this project's measured results.
- **Hackathon:** [Qwen Local Hackathon 2026](https://luma.com/zymwkh7c), presented by [Qwen Pakistan](https://luma.com/qwenpakistan).
- **Results chart:** `results/output.png` was generated from this project's notebook evaluation.
- **Evaluation run files (metrics and outputs):** [Evaluation run files (metrics and outputs)](https://drive.google.com/drive/folders/13GnNL5NhrD6UlPU-ViI6CWYM4xSVnMJj?usp=sharing)

Check the licenses and redistribution terms for the dataset, base model, and any model artifacts before publishing them.
