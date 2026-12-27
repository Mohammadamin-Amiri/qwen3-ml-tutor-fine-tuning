# Qwen3 ML Tutor

An independent portfolio experiment in teaching **Qwen3-0.6B** to give concise explanations of machine learning concepts. The [notebook](notebooks/qwen3_ml_tutor.ipynb) trains a small LoRA adapter, compares answers with the adapter switched off and on, and offers an optional local Gradio interface.

**Scope** | Source and documentation only. The original dataset, trained adapter, tokenizer, checkpoints and model weights are excluded. This is a local demonstration with no production deployment or user study.

## Historical training results

The original saved Colab training table recorded 69 optimizer steps across three epochs on a Tesla T4. These figures come from that run. The cleaned notebook contains no saved outputs and has not been retrained.

| Epoch | Logged training loss | Validation loss | Validation mean token accuracy |
| ---: | ---: | ---: | ---: |
| 1 | 1.224253 | 1.196102 | 75.91% |
| 2 | 1.067224 | 1.130396 | 77.01% |
| 3 | 0.990409 | 1.116577 | 77.00% |

Validation loss decreased each epoch. Token accuracy was nearly unchanged after epoch two. Full-sequence scoring includes the prompt, so these numbers cannot establish factual accuracy or teaching quality. There was no independent test set or recorded base-model validation loss.

### Qualitative comparisons

In the five saved paired examples, responses averaged 80.2 whitespace-separated words with LoRA disabled and 27.0 with it enabled. Both used the same tutor instruction, greedy decoding and a 120-token generation limit. Four questions appeared verbatim in the 200-record corpus. The historical notebook also tried five paraphrases and one unrelated question without a scoring rubric. Some explanations were incomplete. These examples support a narrow observation about brevity.

The cleaned comparison uses fresh wording on the same topics. It does not reproduce the historical word counts. Check explanations for correctness before relying on them.

## Method

| Component | Configuration |
| --- | --- |
| Backbone | `Qwen/Qwen3-0.6B`, causal LM, FP16, automatic device mapping |
| Adaptation | PEFT LoRA on `q_proj`, `k_proj`, `v_proj`, `o_proj`, rank 8, alpha 16, dropout 0.05, no bias |
| Trainable parameters | 2,293,760 of 598,343,680 including adapters (0.3834%) |
| Input | Chat template with thinking disabled, system/user/assistant turns |
| Split | 180 training and 20 validation examples, shuffled with seed 42 |
| Objective | TRL SFTTrainer, full-sequence negative log-likelihood, maximum 128 tokens |
| Optimization | 3 epochs, learning rate 2e-4, train/eval batch 4 per device, accumulation 2 (effective training batch 8 on one GPU) |
| Logging | Every 5 steps, validation and checkpointing each epoch, external reporting disabled |

## Run locally

Use Python 3.13 as in the saved runtime. Start in this directory. The offline check uses Python, pip and Git only.

```sh
python tools/validate.py
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. For the historical CUDA 12.8 build on a compatible NVIDIA system, install PyTorch first.

```sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python tools/validate.py
python -m jupyterlab notebooks/qwen3_ml_tutor.ipynb
```

The [manifest](requirements.txt) pins the five logged core versions. Additional tools have no recorded versions. TorchAO was installed experimentally and produced extension warnings. The workflow uses standard FP16 LoRA and has no direct TorchAO dependency.

### Notebook settings

Restart the kernel and run all cells after each change of mode.

1. **Inspect** with `MODE = "inspect"` (default). Check local paths without loading ML libraries, contacting the Hub or starting a server.
2. **Prepare** a locally authorized JSON file using the [data guide](data/README.md). Select a model commit in `REVISION` for repeatable runs. Keep `LOCAL_ONLY = True` for cached files. Setting it to `False` allows the library to retrieve the base model and tokenizer from the Hub.
3. **Train** with `MODE = "train"` on CUDA. Choose a new `RUN_DIR` for each run. The notebook refuses to overwrite an existing run. Checkpoints and the final adapter are written under `outputs/run-01/` by default.
4. **Reload** with `MODE = "load"` and point `ADAPTER` at a compatible local PEFT export. Use the same base revision and unchanged base tokenizer. This mode skips dataset loading and training.
5. **Compare** in either active mode. The notebook toggles the adapter on the same model. Set `LAUNCH_UI = True` to open a loopback-only Gradio textbox with a 150-token limit and sharing disabled.

The original base revision, complete environment and data rights were not recorded. Exact replication is unavailable. For a new run, retain the model revision, data checksum, GPU details, resolved package versions and metrics privately. Clear outputs and rerun validation before sharing.

## Release boundaries

Read the [third-party notices](docs/THIRD_PARTY_NOTICES.md) before reuse. No code license has been selected. Original data provenance and adapter redistribution rights remain unresolved. Keep private materials outside the release. Git ignore patterns do not protect files already tracked or explicitly force-added.
