# Cross-Cultural Meme Detection

Multimodal research code for classifying memes into culture-specific misogyny labels using an image encoder, a multilingual text encoder, and a cross-attention fusion head. The model predicts three binary targets per meme:

- Indian culture label
- Irish culture label
- Chinese culture label

The project is designed as a compact research pipeline with separate scripts for data loading, training, evaluation, metric computation, and weak-label generation.

## Overview

The core idea is to combine the visual content of a meme with its transcription and let the model learn whether the meme is considered misogynistic under each target cultural lens. Missing labels are supported during training, so the same sample can contribute to one, two, or all three culture heads depending on what annotations are available.

At a high level, the system works like this:

```mermaid
flowchart LR
    A[Memes + transcripts] --> B[Dataset loader]
    B --> C[Image processor + tokenizer]
    C --> D[SigLIP image encoder]
    C --> E[XLM-R text encoder]
    D --> F[Cross-attention fusion]
    E --> F
    F --> G[Shared representation]
    G --> H1[Indian head]
    G --> H2[Irish head]
    G --> H3[Chinese head]
    H1 --> I[Binary logits]
    H2 --> I
    H3 --> I
```

## What This Repository Contains

The repository is organized around a small number of focused scripts:

- `model.py` defines the multimodal model and the masked multi-label loss.
- `encoders.py` wraps the pretrained SigLIP and XLM-R backbones.
- `fusion.py` builds the learnable cross-attention fusion stack.
- `dataset.py` loads meme images, transcripts, and labels, and computes class weights.
- `colate.py` builds batches by processing images and tokenizing text.
- `train.py` runs three-stage training with staged freezing and checkpointing.
- `evaluate.py` loads a checkpoint and reports evaluation metrics.
- `metrics.py` computes F1, precision, recall, accuracy, AUC, and macro F1.
- `generate_labels.py` uses an ensemble of vision-language models to create weak labels.
- `config.yaml` stores the model, data, training, loss, and output settings.

## Model Architecture

The model follows a straightforward multimodal design:

1. The meme image is passed through a SigLIP vision encoder.
2. The meme transcript is passed through XLM-R.
3. Image tokens and text tokens are projected into a common fusion space.
4. A learnable `[CLS]` token is prepended and processed through multiple transformer fusion blocks.
5. The final shared vector is sent to three independent binary classification heads.

### Encoders

- **SigLIP**: `google/siglip-so400m-patch14-384`
- **Text encoder**: `xlm-roberta-base`

The encoders return token embeddings rather than pooled features, so the fusion module can attend over both modalities directly.

### Fusion Module

The fusion block uses:

- learnable projections for image and text tokens,
- a learnable `[CLS]` token,
- stacked multi-head self-attention blocks,
- a final projection into a shared representation space.

The shared representation is then consumed by three culture heads, one for each target label.

### Output Heads

Each culture head is a small MLP that produces a single logit. The model does **not** apply sigmoid during the forward pass; instead, it uses `BCEWithLogitsLoss`, which is numerically stable and combines the sigmoid operation with binary cross-entropy internally.

## Training Strategy

Training is staged to keep the optimization stable:

- **Stage 1**: freeze the encoders and train the fusion stack plus the classification heads.
- **Stage 2**: keep encoders frozen and continue training with a lower learning rate.
- **Stage 3**: unfreeze the last few encoder blocks and fine-tune the full model at a very low learning rate.

This approach gives the model a chance to learn a robust multimodal decision layer before adjusting the large pretrained backbones.

### Loss Handling

The loss is computed per culture using `BCEWithLogitsLoss`, with two important behaviors:

- Missing labels are masked out and do not contribute to the loss.
- Positive-class weighting can be used to compensate for class imbalance.

That makes the training loop suitable for partially annotated datasets where some memes only have a subset of the culture-specific labels.

## Evaluation Metrics

The evaluation code reports the following metrics for each culture:

- F1-score
- Precision
- Recall
- Accuracy
- ROC AUC

It also reports a **macro F1** score, computed as the average of the per-culture F1 values.

### How predictions are thresholded

The scripts treat a raw logit greater than `0.0` as a positive prediction, which is equivalent to using a probability threshold of `0.5` after sigmoid.

### What the metrics mean here

- **F1-score** is the main score to watch when the positive class is imbalanced.
- **Accuracy** is useful for an intuitive read of correctness, but it can be misleading when the classes are uneven.
- **Precision** tells you how many predicted misogyny cases were actually correct.
- **Recall** tells you how many true misogyny cases were recovered.
- **AUC** measures ranking quality across thresholds.

Because the project supports missing labels, metrics are only computed on rows where that culture label is present.

## Data Format

The dataset logic expects each meme record to provide:

- a unique image identifier,
- a transcript or OCR text field,
- one binary label column per culture, when available.

The loader normalizes labels into a consistent 0/1 format and treats missing or unknown values as absent rather than forcing them into the loss.

The dataset also looks for image files by ID and falls back across common extensions such as `.jpg`, `.jpeg`, `.png`, and `.webp`.

## Repository Structure

```text
Cross-Cultural-Meme-Detection/
	colate.py
	config.yaml
	dataset.py
	encoders.py
	evaluate.py
	fusion.py
	generate_labels.py
	metrics.py
	model.py
	requirements.txt
	train.py
```

## Installation

Create and activate a Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

The project depends on PyTorch, Hugging Face Transformers, scikit-learn, pandas, Pillow, NumPy, gdown, and PyYAML.

## Configuration

The main settings live in `config.yaml`. The most important groups are:

- **Data**: dataset root, CSV names, image directory, and file extension fallback.
- **Labels**: the target cultures and how string labels map to positive/negative classes.
- **Model**: pretrained backbone names, token limits, fusion depth, attention heads, dropout, and shared dimension.
- **Training**: random seed, batch size, workers, staged epoch counts, learning rates, warmup, weight decay, gradient clipping, and mixed precision.
- **Output**: checkpoint directory, logging interval, evaluation frequency, and best-metric selection.

If you adapt the project to a new dataset, this is the file you will usually update first.

## Training

Run training from the repository root:

```bash
python train.py --config config.yaml
```

You can also train a single stage:

```bash
python train.py --config config.yaml --stage 1
python train.py --config config.yaml --stage 2
python train.py --config config.yaml --stage 3
```

To resume from a checkpoint:

```bash
python train.py --config config.yaml --resume checkpoints/stage1/best.pt
```

### Training outputs

The training script writes checkpoints under stage-specific folders, typically:

- `checkpoints/stage1/best.pt`
- `checkpoints/stage1/last.pt`
- `checkpoints/stage2/best.pt`
- `checkpoints/stage2/last.pt`
- `checkpoints/stage3/best.pt`
- `checkpoints/stage3/last.pt`

The `best.pt` checkpoint is selected by the metric configured in the output settings.

## Evaluation

Evaluate a checkpoint on the development or test split:

```bash
python evaluate.py --config config.yaml --checkpoint checkpoints/stage2/best.pt --split dev
```

To save predictions alongside the metrics:

```bash
python evaluate.py --config config.yaml --checkpoint checkpoints/stage2/best.pt --split test --output predictions.json
```

The saved JSON contains both the aggregate metrics and the per-sample predictions.

## Weak Label Generation

`generate_labels.py` provides an ensemble labeling workflow based on multiple open-weight vision-language models. It uses majority voting across models to create culture-specific labels for memes when manual annotation is not available.

Typical usage:

```bash
python generate_labels.py --input data/train.csv --images data/images --output data/train_labelled.csv
```

The ensemble currently includes:

- LLaVA 1.5 7B
- Phi-3 Vision
- Qwen-VL Chat

This script is useful for bootstrapping weak supervision or creating larger training sets.

## Metric Definitions Used in the Code

The repository computes the following per culture:

- `culture_f1`
- `culture_precision`
- `culture_recall`
- `culture_accuracy`
- `culture_auc`

It also returns:

- `val_f1_macro`
- `val_loss`

If you are reporting results in a paper or project report, the macro F1 is the most concise single score, while the per-culture metrics show where the model is strong or weak.

## Practical Notes

- Use a GPU if possible. The encoders and the fusion stack are large enough that CPU training will be very slow.
- Mixed precision is enabled in the configuration and helps reduce memory usage on CUDA systems.
- Missing labels are expected and handled by masking, so you do not need a fully dense label matrix.
- The data loader is image-and-text based, so good OCR transcripts matter.

## Troubleshooting

If you see import errors mentioning module names such as `data`, `models`, or `utils`, verify that your local checkout matches the script layout expected by the code or adjust the imports to the files in this repository.

If the model cannot find an image, the dataset code falls back to a blank image placeholder and logs a warning.

If a label value is unfamiliar, it is treated as missing rather than forced into a binary class.

## Suggested Reporting Template

When summarizing results from this project, a clean results table usually includes:

- Indian F1 / Accuracy / AUC
- Irish F1 / Accuracy / AUC
- Chinese F1 / Accuracy / AUC
- Macro F1
- Validation loss

That combination captures both the per-culture behavior and the overall model quality.

## License

Add a license section here if you want to publish or share the repository externally.