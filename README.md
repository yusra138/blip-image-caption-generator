# blip-image-caption-generator using BLIP and LoRA Fine-Tuning

## Project Overview

This project implements a fine-tuned image captioning system using the BLIP (Bootstrapped Language-Image Pre-training) architecture, adapted for the Flickr30k dataset.

The project uses Low-Rank Adaptation (LoRA) to fine-tune the model efficiently by training a limited number of additional parameters instead of updating the entire pretrained model.

Training is performed on Kaggle using GPU acceleration. After training, the LoRA weights are merged into the base BLIP model and deployed locally for image caption generation.

A Gradio-based graphical user interface allows users to upload images and receive the top five generated captions ranked using beam search scores.

## Project Objectives

- Develop an image captioning system using the BLIP architecture.
- Fine-tune a pretrained vision-language model using LoRA.
- Apply parameter-efficient training to reduce computational requirements.
- Generate descriptive captions for previously unseen images.
- Evaluate generated captions using standard NLP evaluation metrics.
- Develop an interactive Gradio interface for local inference.

## Dataset

**Dataset:** Flickr30k

Flickr30k is an image captioning dataset containing images paired with multiple human-written descriptions.

Each image has five reference captions, allowing generated captions to be evaluated against multiple descriptions.

### Dataset Preparation

- Loaded the Flickr30k dataset from Kaggle input.
- Parsed and processed reference captions.
- Converted captions to lowercase.
- Removed special characters.
- Verified the existence of corresponding image files.
- Split the dataset into training and validation sets.

## Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| BLIP | Image captioning architecture |
| LoRA | Parameter-efficient fine-tuning |
| Hugging Face Transformers | Pretrained model integration |
| Flickr30k | Image captioning dataset |
| Kaggle | GPU-based model training |
| Gradio | Interactive GUI |
| NLTK | Caption evaluation |
| BLEU, METEOR, ROUGE, CIDEr | Evaluation metrics |

## Model Architecture

The project uses the pretrained **BLIP-base image captioning model**:

`Salesforce/blip-image-captioning-base`

LoRA was implemented through a custom `LoraLinear` layer using PyTorch.

LoRA adapters were injected into the query and value projection layers of the text decoder's self-attention and cross-attention blocks.

This approach allows efficient fine-tuning while keeping the original pretrained model weights frozen.

## Methodology

### 1. Dataset Preparation

- Loaded Flickr30k images and captions.
- Parsed and normalized textual descriptions.
- Removed special characters and unnecessary formatting.
- Verified image-caption correspondence.
- Prepared training and validation splits.

### 2. LoRA Integration

- Implemented a custom LoRA linear layer using PyTorch.
- Configured LoRA rank and alpha parameters.
- Injected LoRA modules into attention query and value projections.
- Applied parameter-efficient fine-tuning to the BLIP text decoder.

### 3. Training Pipeline

Model training was performed on Kaggle using a T4 GPU.

The training pipeline included:

- Gradient accumulation.
- Mixed-precision training (FP16).
- Cosine learning rate scheduling.
- Validation loss tracking after each epoch.
- Automatic saving of the best model checkpoint.

### 4. LoRA Weight Merging

After training, the learned LoRA weights were mathematically merged into the original linear layer weights.

This produced a standard BLIP model for inference without requiring separate LoRA adapters during deployment.

### 5. Image Caption Generation

- Loaded the merged BLIP model locally.
- Applied beam search with five beams.
- Generated multiple caption candidates.
- Returned the top five captions with associated beam search scores.

### 6. Model Evaluation

The model was evaluated using a sample of 1,000 validation images.

Generated captions were compared against five human-written reference captions per image.

Evaluation metrics included:

- BLEU
- METEOR
- ROUGE
- CIDEr

### 7. GUI Development

A Gradio-based interface was developed for local deployment.

**GUI Features:**

- Upload images through an interactive interface.
- Generate captions for uploaded images.
- Display the top five generated captions.
- Show softmax-normalized confidence bars based on caption scores.

## Project Workflow

1. Flickr30k dataset loading and preparation.
2. Caption cleaning and normalization.
3. Training and validation splitting.
4. BLIP model initialization.
5. Custom LoRA implementation and integration.
6. GPU-based model fine-tuning.
7. LoRA weight merging.
8. Beam search caption generation.
9. Evaluation using BLEU, METEOR, ROUGE, and CIDEr.
10. Local deployment using Gradio.

## Repository Contents

- `Image_Captioning.ipynb` – Model implementation, LoRA integration, training, and evaluation.
- `caption_gui.py` – Gradio-based image captioning interface.
- `Project_Report.pdf` – Detailed project documentation and methodology.

*Note: Include files in the repository according to the actual files available in your project.*

## Scope and Limitations

- Uses the BLIP-base architecture for image caption generation.
- Fine-tuning is performed on the Flickr30k dataset.
- LoRA is applied to query and value projections in the text decoder attention blocks.
- Training is performed on Kaggle using a T4 GPU.
- Local machines are used for inference.
- Evaluation covers a sample of 1,000 validation images.
- The system does not include multi-modal retrieval or real-time video captioning.
- The project focuses on image caption generation rather than image classification.

## Conclusion

This project demonstrates the application of parameter-efficient fine-tuning to vision-language models for automated image caption generation.

By combining BLIP, LoRA, beam search, and Gradio, the system provides an interactive solution capable of generating multiple descriptive captions for user-provided images.

The project also explores model evaluation through established captioning metrics, demonstrating the integration of deep learning, computer vision, and natural language processing.

**Project Domain:** Deep Learning | Computer Vision | NLP | Vision-Language Models
