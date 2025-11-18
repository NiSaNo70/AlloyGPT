# AlloyGPT Developer Wiki

Welcome to the AlloyGPT Developer Wiki. This documentation provides comprehensive guidance for developers working with the AlloyGPT codebase.

## Overview

AlloyGPT is an end-to-end prediction and design framework for additively manufacturable alloys using an autoregressive language model. Developed at Carnegie Mellon University, it leverages the power of transformer-based architectures to learn composition-structure-property relationships in aluminum alloys.

The model treats alloy data as a specialized language, converting numerical compositions and properties into structured text sequences. This approach enables both:

- **Forward Prediction**: Given alloy composition, predict microstructure and mechanical/thermal properties
- **Inverse Design**: Given desired properties, generate novel alloy compositions

## Key Features

- **Autoregressive Language Model**: 453M parameter GPT-style transformer (36 layers, 1024 dimensions)
- **Custom BPE Tokenizer**: Domain-specific tokenizer optimized for alloy composition language
- **Multi-Task Capability**: Supports multiple prediction and design tasks in a single model
- **Flexible Generation**: Temperature and top-k sampling for diverse design suggestions
- **Production-Ready**: Distributed training (DDP), mixed precision (bfloat16), checkpointing
- **Comprehensive Evaluation**: Built-in metrics (R², MAE, MSE, MAPE) and visualization tools

## Tech Stack & Dependencies

### Core Framework

| Component | Technology | Version |
|-----------|------------|---------|
| Language | Python | 3.10.16 |
| Deep Learning | PyTorch | 2.6.0 |
| Transformers | Hugging Face | 4.49.0 |
| Tokenization | Hugging Face Tokenizers | 0.21.0 |
| GPU Acceleration | CUDA | 12.4 |

### Scientific Computing

| Component | Technology | Version |
|-----------|------------|---------|
| Numerical | NumPy | 2.2.3 |
| Data Analysis | Pandas | 2.2.3 |
| Scientific | SciPy | 1.15.2 |
| Machine Learning | scikit-learn | 1.6.1 |

### Visualization & Logging

| Component | Technology | Version |
|-----------|------------|---------|
| Plotting | Matplotlib | 3.10.0 |
| Statistical Viz | Seaborn | 0.13.2 |
| Experiment Tracking | Weights & Biases | - |

### Model Architectures Supported

- **GPT-2-like Architecture** (Problem_ID=6): Custom GPT implementation with flash attention
- **Mamba Architecture** (Problem_ID=5): State-space model alternative

## Repository Structure

```
AlloyGPT/
├── AlloyGPT/                    # Core package (6 modules, 3,780 lines)
│   ├── DataPack.py              # Data loading and tokenization
│   ├── ModelPack.py             # Model architecture definitions
│   ├── TrainPack.py             # Training and inference logic
│   ├── TestPack.py              # Testing and evaluation
│   ├── PostprocessPack.py       # Post-processing and visualization
│   └── UtilityPack.py           # Helper utilities
├── assets/                      # Pre-trained tokenizer and figures
├── *.ipynb                      # Demo notebooks (training/inference)
└── setup.py                     # Package installation
```

## Quick Links

- [Installation & Getting Started](Installation.md)
- [Architecture & Logic](Architecture.md)
- [API Reference](API-Reference.md)
- [Contributing](Contributing.md)

## Supported Alloy Systems

AlloyGPT is trained on aluminum-based alloys with the following elements:

| Element | Symbol | Role |
|---------|--------|------|
| Aluminum | Al | Base metal |
| Nickel | Ni | Strengthening |
| Erbium | Er | Microstructure control |
| Zirconium | Zr | Grain refinement |
| Yttrium | Y | Rare earth addition |
| Ytterbium | Yb | Rare earth addition |

## Task Types

| Task Code | Input | Output | Description |
|-----------|-------|--------|-------------|
| **CtoSP** | Composition | Structure + Properties | Full forward prediction |
| **CStoP** | Composition + Structure | Properties | Property prediction with known structure |
| **PtoSC** | Properties | Structure + Composition | Full inverse design |
| **PStoC** | Properties + Structure | Composition | Constrained inverse design |

## Citation

If you use AlloyGPT in your research, please cite:

```bibtex
@article{ni2024alloygpt,
  title={End-to-end prediction and design of additively manufacturable alloys using an autoregressive language model},
  author={Ni, Bo and Glaser, Benjamin and Taheri-Mousavi, S. Mohadeseh},
  journal={Journal of Materials Science},
  year={2024}
}
```

## License

This project is licensed under the Apache License 2.0. See [LICENSE](../LICENSE) for details.

---

**Authors**: Bo Ni, Benjamin Glaser, S. Mohadeseh Taheri-Mousavi
**Institution**: Carnegie Mellon University
