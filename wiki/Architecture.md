# Architecture & Logic

This document explains the internal architecture, file structure, and data flow of AlloyGPT.

## File Structure

```
AlloyGPT/
├── AlloyGPT/                          # Core package directory
│   ├── __init__.py                    # Package initialization
│   ├── DataPack.py                    # Data loading & tokenization (499 lines)
│   ├── ModelPack.py                   # Model architecture (496 lines)
│   ├── TrainPack.py                   # Training & inference (758 lines)
│   ├── TestPack.py                    # Testing & evaluation (797 lines)
│   ├── PostprocessPack.py             # Post-processing (1,198 lines)
│   └── UtilityPack.py                 # Helper functions (32 lines)
│
├── 0_AlloyGPT_Inferring_demo.ipynb    # Inference demonstration
├── 1_AlloyGPT_training_demo.ipynb     # Training demonstration
│
├── assets/
│   ├── cBPE_tokenizer_ver1.json       # Pre-trained BPE tokenizer
│   └── TOC.svg                        # Table of contents figure
│
├── setup.py                           # Package installation config
├── requirements.txt                   # Python dependencies
├── AlloyGPT_env_environment.yml       # Conda environment spec
├── README.md                          # Project documentation
├── LICENSE                            # Apache 2.0 license
└── .gitignore                         # Git ignore rules
```

## Module Responsibilities

### DataPack.py
**Purpose**: Data preprocessing and tokenization

- Load CSV datasets and split into train/validation/test
- Build and manage BPE tokenizers
- Convert numerical alloy data to text format
- Tokenize text sequences for model input

### ModelPack.py
**Purpose**: Neural network architecture definitions

- Define GPT model architecture (attention, MLP, embeddings)
- Define Mamba model wrapper
- Configuration dataclasses
- Model factory functions

### TrainPack.py
**Purpose**: Training loop and generation

- Training loop with gradient accumulation
- Learning rate scheduling (cosine with warmup)
- Checkpoint management
- Text generation functions
- Distributed training utilities

### TestPack.py
**Purpose**: Inference and result parsing

- Batch prediction on test sets
- Parse structured text outputs
- Extract compositions, structures, properties
- Validate prediction quality

### PostprocessPack.py
**Purpose**: Analysis and visualization

- Unit conversions (weight% to mole%)
- Phase information extraction
- Performance metrics computation
- Visualization and plotting

### UtilityPack.py
**Purpose**: General helper functions

- Directory creation
- Parameter counting
- File logging

## Data Flow

The following diagram illustrates how data flows through the AlloyGPT system:

```mermaid
flowchart TD
    subgraph Input
        A[Raw Alloy Data<br/>CSV with compositions,<br/>structures, properties]
    end

    subgraph DataPack
        B[assemble_multi_sentence<br/>Convert to text format]
        C[tokenize_multi_sentence_with_BPE<br/>Tokenize sequences]
    end

    subgraph ModelPack
        D[GPT Model<br/>36 layers, 1024 dim<br/>16 attention heads]
        E[Token Embeddings<br/>+ Position Embeddings]
        F[MHA_Block x 36<br/>CausalSelfAttention + MLP]
        G[Language Model Head<br/>Output logits]
    end

    subgraph TrainPack
        H[training_loop_AR_LM<br/>Gradient accumulation<br/>Checkpoint saving]
        I[generate_single_example<br/>Autoregressive sampling]
    end

    subgraph TestPack
        J[convert_one_line<br/>Parse structured output]
        K[Pred_on_Sentence_Test_Set<br/>Batch evaluation]
    end

    subgraph PostprocessPack
        L[Metrics Computation<br/>R², MAE, MSE, MAPE]
        M[Visualization<br/>Plots and analysis]
    end

    subgraph Output
        N[Predictions<br/>Structure + Properties]
        O[Designs<br/>Novel compositions]
    end

    A --> B
    B --> C
    C --> E
    E --> F
    F --> G
    G --> H
    H --> D
    D --> I
    I --> J
    J --> K
    K --> L
    L --> M
    M --> N
    M --> O
```

## Core Architecture: GPT Model

AlloyGPT uses a GPT-2-style transformer architecture with the following structure:

```mermaid
flowchart TD
    subgraph "GPT Model Architecture"
        A[Input Token IDs<br/>shape: batch, seq_len]

        B[Token Embedding<br/>vocab_size → n_embd]
        C[Position Embedding<br/>block_size → n_embd]

        D[Add Embeddings]
        E[Dropout]

        subgraph "Transformer Block x 36"
            F[LayerNorm 1]
            G[CausalSelfAttention<br/>16 heads, 1024 dim]
            H[Residual Connection]
            I[LayerNorm 2]
            J[MLP<br/>1024 → 4096 → 1024]
            K[Residual Connection]
        end

        L[Final LayerNorm]
        M[Language Model Head<br/>n_embd → vocab_size]
        N[Output Logits<br/>shape: batch, seq_len, vocab]
    end

    A --> B
    A --> C
    B --> D
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    J --> K
    K --> L
    L --> M
    M --> N
```

### Model Parameters

| Component | Configuration | Parameters |
|-----------|--------------|------------|
| Embedding | vocab_size=256, n_embd=1024 | ~262K |
| Position | block_size=1024, n_embd=1024 | ~1M |
| Attention (per layer) | 16 heads, 1024 dim | ~4.2M |
| MLP (per layer) | 1024 → 4096 → 1024 | ~8.4M |
| Total per layer | Attention + MLP + norms | ~12.6M |
| 36 Layers | | ~453M |
| **Total Model** | | **~453M parameters** |

## Data Format

AlloyGPT converts numerical alloy data into structured text sequences:

### Forward Prediction Format (Pred001)

```
{Task:Pred001}={Composition:[(Al):+9.595e+01,(Ni):+6.830e-01,(Er):+0.000e+00,(Zr):+3.367e+00,(Y):+0.000e+00,(Yb):+0.000e+00]}=>{Structure:[AsBuilt_L12Mol%:+1.335e+01,AsBuilt_FCC_A1Mol%:+8.665e+01]}=>{Property:[DiffusionResistivity:+3.584e-01,ThermalExpansion:+2.324e-05]}
```

**Structure breakdown:**
- `{Task:...}` - Task identifier
- `{Composition:[...]}` - Input composition in mol%
- `{Structure:[...]}` - Predicted phases and fractions
- `{Property:[...]}` - Predicted properties

### Inverse Design Format (Gene001)

```
{Task:Gene001}={Property:[DiffusionResistivity:+3.500e-01,ThermalExpansion:+2.300e-05]}=>{Structure:[...]}=>{Composition:[...]}
```

## Training Pipeline

```mermaid
sequenceDiagram
    participant User
    participant DataPack
    participant Model
    participant TrainPack
    participant Checkpoint

    User->>DataPack: Load CSV data
    DataPack->>DataPack: Split train/val/test
    DataPack->>DataPack: Build/load tokenizer
    DataPack->>DataPack: Tokenize sequences

    User->>Model: Initialize GPT
    User->>TrainPack: Configure optimizer

    loop Training Loop
        TrainPack->>Model: Forward pass (batch)
        Model-->>TrainPack: Loss
        TrainPack->>TrainPack: Accumulate gradients

        alt Gradient Accumulation Complete
            TrainPack->>Model: Backward + Update
            TrainPack->>TrainPack: Log training loss
        end

        alt Validation Interval
            TrainPack->>Model: Evaluate on val set
            TrainPack->>TrainPack: Generate samples
            TrainPack->>TrainPack: Log validation metrics
        end

        alt Checkpoint Interval
            TrainPack->>Checkpoint: Save model state
        end
    end

    TrainPack-->>User: Training complete
```

### Training Configuration

```python
TrainKeys = {
    # Hardware
    'device': 'cuda:0',
    'dtype': 'bfloat16',

    # Batching
    'batch_size': 8,                      # Per-GPU batch size
    'gradient_accumulation_steps': 8,     # Effective batch = 64
    'block_size': 1024,                   # Sequence length

    # Optimization
    'learning_rate': 6e-4,
    'warmup_iters': 2000,
    'lr_decay_iters': 600000,
    'min_lr': 6e-5,
    'decay_lr': True,
    'grad_clip': 1.0,

    # Logging intervals (per Gradient Accumulation Step)
    'report_1_trai_loss_this_GAS': 10,
    'report_2_vali_pred_this_GAS': 100,
    'report_3_save_mode_this_GAS': 100,
}
```

## Generation Pipeline

```mermaid
sequenceDiagram
    participant User
    participant TrainPack
    participant Model
    participant TestPack

    User->>TrainPack: Provide prompt
    TrainPack->>TrainPack: Tokenize prompt

    loop Autoregressive Generation
        TrainPack->>Model: Forward (tokens)
        Model-->>TrainPack: Logits
        TrainPack->>TrainPack: Apply temperature
        TrainPack->>TrainPack: Top-K filtering
        TrainPack->>TrainPack: Sample next token
        TrainPack->>TrainPack: Append to sequence

        alt Max tokens or EOS
            TrainPack->>TrainPack: Stop generation
        end
    end

    TrainPack->>TrainPack: Decode tokens
    TrainPack->>TestPack: Parse output
    TestPack->>TestPack: Extract values
    TestPack-->>User: Structured predictions
```

## Checkpoint Structure

```python
checkpoint = {
    # Model state
    'model': model.state_dict(),
    'optimizer': optimizer.state_dict(),
    'model_args': model_args,

    # Training progress
    'completed_updating_steps': int,
    'step_num': int,

    # Best model tracking
    'iter_num_at_best_loss': int,
    'best_val_loss': float,
}
```

**Checkpoint locations:**
- Best model: `./results/1_model/best_dir/Best_ckpt.pt`
- Last model: `./results/1_model/last_dir/Last_ckpt.pt`

## Distributed Training (DDP)

AlloyGPT supports multi-GPU training via PyTorch Distributed Data Parallel:

```python
# Environment variable detection
ddp = int(os.environ.get('RANK', -1)) != -1

if ddp:
    # Initialize process group
    torch.distributed.init_process_group(backend='nccl')

    # Get process info
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])

    # Adjust gradient accumulation
    gradient_accumulation_steps //= ddp_world_size

    # Set device
    device = f'cuda:{ddp_local_rank}'
```

Launch command:
```bash
torchrun --nproc_per_node=4 train.py
```

## Tokenization Strategy

AlloyGPT uses a custom Byte-Pair Encoding (BPE) tokenizer:

### Why BPE?
- **Compact vocabulary**: 256 tokens efficiently encode alloy language
- **Subword flexibility**: Handles scientific notation and element symbols
- **Consistent encoding**: Same compositions always produce same tokens

### Tokenizer Training

```python
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

# Initialize BPE tokenizer
tokenizer = Tokenizer(BPE())

# Train on alloy corpus
trainer = BpeTrainer(vocab_size=256, special_tokens=["[PAD]", "[UNK]"])
tokenizer.train_from_iterator(alloy_sentences, trainer)
```

### Example Tokenization

Input text:
```
{Task:Pred001}={Composition:[(Al):+9.595e+01]}
```

Token IDs:
```
[123, 45, 67, 89, 12, 34, 56, 78, 90, ...]
```

## Attention Mechanism

The CausalSelfAttention module implements efficient multi-head attention:

```python
class CausalSelfAttention(nn.Module):
    def forward(self, x):
        B, T, C = x.size()  # batch, sequence, embedding

        # Project to Q, K, V
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # Reshape for multi-head attention
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # Flash attention (PyTorch 2.0+)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0,
            is_causal=True  # Causal mask for autoregressive
        )

        # Output projection
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)
```

## Loss Function

AlloyGPT uses weighted cross-entropy loss to emphasize important tokens:

```python
def build_weight_list_for_vocab(tokenizer, important_tokens):
    """Create token weights for loss computation"""
    weights = torch.ones(vocab_size)

    for token in important_tokens:
        token_id = tokenizer.encode(token)
        weights[token_id] *= 2.0  # Double weight for important tokens

    return weights

# Apply during training
loss = F.cross_entropy(
    logits.view(-1, vocab_size),
    targets.view(-1),
    weight=wei_list_for_all_vocab
)
```

**Important tokens** include:
- Element symbols (Al, Ni, Er, Zr, Y, Yb)
- Structure identifiers (L12, FCC_A1)
- Property names (DiffusionResistivity, ThermalExpansion)

---

**Next**: [API Reference](API-Reference.md)
