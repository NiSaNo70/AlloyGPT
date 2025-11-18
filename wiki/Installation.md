# Installation & Getting Started

This guide covers the installation process and basic usage of AlloyGPT.

## Prerequisites

### Hardware Requirements

- **GPU**: NVIDIA GPU with CUDA support (recommended: 16GB+ VRAM)
- **RAM**: 16GB+ system memory
- **Storage**: 5GB+ for model checkpoints and data

### Software Requirements

- **Operating System**: Linux (Ubuntu 18.04+) or Windows 10+ with WSL2
- **Python**: 3.10.x
- **CUDA**: 12.4 (or compatible version)
- **Git**: For cloning the repository

## Installation Methods

### Method 1: Conda Environment (Recommended)

```bash
# Clone the repository
git clone https://github.com/NiSaNo70/AlloyGPT.git
cd AlloyGPT

# Create conda environment from specification
conda env create --prefix=./AlloyGPT_env --file=AlloyGPT_env_environment.yml

# Activate the environment
conda activate ./AlloyGPT_env

# Install package in development mode
pip install -e .
```

### Method 2: pip Installation

```bash
# Clone the repository
git clone https://github.com/NiSaNo70/AlloyGPT.git
cd AlloyGPT

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Install package
pip install -e .
```

## Configuration

### Environment Variables

AlloyGPT uses environment variables for distributed training (optional):

```bash
# For single GPU (default)
export CUDA_VISIBLE_DEVICES=0

# For multi-GPU DDP training
export RANK=0
export LOCAL_RANK=0
export WORLD_SIZE=4
```

### Control Keys Configuration

The main configuration is done through Python dictionaries. Here's the primary configuration:

```python
# Global control settings
CKeys = {
    'Working_Mode': 3,          # 0:data prep, 1:train, 2:test, 3:test remote
    'test_mode_level': 2,       # 1:test prep, 2:generate plots
    'IF_FirstRun': 2,           # 1:first training, 2:resume
    'Resume_from_where': 'BEST', # 'LAST' or 'BEST' checkpoint
    'Problem_ID': 6,            # 5:Mamba, 6:GPT2 (recommended)
    'Debug': 0,                 # 0:silent, 1:verbose
}
```

### Model Configuration

```python
# Model architecture parameters
model_args = {
    'vocab_size': 256,          # BPE vocabulary size
    'n_layer': 36,              # Number of transformer layers
    'block_size': 1024,         # Maximum sequence length
    'n_embd': 1024,             # Embedding dimension
    'n_head': 16,               # Number of attention heads
    'bias': False,              # Disable bias in linear layers
    'dropout': 0.2,             # Dropout rate
}
```

## Getting Started

### Step 1: Verify Installation

```python
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")

# Import AlloyGPT modules
import AlloyGPT.DataPack as DataPack
import AlloyGPT.ModelPack as ModelPack
import AlloyGPT.TrainPack as TrainPack
import AlloyGPT.TestPack as TestPack
print("AlloyGPT modules imported successfully!")
```

### Step 2: Download Pre-trained Model

For inference, download the pre-trained model from Hugging Face:

```python
from huggingface_hub import snapshot_download

# Set your model key (obtain from authors)
model_key = "your_model_key"

# Download model artifacts
local_dir = snapshot_download(
    repo_id=f"NiSaNo70/AlloyGPT_{model_key}",
    local_dir=f"./resu/1_model/"
)
```

### Step 3: Load Model Components

```python
import pickle

# Load saved components
with open('./resu/1_model/data_pack.pickle', 'rb') as f:
    data_pack = pickle.load(f)
    tokenizer = data_pack['tokenizer']

with open('./resu/1_model/model_pack.pickle', 'rb') as f:
    model_pack = pickle.load(f)
    model_args = model_pack['model_args']

with open('./resu/1_model/train_pack.pickle', 'rb') as f:
    train_pack = pickle.load(f)
    TrainKeys = train_pack['TrainKeys']
```

### Step 4: Initialize Model

```python
import torch

# Set device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Build model configuration
CKeys = {'Problem_ID': 6}
model_config = ModelPack.build_model_config(CKeys, model_args)

# Build model
model = ModelPack.build_model(CKeys, model_config)

# Load checkpoint
checkpoint = torch.load('./resu/1_model/best_dir/Best_ckpt.pt', map_location=device)
model.load_state_dict(checkpoint['model'])
model.to(device)
model.eval()

print(f"Model loaded with {model.get_num_params():,} parameters")
```

## Hello World Example: Forward Prediction

This example demonstrates predicting structure and properties from a given alloy composition.

```python
import torch
from contextlib import nullcontext

# Setup inference context
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device == 'cpu' else torch.amp.autocast(device_type='cuda', dtype=ptdtype)

# Define input composition (Al-Ni-Er-Zr-Y-Yb alloy)
composition = [
    ('Al', 95.95),   # 95.95 mol%
    ('Ni', 0.683),   # 0.683 mol%
    ('Er', 0.0),     # 0.0 mol%
    ('Zr', 3.367),   # 3.367 mol%
    ('Y', 0.0),      # 0.0 mol%
    ('Yb', 0.0)      # 0.0 mol%
]

# Format as AlloyGPT input
comp_str = ",".join([f"({elem}):+{val:.3e}" for elem, val in composition])
prompt = f"{{Task:Pred001}}={{Composition:[{comp_str}]}}=>"

# Generate prediction
TestKeys = {
    'max_new_tokens': 500,
    'temperature': 1.0,
    'top_k': 100,
}

output = TrainPack.generate_single_example_AR_LM_w_token_tokenizer(
    ctx=ctx,
    model=model,
    tokenizer=tokenizer,
    test_prompt=prompt,
    device=device,
    pred_num=1,
    max_new_tokens=TestKeys['max_new_tokens'],
    pred_temp=TestKeys['temperature'],
    top_k=TestKeys['top_k']
)

print("Generated output:")
print(output[0])
```

### Expected Output Format

```
{Task:Pred001}={Composition:[(Al):+9.595e+01,(Ni):+6.830e-01,(Er):+0.000e+00,(Zr):+3.367e+00,(Y):+0.000e+00,(Yb):+0.000e+00]}=>{Structure:[AsBuilt_L12Mol%:+1.335e+01,AsBuilt_FCC_A1Mol%:+8.665e+01]}=>{Property:[DiffusionResistivity:+3.584e-01,ThermalExpansion:+2.324e-05]}
```

## Hello World Example: Inverse Design

Generate novel compositions given desired properties:

```python
# Define target properties
target_props = {
    'DiffusionResistivity': 0.35,
    'ThermalExpansion': 2.3e-5
}

# Format as inverse design prompt
prop_str = ",".join([f"{k}:+{v:.3e}" for k, v in target_props.items()])
inverse_prompt = f"{{Task:Gene001}}={{Property:[{prop_str}]}}=>"

# Generate multiple design suggestions
num_designs = 5
designs = TrainPack.generate_multi_single_example_AR_LM_w_token_tokenizer(
    ctx=ctx,
    model=model,
    tokenizer=tokenizer,
    test_prompt=inverse_prompt,
    device=device,
    pred_num=num_designs,
    max_new_tokens=500,
    pred_temp=0.8,  # Lower temperature for more focused suggestions
    top_k=200
)

print(f"Generated {len(designs)} design suggestions:")
for i, design in enumerate(designs, 1):
    print(f"\nDesign {i}:")
    print(design)
```

## Running the Demo Notebooks

The easiest way to get started is through the provided Jupyter notebooks:

```bash
# Start Jupyter
jupyter notebook

# Or JupyterLab
jupyter lab
```

Open one of the demo notebooks:

1. **`0_AlloyGPT_Inferring_demo.ipynb`**: Inference and prediction examples
2. **`1_AlloyGPT_training_demo.ipynb`**: Training a new model

## Troubleshooting

### Common Issues

**CUDA Out of Memory**
```python
# Reduce batch size or use gradient checkpointing
TrainKeys['batch_size'] = 4
```

**Slow Generation**
```python
# Enable model compilation (PyTorch 2.0+)
model = torch.compile(model)
```

**Import Errors**
```bash
# Ensure package is installed in development mode
pip install -e .
```

**Tokenizer Not Found**
```python
# Check tokenizer path
import os
assert os.path.exists('./assets/cBPE_tokenizer_ver1.json'), "Tokenizer file missing"
```

### Getting Help

- Check the [Architecture documentation](Architecture.md) for system design details
- See the [API Reference](API-Reference.md) for function signatures
- Review [Contributing](Contributing.md) for development guidelines

---

**Next**: [Architecture & Logic](Architecture.md)
