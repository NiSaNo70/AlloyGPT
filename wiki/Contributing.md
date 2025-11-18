# Contributing

Thank you for your interest in contributing to AlloyGPT! This guide covers development setup, testing, and code style guidelines.

## Development Setup

### 1. Fork and Clone

```bash
# Fork the repository on GitHub, then clone your fork
git clone https://github.com/YOUR_USERNAME/AlloyGPT.git
cd AlloyGPT

# Add upstream remote
git remote add upstream https://github.com/NiSaNo70/AlloyGPT.git
```

### 2. Create Development Environment

```bash
# Create conda environment
conda env create --prefix=./AlloyGPT_env --file=AlloyGPT_env_environment.yml
conda activate ./AlloyGPT_env

# Install in development mode
pip install -e .
```

### 3. Create Feature Branch

```bash
git checkout -b feature/your-feature-name
```

## Running Tests

AlloyGPT uses Jupyter notebooks as the primary testing interface. Here's how to verify your changes:

### Unit Testing Core Modules

Create a test script to verify module functionality:

```python
# test_modules.py
import torch
import AlloyGPT.DataPack as DataPack
import AlloyGPT.ModelPack as ModelPack
import AlloyGPT.TrainPack as TrainPack
import AlloyGPT.TestPack as TestPack
import AlloyGPT.UtilityPack as UtilityPack

def test_imports():
    """Verify all modules import correctly"""
    print("All modules imported successfully")
    return True

def test_model_creation():
    """Test GPT model creation"""
    config = ModelPack.GPTConfig(
        vocab_size=256,
        n_layer=2,
        n_head=4,
        n_embd=128,
        block_size=512,
        dropout=0.0,
        bias=False
    )
    model = ModelPack.GPT(config)
    num_params = model.get_num_params()
    print(f"Model created with {num_params:,} parameters")
    return num_params > 0

def test_tokenizer_loading():
    """Test tokenizer load and encode/decode"""
    tokenizer = DataPack.reload_tokenizer('./assets/cBPE_tokenizer_ver1.json')
    test_text = "{Task:Pred001}"
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded.ids)
    print(f"Encoded: {encoded.ids[:10]}...")
    print(f"Decoded: {decoded}")
    return test_text in decoded

def test_forward_pass():
    """Test model forward pass"""
    config = ModelPack.GPTConfig(
        vocab_size=256,
        n_layer=2,
        n_head=4,
        n_embd=128,
        block_size=512
    )
    model = ModelPack.GPT(config)

    # Create dummy input
    batch_size, seq_len = 2, 100
    input_ids = torch.randint(0, 256, (batch_size, seq_len))

    # Forward pass
    logits, loss = model(input_ids)

    expected_shape = (batch_size, seq_len, 256)
    actual_shape = tuple(logits.shape)
    print(f"Output shape: {actual_shape}")
    return actual_shape == expected_shape

def test_generation():
    """Test text generation"""
    config = ModelPack.GPTConfig(
        vocab_size=256,
        n_layer=2,
        n_head=4,
        n_embd=128,
        block_size=512
    )
    model = ModelPack.GPT(config)
    model.eval()

    # Generate from seed
    input_ids = torch.randint(0, 256, (1, 10))
    output_ids = model.generate(input_ids, max_new_tokens=20, temperature=1.0, top_k=50)

    print(f"Input length: {input_ids.shape[1]}")
    print(f"Output length: {output_ids.shape[1]}")
    return output_ids.shape[1] == 30

def run_all_tests():
    """Run all tests and report results"""
    tests = [
        ("Import Test", test_imports),
        ("Model Creation", test_model_creation),
        ("Tokenizer Loading", test_tokenizer_loading),
        ("Forward Pass", test_forward_pass),
        ("Generation", test_generation),
    ]

    results = []
    for name, test_fn in tests:
        try:
            passed = test_fn()
            status = "PASS" if passed else "FAIL"
        except Exception as e:
            status = f"ERROR: {e}"
            passed = False
        results.append((name, status))
        print(f"\n{name}: {status}")

    print("\n" + "="*50)
    print("TEST SUMMARY")
    print("="*50)
    for name, status in results:
        print(f"  {name}: {status}")

    passed_count = sum(1 for _, s in results if s == "PASS")
    print(f"\nPassed: {passed_count}/{len(tests)}")

if __name__ == "__main__":
    run_all_tests()
```

Run tests:
```bash
python test_modules.py
```

### Integration Testing with Notebooks

1. Open `0_AlloyGPT_Inferring_demo.ipynb`
2. Run all cells to verify inference pipeline
3. Check that predictions are generated without errors

### Performance Testing

```python
import torch
import time
import AlloyGPT.ModelPack as ModelPack

def benchmark_forward_pass():
    """Benchmark model forward pass speed"""
    config = ModelPack.GPTConfig(
        vocab_size=256,
        n_layer=36,
        n_head=16,
        n_embd=1024,
        block_size=1024
    )
    model = ModelPack.GPT(config).cuda()
    model.eval()

    # Warm up
    input_ids = torch.randint(0, 256, (8, 1024)).cuda()
    with torch.no_grad():
        for _ in range(5):
            model(input_ids)

    # Benchmark
    torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        for _ in range(100):
            model(input_ids)
    torch.cuda.synchronize()
    elapsed = time.time() - start

    print(f"Forward pass: {elapsed/100*1000:.2f} ms/batch")
    print(f"Throughput: {100*8/elapsed:.0f} samples/sec")

if __name__ == "__main__":
    benchmark_forward_pass()
```

## Code Style Guidelines

### General Principles

1. **Readability**: Code should be self-documenting
2. **Consistency**: Follow existing patterns in the codebase
3. **Modularity**: Keep functions focused and reusable

### Python Style

Based on analysis of the existing codebase:

#### Naming Conventions

```python
# Variables: snake_case
batch_size = 8
learning_rate = 6e-4

# Functions: snake_case with descriptive names
def build_model_config(CKeys, model_args):
    pass

def generate_single_example_AR_LM_w_token_tokenizer():
    pass

# Classes: PascalCase
class GPTConfig:
    pass

class CausalSelfAttention:
    pass

# Constants/Configurations: CamelCase or UPPER_CASE
CKeys = {}
TrainKeys = {}
VOCAB_SIZE = 256
```

#### Imports

```python
# Standard library
import os
import pickle
import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict

# Third-party
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd

# Local
import AlloyGPT.DataPack as DataPack
import AlloyGPT.ModelPack as ModelPack
```

#### Documentation

```python
def function_name(param1: type, param2: type) -> return_type:
    """Brief description of function purpose.

    More detailed explanation if needed.

    Args:
        param1: Description of first parameter
        param2: Description of second parameter

    Returns:
        Description of return value

    Example:
        >>> result = function_name(arg1, arg2)
    """
    pass
```

#### Type Hints

```python
from typing import Optional, Tuple, List, Dict, Union

def process_data(
    data: List[str],
    config: Dict[str, any],
    max_length: int = 1024
) -> Tuple[torch.Tensor, torch.Tensor]:
    pass
```

#### Configuration Dictionaries

```python
# Use descriptive key names
TrainKeys = {
    'device': 'cuda:0',
    'dtype': 'bfloat16',
    'batch_size': 8,
    'gradient_accumulation_steps': 8,
    'learning_rate': 6e-4,
}

# Access with descriptive variable names
device = TrainKeys['device']
batch_size = TrainKeys['batch_size']
```

### PyTorch Best Practices

#### Model Definition

```python
class MyModule(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # Define layers
        self.linear = nn.Linear(config.input_dim, config.output_dim)
        self.norm = nn.LayerNorm(config.output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        x = self.norm(x)
        return x
```

#### Training Loop Pattern

```python
model.train()
for batch_idx, batch in enumerate(dataloader):
    # Move to device
    input_ids = batch['input_ids'].to(device)

    # Forward pass
    with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
        logits, loss = model(input_ids, targets=input_ids)

    # Backward pass
    scaler.scale(loss).backward()

    # Gradient accumulation
    if (batch_idx + 1) % gradient_accumulation_steps == 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
```

#### Inference Pattern

```python
model.eval()
with torch.no_grad():
    with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
        output = model.generate(
            input_ids,
            max_new_tokens=500,
            temperature=0.8,
            top_k=100
        )
```

### File Organization

```
AlloyGPT/
├── AlloyGPT/
│   ├── __init__.py          # Package exports
│   ├── DataPack.py          # Data processing
│   ├── ModelPack.py         # Model definitions
│   ├── TrainPack.py         # Training logic
│   ├── TestPack.py          # Testing/inference
│   ├── PostprocessPack.py   # Analysis tools
│   └── UtilityPack.py       # Helpers
└── tests/                   # Test directory (recommended)
    ├── test_data.py
    ├── test_model.py
    └── test_training.py
```

## Commit Guidelines

### Commit Message Format

```
<type>: <subject>

<body>

<footer>
```

### Types

- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation
- `style`: Formatting (no code change)
- `refactor`: Code restructuring
- `test`: Adding tests
- `chore`: Maintenance

### Examples

```bash
# Feature
git commit -m "feat: add support for Mamba architecture

Implement MambaForCausalLM wrapper in ModelPack.py
Add Problem_ID=5 configuration option"

# Bug fix
git commit -m "fix: correct tokenizer padding direction

Left padding was causing attention mask issues
during batch generation"

# Documentation
git commit -m "docs: add API reference for TrainPack

Document all public functions with parameters
and return types"
```

## Pull Request Process

1. **Update documentation** for any new features
2. **Run tests** to ensure nothing is broken
3. **Follow code style** guidelines
4. **Write clear PR description** with:
   - What changes were made
   - Why they were needed
   - How to test them

### PR Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Refactoring

## Testing
- [ ] Ran test_modules.py
- [ ] Tested with demo notebook
- [ ] Added new tests if applicable

## Checklist
- [ ] Code follows style guidelines
- [ ] Self-reviewed the code
- [ ] Added necessary documentation
- [ ] No new warnings generated
```

## Reporting Issues

### Bug Reports

Include:
1. AlloyGPT version/commit
2. Python version
3. PyTorch version
4. GPU info (if applicable)
5. Steps to reproduce
6. Expected vs actual behavior
7. Error messages/stack traces

### Feature Requests

Include:
1. Description of the feature
2. Use case / motivation
3. Proposed implementation (if any)

## Development Tips

### Debugging

```python
# Enable debug mode
CKeys['Debug'] = 1

# Check tensor shapes
print(f"Input shape: {input_ids.shape}")
print(f"Output shape: {logits.shape}")

# Check for NaN/Inf
assert not torch.isnan(loss).any(), "NaN in loss!"
assert not torch.isinf(loss).any(), "Inf in loss!"
```

### Memory Management

```python
# Clear cache between runs
torch.cuda.empty_cache()

# Use gradient checkpointing for large models
model.gradient_checkpointing_enable()

# Monitor memory
print(f"Allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")
print(f"Cached: {torch.cuda.memory_reserved()/1e9:.2f} GB")
```

### Profiling

```python
# PyTorch profiler
with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ],
    record_shapes=True
) as prof:
    model(input_ids)

print(prof.key_averages().table(sort_by="cuda_time_total"))
```

## License

By contributing to AlloyGPT, you agree that your contributions will be licensed under the Apache License 2.0.

---

## Contact

For questions about contributing, please open an issue on GitHub or contact the maintainers:

- Bo Ni
- Benjamin Glaser
- S. Mohadeseh Taheri-Mousavi

**Institution**: Carnegie Mellon University
