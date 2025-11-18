# API / Code Reference

This document provides detailed API documentation for the core classes and functions in AlloyGPT.

## Table of Contents

- [ModelPack](#modelpack)
- [DataPack](#datapack)
- [TrainPack](#trainpack)
- [TestPack](#testpack)
- [PostprocessPack](#postprocesspack)
- [UtilityPack](#utilitypack)

---

## ModelPack

Location: `AlloyGPT/ModelPack.py`

### GPTConfig

Configuration dataclass for GPT model architecture.

```python
@dataclass
class GPTConfig:
    block_size: int = 1024      # Maximum sequence length
    vocab_size: int = 50304     # Vocabulary size (usually 256 for AlloyGPT)
    n_layer: int = 12           # Number of transformer layers
    n_head: int = 12            # Number of attention heads
    n_embd: int = 768           # Embedding dimension
    dropout: float = 0.0        # Dropout probability
    bias: bool = True           # Use bias in linear layers
```

### GPT

Main transformer language model class.

#### Constructor

```python
GPT(config: GPTConfig)
```

**Parameters:**
- `config`: GPTConfig object with model hyperparameters

**Attributes:**
- `transformer.wte`: Token embedding layer
- `transformer.wpe`: Position embedding layer
- `transformer.h`: ModuleList of MHA_Block layers
- `transformer.ln_f`: Final layer normalization
- `lm_head`: Language model output head

#### Methods

##### forward

```python
def forward(
    self,
    idx: torch.Tensor,
    targets: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]
```

**Parameters:**
- `idx`: Input token IDs, shape `(batch_size, seq_len)`
- `targets`: Target token IDs for loss computation (optional)

**Returns:**
- `logits`: Output logits, shape `(batch_size, seq_len, vocab_size)`
- `loss`: Cross-entropy loss if targets provided, else None

**Example:**
```python
model = GPT(config)
logits, loss = model(input_ids, target_ids)
```

##### generate

```python
def generate(
    self,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None
) -> torch.Tensor
```

**Parameters:**
- `idx`: Conditioning sequence, shape `(batch_size, seq_len)`
- `max_new_tokens`: Maximum tokens to generate
- `temperature`: Sampling temperature (higher = more random)
- `top_k`: Limit sampling to top-k tokens

**Returns:**
- `idx`: Extended sequence with generated tokens

**Example:**
```python
output_ids = model.generate(
    input_ids,
    max_new_tokens=500,
    temperature=0.8,
    top_k=100
)
```

##### get_num_params

```python
def get_num_params(self, non_embedding: bool = True) -> int
```

**Parameters:**
- `non_embedding`: Exclude embedding parameters from count

**Returns:**
- Total parameter count

##### configure_optimizers

```python
def configure_optimizers(
    self,
    weight_decay: float,
    learning_rate: float,
    betas: Tuple[float, float],
    device_type: str
) -> torch.optim.AdamW
```

**Parameters:**
- `weight_decay`: L2 regularization strength
- `learning_rate`: Initial learning rate
- `betas`: Adam beta parameters
- `device_type`: 'cuda' or 'cpu' for fused optimizer

**Returns:**
- Configured AdamW optimizer

**Example:**
```python
optimizer = model.configure_optimizers(
    weight_decay=0.1,
    learning_rate=6e-4,
    betas=(0.9, 0.95),
    device_type='cuda'
)
```

### build_model_config

Factory function for creating model configurations.

```python
def build_model_config(
    CKeys: dict,
    model_args: dict
) -> Union[MambaConfig, GPTConfig]
```

**Parameters:**
- `CKeys`: Control keys dict with 'Problem_ID'
- `model_args`: Model hyperparameters

**Returns:**
- MambaConfig if Problem_ID=5
- GPTConfig if Problem_ID=6

### build_model

Factory function for creating models.

```python
def build_model(
    CKeys: dict,
    model_config: Union[MambaConfig, GPTConfig]
) -> nn.Module
```

**Parameters:**
- `CKeys`: Control keys dict
- `model_config`: Model configuration object

**Returns:**
- Initialized model (MambaForCausalLM or GPT)

---

## DataPack

Location: `AlloyGPT/DataPack.py`

### data_dict_seperate_train_vali_test

Split dataset into train/validation/test sets.

```python
def data_dict_seperate_train_vali_test(
    dataset: Dataset,
    train_ratio: float,
    vali_ratio: float,
    seed: int = 42
) -> DatasetDict
```

**Parameters:**
- `dataset`: Hugging Face Dataset object
- `train_ratio`: Fraction for training (e.g., 0.8)
- `vali_ratio`: Fraction for validation (e.g., 0.1)
- `seed`: Random seed for reproducibility

**Returns:**
- DatasetDict with 'train', 'validation', 'test' splits

### build_tokenizer

Build a new BPE or byte-level tokenizer.

```python
def build_tokenizer(
    tokenizer_type: str,
    corpus: List[str],
    vocab_size: int = 256
) -> Tokenizer
```

**Parameters:**
- `tokenizer_type`: 'BPE_customerized_0' or 'Byte'
- `corpus`: List of text sentences to train on
- `vocab_size`: Target vocabulary size

**Returns:**
- Trained tokenizer object

### save_tokenizer / reload_tokenizer

```python
def save_tokenizer(tokenizer: Tokenizer, path: str) -> None
def reload_tokenizer(path: str) -> Tokenizer
```

**Parameters:**
- `tokenizer`: Tokenizer object to save
- `path`: File path for JSON tokenizer

### assemble_one_sentence

Convert a single data record to text format.

```python
def assemble_one_sentence(
    record: dict,
    task_type: str
) -> str
```

**Parameters:**
- `record`: Dict with composition, structure, property keys
- `task_type`: 'Pred001' (forward) or 'Gene001' (inverse)

**Returns:**
- Formatted text string

**Example:**
```python
sentence = assemble_one_sentence(
    record={'Al': 95.95, 'Ni': 0.683, ...},
    task_type='Pred001'
)
# Returns: "{Task:Pred001}={Composition:[...]}=>..."
```

### tokenize_multi_sentence_with_BPE

Tokenize multiple sentences using BPE tokenizer.

```python
def tokenize_multi_sentence_with_BPE(
    sentences: List[str],
    tokenizer: Tokenizer,
    max_length: int = 1024
) -> Dict[str, List]
```

**Parameters:**
- `sentences`: List of text sequences
- `tokenizer`: BPE tokenizer
- `max_length`: Pad/truncate to this length

**Returns:**
- Dict with 'input_ids', 'attention_mask'

---

## TrainPack

Location: `AlloyGPT/TrainPack.py`

### initialize_train_fun

Setup training environment (DDP, device, dtype).

```python
def initialize_train_fun(
    TrainKeys: dict
) -> Tuple[bool, int, int, str, torch.dtype, ContextManager]
```

**Parameters:**
- `TrainKeys`: Training configuration dictionary

**Returns:**
- `ddp`: Whether DDP is enabled
- `ddp_rank`: Process rank
- `ddp_world_size`: Number of processes
- `device`: Device string
- `ptdtype`: PyTorch dtype
- `ctx`: Autocast context manager

### get_lr

Compute learning rate with cosine annealing schedule.

```python
def get_lr(
    it: int,
    warmup_iters: int,
    lr_decay_iters: int,
    min_lr: float,
    learning_rate: float
) -> float
```

**Parameters:**
- `it`: Current iteration
- `warmup_iters`: Warmup period iterations
- `lr_decay_iters`: Total decay iterations
- `min_lr`: Minimum learning rate
- `learning_rate`: Maximum learning rate

**Returns:**
- Learning rate for current iteration

### training_loop_AR_LM

Main training loop with gradient accumulation.

```python
def training_loop_AR_LM(
    model: nn.Module,
    tokenizer: Tokenizer,
    ctx: ContextManager,
    optimizer: torch.optim.Optimizer,
    TrainKeys: dict,
    train_dataloader: DataLoader,
    eval_dataloader: DataLoader,
    eval_size: int,
    wei_list_for_all_vocab: torch.Tensor,
    scaler: torch.cuda.amp.GradScaler,
    test_prompts_during_train: List[str],
    best_val_loss_0: float,
    GAS_at_best_val_loss_0: int,
    finished_steps_0: int,
    completed_updating_steps_0: int,
    model_args: dict
) -> int
```

**Parameters:**
- `model`: GPT model instance
- `tokenizer`: BPE tokenizer
- `ctx`: Autocast context
- `optimizer`: Configured optimizer
- `TrainKeys`: Training configuration
- `train_dataloader`: Training data loader
- `eval_dataloader`: Validation data loader
- `eval_size`: Number of validation samples
- `wei_list_for_all_vocab`: Token weights for loss
- `scaler`: Gradient scaler for mixed precision
- `test_prompts_during_train`: Prompts for generation during training
- `best_val_loss_0`: Initial best validation loss
- `GAS_at_best_val_loss_0`: GAS at best loss
- `finished_steps_0`: Steps already completed
- `completed_updating_steps_0`: Update steps completed
- `model_args`: Model configuration

**Returns:**
- Final completed step count

### generate_single_example_AR_LM_w_token_tokenizer

Generate text from a prompt using BPE tokenizer.

```python
def generate_single_example_AR_LM_w_token_tokenizer(
    ctx: ContextManager,
    model: nn.Module,
    tokenizer: Tokenizer,
    test_prompt: str,
    device: str,
    pred_num: int,
    max_new_tokens: int,
    pred_temp: float,
    top_k: int
) -> List[str]
```

**Parameters:**
- `ctx`: Autocast context
- `model`: GPT model
- `tokenizer`: BPE tokenizer
- `test_prompt`: Input prompt string
- `device`: Device string
- `pred_num`: Number of samples to generate
- `max_new_tokens`: Max tokens to generate
- `pred_temp`: Sampling temperature
- `top_k`: Top-k filtering

**Returns:**
- List of generated text strings

**Example:**
```python
outputs = generate_single_example_AR_LM_w_token_tokenizer(
    ctx=ctx,
    model=model,
    tokenizer=tokenizer,
    test_prompt="{Task:Pred001}={Composition:[...]}=>",
    device='cuda:0',
    pred_num=5,
    max_new_tokens=500,
    pred_temp=0.8,
    top_k=100
)
```

### evaluate_on_dataloader_for_AR_LM_GPT2

Evaluate model on validation set.

```python
def evaluate_on_dataloader_for_AR_LM_GPT2(
    ctx: ContextManager,
    model: nn.Module,
    eval_dataloader: DataLoader,
    eval_size: int,
    TrainKeys: dict,
    wei_list_for_all_vocab: torch.Tensor
) -> float
```

**Parameters:**
- `ctx`: Autocast context
- `model`: GPT model
- `eval_dataloader`: Validation data loader
- `eval_size`: Number of validation samples
- `TrainKeys`: Training configuration
- `wei_list_for_all_vocab`: Token weights

**Returns:**
- Average validation loss

---

## TestPack

Location: `AlloyGPT/TestPack.py`

### convert_one_line

Parse structured output text to extract values.

```python
def convert_one_line(
    this_reco: str,
    target_key_list: List[str]
) -> Tuple[dict, bool]
```

**Parameters:**
- `this_reco`: Generated text string
- `target_key_list`: List of keys to extract

**Returns:**
- `parsed_dict`: Dictionary of extracted values
- `safe_rec`: Boolean indicating successful parsing

**Example:**
```python
result, is_valid = convert_one_line(
    this_reco="{Task:Pred001}=...{Property:[DiffusionResistivity:+3.5e-01]}",
    target_key_list=['DiffusionResistivity', 'ThermalExpansion']
)
# result = {'DiffusionResistivity': 0.35, 'ThermalExpansion': None}
```

### Pred_on_Sentence_Test_Set_Per_Task

Run batch predictions on test set for a specific task.

```python
def Pred_on_Sentence_Test_Set_Per_Task(
    ctx: ContextManager,
    model: nn.Module,
    tokenizer: Tokenizer,
    test_data: List[str],
    task_type: str,
    TestKeys: dict,
    output_dir: str
) -> pd.DataFrame
```

**Parameters:**
- `ctx`: Autocast context
- `model`: GPT model
- `tokenizer`: BPE tokenizer
- `test_data`: List of test prompts
- `task_type`: 'CtoSP', 'CStoP', 'PtoSC', 'PStoC'
- `TestKeys`: Test configuration
- `output_dir`: Directory for output CSV

**Returns:**
- DataFrame with predictions and ground truth

---

## PostprocessPack

Location: `AlloyGPT/PostprocessPack.py`

### convert_wei_PC_to_mole_PC

Convert weight percent to mole percent.

```python
def convert_wei_PC_to_mole_PC(
    elem: str,
    weight_pct: float,
    composition: dict
) -> float
```

**Parameters:**
- `elem`: Element symbol (Al, Ni, etc.)
- `weight_pct`: Weight percent value
- `composition`: Dict of all elements and weight percents

**Returns:**
- Mole percent value

**Reference atomic weights:**
```python
atomic_weights = {
    'Al': 26.9815,
    'Ni': 58.6934,
    'Er': 167.259,
    'Zr': 91.224,
    'Y': 88.9059,
    'Yb': 173.045
}
```

### extract_phase_info_from_elem_string

Parse phase information from structure string.

```python
def extract_phase_info_from_elem_string(
    structure_str: str
) -> Dict[str, float]
```

**Parameters:**
- `structure_str`: Structure portion of output

**Returns:**
- Dict mapping phase names to mole fractions

**Supported phases:**
- FCC_A1
- AL3M_L12
- AL23NI6M4
- AL3NI1
- AL3M_D023

---

## UtilityPack

Location: `AlloyGPT/UtilityPack.py`

### create_path

Create directory if it doesn't exist.

```python
def create_path(this_path: str) -> None
```

**Parameters:**
- `this_path`: Directory path to create

### measure_model_parameters

Count trainable parameters in model.

```python
def measure_model_parameters(model: nn.Module) -> int
```

**Parameters:**
- `model`: PyTorch model

**Returns:**
- Number of trainable parameters

### add_one_line_to_file

Append text to a log file.

```python
def add_one_line_to_file(
    file_name: str,
    this_line: str,
    mode: str = 'a'
) -> None
```

**Parameters:**
- `file_name`: Path to log file
- `this_line`: Text to append
- `mode`: File open mode ('a' for append, 'w' for write)

---

## Configuration Dictionaries

### CKeys (Control Keys)

```python
CKeys = {
    'Working_Mode': int,        # 0: data prep, 1: train, 2: test, 3: test remote
    'test_mode_level': int,     # 1: test prep, 2: generate plots
    'IF_FirstRun': int,         # 1: first training, 2: resume
    'Resume_from_where': str,   # 'LAST' or 'BEST'
    'Problem_ID': int,          # 5: Mamba, 6: GPT2
    'Debug': int,               # 0: silent, 1: verbose
}
```

### TrainKeys

```python
TrainKeys = {
    'device': str,                          # 'cuda:0'
    'dtype': str,                           # 'bfloat16', 'float16', 'float32'
    'batch_size': int,                      # Per-GPU batch size
    'gradient_accumulation_steps': int,     # GAS
    'block_size': int,                      # Sequence length
    'num_train_epochs': int,
    'learning_rate': float,
    'warmup_iters': int,
    'lr_decay_iters': int,
    'min_lr': float,
    'decay_lr': bool,
    'grad_clip': float,
    'out_dir': str,
    'report_1_trai_loss_this_GAS': int,
    'report_2_vali_pred_this_GAS': int,
    'report_3_save_mode_this_GAS': int,
    'backend': str,                         # 'nccl'
}
```

### TestKeys

```python
TestKeys = {
    'out_dir': str,             # Output directory
    'num_samples': int,         # Samples to generate
    'max_new_tokens': int,      # Max generation length
    'temperature': float,       # Sampling temperature
    'top_k': int,               # Top-k filtering
    'seed': int,                # Random seed
    'device': str,              # 'cuda' or 'cpu'
    'dtype': str,               # Precision
    'compile': bool,            # PyTorch 2.0 compilation
}
```

---

**Next**: [Contributing](Contributing.md)
