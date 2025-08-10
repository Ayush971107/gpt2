# GPT-2 124M Parameter Model Implementation

A comprehensive implementation of OpenAI's GPT-2 model with 124M parameters, featuring state-of-the-art training optimizations and evaluation on the HellaSwag benchmark.

## 🏗️ Model Architecture

### Overview
This implementation follows the original GPT-2 architecture as described in "Language Models are Unsupervised Multitask Learners" by Radford et al. The model is a decoder-only transformer that processes text autoregressively.

### Architecture Specifications
- **Model Size**: 124M parameters
- **Layers**: 12 transformer blocks
- **Attention Heads**: 12 heads
- **Embedding Dimension**: 768
- **Vocabulary Size**: 50,304 tokens (50,000 BPE merges + 256 byte tokens + 1 end-of-text token)
- **Maximum Sequence Length**: 1,024 tokens
- **Activation Function**: GELU (approximate='tanh')

### Key Components

#### 1. Causal Self-Attention
```python
class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        # Key, query, value projections for all heads
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
```

**Features:**
- **Flash Attention**: Utilizes PyTorch's `F.scaled_dot_product_attention` with `is_causal=True` for efficient attention computation
- **Multi-head attention**: 12 attention heads with 64-dimensional head size
- **Causal masking**: Ensures the model can only attend to previous tokens

#### 2. Transformer Blocks
```python
class Block(nn.Module):
    def __init__(self, config):
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)
```

**Structure:**
- Pre-norm architecture with LayerNorm before attention and MLP
- Residual connections around each sub-block
- MLP with 4x expansion factor (768 → 3,072 → 768)

#### 3. MLP Components
```python
class MLP(nn.Module):
    def __init__(self, config):
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
```

**Features:**
- **GELU Activation**: Uses the approximate tanh version for efficiency
- **4x Expansion**: Hidden dimension is 4 times the embedding dimension
- **Weight Sharing**: Input and output embeddings share weights with the language model head

### Weight Initialization
- **Linear Layers**: Normal distribution with σ = 0.02
- **Attention/MLP Projections**: Scaled by `(2 * n_layer)^(-0.5)` for stability
- **Embeddings**: Normal distribution with σ = 0.02

## 🚀 Training Optimizations

### 1. PyTorch Compile (Optional)
```python
use_compile = False  # torch.compile interferes with HellaSwag eval and Generation
if use_compile:
    model = torch.compile(model)
```
- **Note**: Currently disabled due to compatibility issues with evaluation and generation
- **Future**: Will be enabled once compatibility issues are resolved

### 2. Mixed Precision Training
```python
with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
    logits, loss = model(x, y)
```
- **Autocast**: Automatic mixed precision using bfloat16
- **Benefits**: Reduced memory usage, faster training on modern GPUs
- **Device Support**: Automatically detects CUDA vs CPU

### 3. Flash Attention
```python
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```
- **Implementation**: Native PyTorch 2.0+ scaled dot-product attention
- **Causal Masking**: Built-in causal attention for autoregressive models
- **Performance**: Significant speedup over manual attention implementation

### 4. High Precision Matrix Multiplication
```python
torch.set_float32_matmul_precision('high')
```
- **TF32**: Enables TensorFloat-32 precision for matrix multiplications
- **Performance**: Faster computation with minimal precision loss on Ampere+ GPUs

### 5. Fused Optimizers
```python
fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
use_fused = fused_available and device_type == "cuda"
optimizer = torch.optim.AdamW(..., fused=use_fused)
```
- **Fused AdamW**: Automatically uses fused version when available on CUDA
- **Benefits**: Reduced memory bandwidth and faster training

### 6. Gradient Accumulation
```python
total_batch_size = 524288  # 2^19, ~0.5M tokens
B = 64  # micro batch size
T = 1024  # sequence length
grad_accum_steps = total_batch_size // (B * T * ddp_world_size)
```
- **Effective Batch Size**: 524,288 tokens (0.5M)
- **Micro Batch**: 64 sequences × 1,024 tokens = 65,536 tokens
- **Gradient Accumulation**: Automatically calculated based on world size

## 🌐 Distributed Training

### Distributed Data Parallel (DDP)
```python
# Launch command for 8 GPUs:
# torchrun --standalone --nproc_per_node=8 train_gpt2.py

if ddp:
    init_process_group(backend='nccl')
    model = DDP(model, device_ids=[ddp_local_rank])
```

**Features:**
- **NCCL Backend**: Optimized for NVIDIA GPUs
- **Automatic Setup**: Uses environment variables from `torchrun`
- **Gradient Synchronization**: Automatic gradient all-reduce across processes
- **Checkpointing**: Only master process saves checkpoints

**Environment Variables:**
- `RANK`: Global rank across all nodes
- `LOCAL_RANK`: Local rank within the current node
- `WORLD_SIZE`: Total number of processes

### Multi-GPU Training
- **Scalability**: Tested with 8 GPUs
- **Memory Efficiency**: Each GPU processes micro-batches independently
- **Synchronization**: Gradients synchronized every gradient accumulation step

## 📊 Hyperparameter Optimization

### Learning Rate Schedule
```python
max_lr = 6e-4
min_lr = max_lr * 0.1
warmup_steps = 715
max_steps = 19073
```

**Schedule Components:**
1. **Linear Warmup**: 715 steps from 0 to 6e-4
2. **Cosine Decay**: Smooth decay to 6e-4 × 0.1 = 6e-5
3. **Total Steps**: 19,073 steps (~1 epoch on 10B token dataset)

### Optimizer Configuration
```python
optimizer = torch.optim.AdamW(
    lr=6e-4,
    betas=(0.9, 0.95),
    eps=1e-8,
    weight_decay=0.1
)
```

**Parameters:**
- **Learning Rate**: 6e-4 (peak)
- **Beta Values**: (0.9, 0.95) for momentum
- **Epsilon**: 1e-8 for numerical stability
- **Weight Decay**: 0.1 with selective application

**Weight Decay Strategy:**
- **Decay**: All 2D parameters (weights in linear layers, embeddings)
- **No Decay**: 1D parameters (biases, layer norm parameters)

### Training Configuration
- **Batch Size**: 524,288 tokens (0.5M)
- **Sequence Length**: 1,024 tokens
- **Micro Batch Size**: 64 sequences
- **Gradient Clipping**: 1.0 (L2 norm)
- **Validation Frequency**: Every 250 steps
- **Checkpoint Frequency**: Every 5,000 steps

## 📚 Dataset and DataLoader

### FineWeb Dataset
- **Source**: Educational web content (10B tokens)
- **Format**: Pre-tokenized numpy arrays using GPT-2 tokenizer
- **Directory**: `edu_fineweb10B/`
- **Sharding**: Multiple shard files for efficient loading

### DataLoader Implementation
```python
class DataLoaderLite:
    def __init__(self, B, T, process_rank, num_processes, split):
        # B: batch size, T: sequence length
        # process_rank: DDP rank, num_processes: world size
```

**Features:**
- **Shard-based Loading**: Automatically cycles through dataset shards
- **DDP Integration**: Each process loads different data shards
- **Memory Efficient**: Loads one shard at a time
- **Automatic Reset**: Handles shard boundaries seamlessly

**Data Flow:**
1. Load tokens from current shard
2. Extract sequences of length T
3. Create input-target pairs (shifted by 1)
4. Advance position across processes
5. Switch to next shard when needed

### Tokenization
- **Tokenizer**: GPT-2 BPE tokenizer via `tiktoken`
- **Vocabulary**: 50,304 tokens
- **Special Tokens**: `<|endoftext|>` for sequence boundaries

## 🧪 Evaluation and Metrics

### HellaSwag Benchmark
The model is evaluated on the HellaSwag dataset, which tests commonsense reasoning through sentence completion tasks.

**Dataset Details:**
- **Size**: 10,042 validation examples
- **Format**: Context + 4 possible completions
- **Task**: Predict the most likely completion
- **Metrics**: Accuracy and normalized accuracy

**Evaluation Method:**
```python
def get_most_likely_row(tokens, mask, logits):
    # Calculate autoregressive loss for completion regions
    # Return completion with lowest average loss
```

**Baseline Performance:**
- **GPT-2 (124M)**: 28.59% accuracy, 29.55% normalized accuracy
- **GPT-2-XL (1558M)**: 38.42% accuracy, 48.93% normalized accuracy

### Validation Metrics
- **Loss Tracking**: Validation loss every 250 steps
- **Generation Samples**: Text generation every 250 steps
- **HellaSwag**: Accuracy evaluation every 250 steps

### Text Generation
```python
# Top-k sampling with k=50
topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
ix = torch.multinomial(topk_probs, 1, generator=sample_rng)
```
- **Sampling**: Top-k sampling with k=50
- **Temperature**: Default (no temperature scaling)
- **Max Length**: 32 tokens
- **Examples**: 4 sequences per evaluation

## 🚀 Training Commands

### Single GPU Training
```bash
python train_gpt2.py
```

### Multi-GPU Training (8 GPUs)
```bash
torchrun --standalone --nproc_per_node=8 train_gpt2.py
```

### HellaSwag Evaluation
```bash
python hellaswag.py -m gpt2 -d cuda
```

## 📁 Project Structure

```
gpt2/
├── train_gpt2.py      # Main training script with GPT-2 implementation
├── fineweb.py         # FineWeb dataset utilities
├── hellaswag.py       # HellaSwag evaluation script
└── README.md          # This documentation
```

## 🔧 Requirements

- **PyTorch**: 2.0+ (for Flash Attention and torch.compile)
- **CUDA**: 11.8+ (for distributed training and optimizations)
- **Dependencies**: tiktoken, transformers, numpy, tqdm

## 📈 Performance Characteristics

### Training Speed
- **Tokens/Second**: Optimized for maximum throughput
- **Memory Usage**: Efficient with gradient accumulation and mixed precision
- **Scalability**: Linear scaling with number of GPUs

### Model Quality
- **Loss Convergence**: Stable training with cosine learning rate decay
- **Validation**: Regular evaluation prevents overfitting
- **Benchmarks**: Competitive performance on HellaSwag

## 🎯 Future Improvements

1. **Enable torch.compile**: Resolve compatibility issues for faster training
2. **Additional Benchmarks**: Evaluate on more language modeling tasks
3. **Model Variants**: Support for different model sizes (350M, 774M, 1558M)
4. **Advanced Optimizations**: Explore additional memory and speed optimizations

## 📚 References

- **GPT-2 Paper**: "Language Models are Unsupervised Multitask Learners" (Radford et al., 2019)
- **HellaSwag**: "HellaSwag: Can a Machine Really Finish Your Sentence?" (Zellers et al., 2019)
- **Flash Attention**: "FlashAttention: Fast and Memory-Efficient Exact Attention" (Dao et al., 2022)
- **PyTorch 2.0**: "PyTorch 2.0: Our next generation release" (Meta AI, 2022)

---

This implementation represents a production-ready GPT-2 training pipeline with state-of-the-art optimizations, making it suitable for both research and production use cases. The modular design allows for easy experimentation with different configurations and the distributed training setup enables efficient scaling across multiple GPUs. 