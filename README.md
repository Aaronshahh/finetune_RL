# Qwen1.5-MoE-A2.7B Evaluation Script

This script evaluates the pretrained Qwen1.5-MoE-A2.7B model on four benchmarks:
- **MMLU** (Massive Multitask Language Understanding) - 5-shot evaluation
- **GSM8K** (Grade School Math 8K) - 4-shot evaluation  
- **HumanEval** (Code generation) - Pass@1 metric
- **MT-Bench** (Multi-turn conversation) - Multi-turn dialogue evaluation

## Installation

### Option 1: Using Virtual Environment (Recommended)

**Windows:**
```bash
setup_venv.bat
```

**Linux/Mac:**
```bash
chmod +x setup_venv.sh
./setup_venv.sh
```

### Option 2: Direct Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Evaluate on all benchmarks:

```bash
python evaluate_qwen.py
```

### Evaluate on specific benchmarks:

```bash
python evaluate_qwen.py --benchmarks mmlu gsm8k mt-bench
```

### Evaluate MT-Bench with custom judge model:

```bash
python evaluate_qwen.py --benchmarks mt-bench --judge-model gpt-4
```

### Evaluate with limited samples (for testing):

```bash
python evaluate_qwen.py --max-samples 10
```

### Customize few-shot examples:

```bash
python evaluate_qwen.py --mmlu-shots 5 --gsm8k-shots 4
```

### Full options:

```bash
python evaluate_qwen.py --help
```

## Output

The script will:
1. Load the Qwen1.5-MoE-A2.7B model from HuggingFace
2. Evaluate on each benchmark
3. Print accuracy results for each benchmark
4. Save results to `evaluation_results.json`

## Notes

- The script uses the Qwen chat template for generation
- MMLU evaluation uses 5-shot examples by default
- GSM8K evaluation uses 4-shot examples by default
- HumanEval uses Pass@1 metric (single generation per problem)
- MT-Bench evaluates multi-turn conversations with heuristic scoring (use `--judge-model` for GPT-4 based evaluation)
- Results are saved in JSON format for further analysis

## Virtual Environment

After setting up the virtual environment:

**Windows:**
```bash
venv\Scripts\activate.bat
```

**Linux/Mac:**
```bash
source venv/bin/activate
```

To deactivate:
```bash
deactivate
```

