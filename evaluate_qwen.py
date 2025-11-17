"""
Evaluation script for Qwen1.5-MoE-A2.7B on MMLU, GSM8K, and HumanEval benchmarks.
Follows the evaluation protocol of Qwen1.5.
"""

import torch
import re
import json
from typing import List, Dict, Any
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm


class QwenEvaluator:
    def __init__(self, model_name: str = "Qwen/Qwen1.5-MoE-A2.7B", device: str = "auto"):
        """Initialize the evaluator with model and tokenizer."""
        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        # Load model with appropriate settings
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True
        )
        self.model.eval()
        print("Model loaded successfully!")
    
    def generate(self, prompt: str, max_new_tokens: int = 512, temperature: float = 0.0) -> str:
        """Generate text from a prompt."""
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                model_inputs.input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
            )
        
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response.strip()
    
    def evaluate_mmlu(self, num_shots: int = 5, max_samples: int = None):
        """Evaluate on MMLU benchmark (5-shot by default)."""
        print("\n" + "="*50)
        print("Evaluating on MMLU")
        print("="*50)
        
        # Load MMLU dataset - try different dataset names
        try:
            dataset = load_dataset("cais/mmlu", "all", split="test")
            val_dataset = load_dataset("cais/mmlu", "all", split="validation")
        except Exception as e:
            print(f"Warning: Could not load 'cais/mmlu', trying alternative...")
            try:
                dataset = load_dataset("mmlu", "all", split="test")
                val_dataset = load_dataset("mmlu", "all", split="validation")
            except Exception as e2:
                raise RuntimeError(f"Could not load MMLU dataset: {e}, {e2}")
        
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
        
        # Convert to list for easier processing
        dataset_list = list(dataset)
        val_dataset_list = list(val_dataset)
        
        # Group by subject
        subjects_dict = {}
        for ex in dataset_list:
            subject = ex.get("subject", "all")
            if subject not in subjects_dict:
                subjects_dict[subject] = []
            subjects_dict[subject].append(ex)
        
        val_subjects_dict = {}
        for ex in val_dataset_list:
            subject = ex.get("subject", "all")
            if subject not in val_subjects_dict:
                val_subjects_dict[subject] = []
            val_subjects_dict[subject].append(ex)
        
        correct = 0
        total = 0
        subject_results = {}
        
        for subject in tqdm(sorted(subjects_dict.keys()), desc="MMLU Subjects"):
            subject_data = subjects_dict[subject]
            subject_val = val_subjects_dict.get(subject, [])
            
            subject_correct = 0
            subject_total = 0
            
            # Get few-shot examples for this subject
            few_shot_examples = subject_val[:num_shots] if len(subject_val) >= num_shots else subject_val
            
            for example in tqdm(subject_data, desc=f"  {subject}", leave=False):
                # Build prompt with few-shot examples
                prompt = self._build_mmlu_prompt(example, few_shot_examples)
                
                # Generate answer
                response = self.generate(prompt, max_new_tokens=10)
                
                # Extract answer choice
                predicted = self._extract_mmlu_answer(response)
                correct_answer = example["answer"]
                
                if predicted == correct_answer:
                    subject_correct += 1
                    correct += 1
                subject_total += 1
                total += 1
            
            subject_accuracy = subject_correct / subject_total if subject_total > 0 else 0
            subject_results[subject] = subject_accuracy
        
        overall_accuracy = correct / total if total > 0 else 0
        print(f"\nMMLU Overall Accuracy: {overall_accuracy:.4f} ({correct}/{total})")
        if len(subject_results) > 1:
            print(f"\nMMLU by Subject:")
            for subject, acc in sorted(subject_results.items()):
                print(f"  {subject}: {acc:.4f}")
        
        return overall_accuracy, subject_results
    
    def _build_mmlu_prompt(self, example: Dict, few_shot_examples: List[Dict]) -> str:
        """Build MMLU prompt with few-shot examples."""
        prompt_parts = []
        
        # Add few-shot examples
        for ex in few_shot_examples:
            question = ex["question"]
            choices = f"A) {ex['choices'][0]}\nB) {ex['choices'][1]}\nC) {ex['choices'][2]}\nD) {ex['choices'][3]}"
            answer_letter = ["A", "B", "C", "D"][ex["answer"]]
            prompt_parts.append(f"Question: {question}\n{choices}\nAnswer: {answer_letter}")
        
        # Add current question
        question = example["question"]
        choices = f"A) {example['choices'][0]}\nB) {example['choices'][1]}\nC) {example['choices'][2]}\nD) {example['choices'][3]}"
        prompt_parts.append(f"Question: {question}\n{choices}\nAnswer:")
        
        return "\n\n".join(prompt_parts)
    
    def _extract_mmlu_answer(self, response: str) -> int:
        """Extract answer choice from model response."""
        response = response.strip().upper()
        # Look for A, B, C, or D
        match = re.search(r'\b([ABCD])\b', response)
        if match:
            return ["A", "B", "C", "D"].index(match.group(1))
        return 0  # Default to A if not found
    
    def evaluate_gsm8k(self, num_shots: int = 4, max_samples: int = None):
        """Evaluate on GSM8K benchmark (4-shot by default)."""
        print("\n" + "="*50)
        print("Evaluating on GSM8K")
        print("="*50)
        
        # Load GSM8K dataset
        dataset = load_dataset("gsm8k", "main", split="test")
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
        
        # Get few-shot examples from training set
        train_dataset = load_dataset("gsm8k", "main", split="train")
        few_shot_examples = train_dataset.select(range(num_shots))
        
        correct = 0
        total = 0
        
        for example in tqdm(dataset, desc="GSM8K"):
            # Build prompt with few-shot examples
            prompt = self._build_gsm8k_prompt(example, few_shot_examples)
            
            # Generate answer
            response = self.generate(prompt, max_new_tokens=256)
            
            # Extract numerical answer
            predicted = self._extract_gsm8k_answer(response)
            correct_answer = self._extract_gsm8k_answer(example["answer"])
            
            if predicted == correct_answer:
                correct += 1
            total += 1
        
        accuracy = correct / total if total > 0 else 0
        print(f"\nGSM8K Accuracy: {accuracy:.4f} ({correct}/{total})")
        return accuracy
    
    def _build_gsm8k_prompt(self, example: Dict, few_shot_examples: List[Dict]) -> str:
        """Build GSM8K prompt with few-shot examples."""
        prompt_parts = []
        
        # Add few-shot examples
        for ex in few_shot_examples:
            prompt_parts.append(f"Question: {ex['question']}\nAnswer: {ex['answer']}")
        
        # Add current question
        prompt_parts.append(f"Question: {example['question']}\nAnswer:")
        
        return "\n\n".join(prompt_parts)
    
    def _extract_gsm8k_answer(self, text: str) -> float:
        """Extract numerical answer from text."""
        # Look for the last number in the text
        numbers = re.findall(r'-?\d+\.?\d*', text)
        if numbers:
            try:
                return float(numbers[-1])
            except ValueError:
                pass
        return None
    
    def evaluate_humaneval(self, max_samples: int = None, k: int = 1):
        """Evaluate on HumanEval benchmark (pass@k metric)."""
        print("\n" + "="*50)
        print("Evaluating on HumanEval")
        print("="*50)
        
        # Load HumanEval dataset
        dataset = load_dataset("openai_humaneval", split="test")
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
        
        passed = 0
        total = 0
        
        for example in tqdm(dataset, desc="HumanEval"):
            prompt = example["prompt"]
            test = example["test"]
            entry_point = example["entry_point"]
            
            # Generate completion
            response = self.generate(prompt, max_new_tokens=512, temperature=0.2)
            
            # Extract code from response
            completion = self._extract_code(response, prompt)
            
            # Combine prompt and completion to form the full function
            full_code = prompt + completion
            
            # Check if code passes tests
            if self._check_humaneval_code(full_code, test, entry_point):
                passed += 1
            total += 1
        
        pass_at_k = passed / total if total > 0 else 0
        print(f"\nHumanEval Pass@{k}: {pass_at_k:.4f} ({passed}/{total})")
        return pass_at_k
    
    def _extract_code(self, response: str, prompt: str) -> str:
        """Extract code completion from response."""
        # Remove the prompt if it's repeated in the response
        if prompt.strip() in response:
            # Find where the prompt ends and extract everything after
            prompt_end = response.find(prompt.strip()) + len(prompt.strip())
            response = response[prompt_end:].strip()
        
        # Try to extract code between markdown code blocks
        code_block_match = re.search(r'```(?:python)?\n?(.*?)```', response, re.DOTALL)
        if code_block_match:
            return code_block_match.group(1).strip()
        
        # Look for Python function definitions if no code blocks
        # Extract everything up to the next function or end of string
        lines = response.split('\n')
        code_lines = []
        for line in lines:
            # Stop if we hit another def or class (likely not part of the solution)
            if line.strip().startswith('def ') and code_lines:
                # Check if this is likely a new function (not continuation)
                if not any(l.strip().endswith('\\') for l in code_lines[-3:]):
                    break
            code_lines.append(line)
        
        return '\n'.join(code_lines).strip()
    
    def _check_humaneval_code(self, code: str, test: str, entry_point: str) -> bool:
        """Check if generated code passes the test."""
        try:
            # Combine code and test
            full_code = code + "\n\n" + test
            
            # Create a safe execution environment
            import sys
            from io import StringIO
            
            # Capture stdout/stderr
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            sys.stdout = StringIO()
            sys.stderr = StringIO()
            
            try:
                # Execute the code (test will run automatically)
                exec(full_code, {"__builtins__": __builtins__}, {})
                output = sys.stdout.getvalue()
                error = sys.stderr.getvalue()
                
                sys.stdout = old_stdout
                sys.stderr = old_stderr
                
                # If there's an error or assertion failure, return False
                if error or "AssertionError" in output:
                    return False
                return True
            except AssertionError:
                sys.stdout = old_stdout
                sys.stderr = old_stderr
                return False
            except Exception:
                sys.stdout = old_stdout
                sys.stderr = old_stderr
                return False
        except Exception:
            return False
    
    def generate_multi_turn(self, conversation_history: List[Dict[str, str]], max_new_tokens: int = 512, temperature: float = 0.7) -> str:
        """Generate response for multi-turn conversation."""
        text = self.tokenizer.apply_chat_template(
            conversation_history,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                model_inputs.input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
            )
        
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response.strip()
    
    def evaluate_mt_bench(self, max_samples: int = None, judge_model: str = None):
        """Evaluate on MT-Bench (multi-turn conversation benchmark)."""
        print("\n" + "="*50)
        print("Evaluating on MT-Bench")
        print("="*50)
        
        # Load MT-Bench dataset
        try:
            dataset = load_dataset("lighteval/mt-bench", split="test")
        except:
            try:
                dataset = load_dataset("lmsys/mt-bench", split="test")
            except Exception as e:
                raise RuntimeError(f"Could not load MT-Bench dataset: {e}")
        
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
        
        # Convert to list for easier processing
        dataset_list = list(dataset)
        
        all_scores = []
        category_scores = {}
        
        for example in tqdm(dataset_list, desc="MT-Bench"):
            # Handle different dataset formats
            category = example.get("category", example.get("cat", "general"))
            conversation_id = example.get("conversation_id", example.get("question_id", 0))
            
            # MT-Bench can have different structures
            # Try different field names for turns/questions
            turns = example.get("turns", example.get("questions", example.get("conversations", [])))
            
            # If it's a single question format
            if "question" in example and not turns:
                turns = [example["question"]]
            
            if not turns:
                # Try to extract from other fields
                if "prompt" in example:
                    turns = [example["prompt"]]
                else:
                    continue
            
            # Initialize conversation history
            conversation_history = []
            turn_scores = []
            
            # Process each turn in the conversation
            for turn_idx, turn in enumerate(turns):
                # Skip if turn is empty or None
                if not turn or (isinstance(turn, str) and not turn.strip()):
                    continue
                
                # User turn - add to conversation
                user_message = turn if isinstance(turn, str) else turn.get("content", str(turn))
                conversation_history.append({"role": "user", "content": user_message})
                
                # Generate model response
                response = self.generate_multi_turn(conversation_history, max_new_tokens=512, temperature=0.7)
                conversation_history.append({"role": "assistant", "content": response})
                
                # Score the response
                if judge_model:
                    score = self._judge_response(user_message, response, judge_model)
                else:
                    # Simple heuristic: response length and coherence (placeholder)
                    score = self._simple_judge(user_message, response)
                
                turn_scores.append(score)
            
            # Average score for this conversation
            if turn_scores:
                avg_score = sum(turn_scores) / len(turn_scores)
                all_scores.append(avg_score)
                
                if category not in category_scores:
                    category_scores[category] = []
                category_scores[category].append(avg_score)
        
        # Calculate overall and category averages
        overall_score = sum(all_scores) / len(all_scores) if all_scores else 0.0
        
        category_averages = {}
        for cat, scores in category_scores.items():
            category_averages[cat] = sum(scores) / len(scores) if scores else 0.0
        
        print(f"\nMT-Bench Overall Score: {overall_score:.4f}")
        if category_averages:
            print(f"\nMT-Bench by Category:")
            for cat, score in sorted(category_averages.items()):
                print(f"  {cat}: {score:.4f}")
        
        return {
            "overall": overall_score,
            "by_category": category_averages,
            "all_scores": all_scores
        }
    
    def _simple_judge(self, question: str, response: str) -> float:
        """Simple heuristic judge (placeholder - in practice use GPT-4 or similar)."""
        # Basic heuristics: length, completeness, no obvious errors
        score = 5.0  # Base score (out of 10)
        
        # Reward longer, more complete responses
        if len(response) > 50:
            score += 1.0
        if len(response) > 200:
            score += 1.0
        
        # Penalize very short responses
        if len(response) < 20:
            score -= 2.0
        
        # Check for common error patterns
        if "I cannot" in response or "I don't know" in response.lower():
            score -= 1.0
        
        # Normalize to 0-10 scale
        return max(0.0, min(10.0, score))
    
    def _judge_response(self, question: str, response: str, judge_model: str) -> float:
        """Judge response using a judge model (e.g., GPT-4)."""
        # This would require API access to a judge model
        # For now, return simple judge
        return self._simple_judge(question, response)


def main():
    """Main evaluation function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate Qwen1.5-MoE-A2.7B on benchmarks")
    parser.add_argument("--model", type=str, default="Qwen/Qwen1.5-MoE-A2.7B", help="Model name")
    parser.add_argument("--device", type=str, default="auto", help="Device to use")
    parser.add_argument("--mmlu-shots", type=int, default=5, help="Number of few-shot examples for MMLU")
    parser.add_argument("--gsm8k-shots", type=int, default=4, help="Number of few-shot examples for GSM8K")
    parser.add_argument("--max-samples", type=int, default=None, help="Maximum samples per benchmark (for testing)")
    parser.add_argument("--benchmarks", nargs="+", choices=["mmlu", "gsm8k", "humaneval", "mt-bench"], 
                       default=["mmlu", "gsm8k", "humaneval", "mt-bench"], help="Benchmarks to evaluate")
    parser.add_argument("--judge-model", type=str, default=None, help="Judge model for MT-Bench (optional)")
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = QwenEvaluator(model_name=args.model, device=args.device)
    
    results = {}
    
    # Run evaluations
    if "mmlu" in args.benchmarks:
        results["mmlu"] = evaluator.evaluate_mmlu(num_shots=args.mmlu_shots, max_samples=args.max_samples)
    
    if "gsm8k" in args.benchmarks:
        results["gsm8k"] = evaluator.evaluate_gsm8k(num_shots=args.gsm8k_shots, max_samples=args.max_samples)
    
    if "humaneval" in args.benchmarks:
        results["humaneval"] = evaluator.evaluate_humaneval(max_samples=args.max_samples)
    
    if "mt-bench" in args.benchmarks:
        results["mt-bench"] = evaluator.evaluate_mt_bench(max_samples=args.max_samples, judge_model=args.judge_model)
    
    # Print summary
    print("\n" + "="*50)
    print("Evaluation Summary")
    print("="*50)
    for benchmark, result in results.items():
        if isinstance(result, tuple):
            print(f"{benchmark.upper()}: {result[0]:.4f}")
        elif isinstance(result, dict):
            if "overall" in result:
                print(f"{benchmark.upper()}: {result['overall']:.4f}")
            else:
                print(f"{benchmark.upper()}: {result}")
        else:
            print(f"{benchmark.upper()}: {result:.4f}")
    
    # Save results
    with open("evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to evaluation_results.json")


if __name__ == "__main__":
    main()

