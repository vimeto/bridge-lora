"""DeepEval model wrapper for running MMLU and GSM8K benchmarks."""

from typing import Optional, List, Any, Type, Union
import json
import re
import torch
import torch.nn as nn

# Try to import DeepEval's base class and Pydantic
try:
    from deepeval.models import DeepEvalBaseLLM
    DEEPEVAL_AVAILABLE = True
except ImportError:
    # Fallback if DeepEval not installed
    DeepEvalBaseLLM = object
    DEEPEVAL_AVAILABLE = False

try:
    from pydantic import BaseModel
    PYDANTIC_AVAILABLE = True
except ImportError:
    BaseModel = object
    PYDANTIC_AVAILABLE = False


class BridgeLoRAModel(DeepEvalBaseLLM if DEEPEVAL_AVAILABLE else object):
    """
    Wrapper for skip-layer connector models to work with DeepEval benchmarks.

    This wrapper extends DeepEvalBaseLLM to provide the interface expected by
    DeepEval's benchmark runners, allowing our custom models to be evaluated
    on MMLU, GSM8K, and other benchmarks.

    Uses KV caching for efficient autoregressive generation, which provides
    significant speedup compared to processing the full sequence at each step.

    Example:
        >>> model = CollaborativeSkipQwen3ForCausalLM(config, skip_mappings)
        >>> tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
        >>> wrapped = BridgeLoRAModel(model, tokenizer, use_skip_connections=True)
        >>> # Use with DeepEval benchmarks
        >>> from deepeval.benchmarks import MMLU
        >>> benchmark = MMLU()
        >>> benchmark.evaluate(wrapped)
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        use_skip_connections: bool = True,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        device: Optional[torch.device] = None,
        use_cache: bool = True,
    ):
        """
        Initialize the wrapper.

        Args:
            model: The skip-layer connector model
            tokenizer: The tokenizer for the model
            use_skip_connections: Whether to use skip connections during generation
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (0 = greedy)
            top_p: Top-p sampling parameter
            device: Device to run on (defaults to model's device)
            use_cache: Whether to use KV caching for efficient generation (default True)
        """
        self._model = model
        self.tokenizer = tokenizer
        self.use_skip_connections = use_skip_connections
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.use_cache = use_cache

        # Determine device
        if device is not None:
            self.device = device
        else:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")

        # Ensure model is on the correct device
        self._model = self._model.to(self.device)
        self._model.eval()

    def load_model(self):
        """Required by DeepEval - returns the underlying model."""
        return self._model

    def generate(
        self,
        prompt: str,
        schema: Optional[Type[Any]] = None,
        **kwargs
    ) -> Union[str, Any]:
        """
        Generate text from a prompt using KV caching for efficiency.

        If a schema (Pydantic BaseModel class) is provided, the output will be
        parsed as JSON and returned as an instance of that schema.

        Args:
            prompt: The input prompt
            schema: Optional Pydantic BaseModel class for structured output
            **kwargs: Additional generation parameters

        Returns:
            Generated text (str) if no schema, or BaseModel instance if schema provided
        """
        # Override defaults with kwargs
        max_new_tokens = kwargs.get("max_new_tokens", self.max_new_tokens)
        temperature = kwargs.get("temperature", self.temperature)
        top_p = kwargs.get("top_p", self.top_p)
        use_cache = kwargs.get("use_cache", self.use_cache)

        # If schema is provided, modify prompt to request JSON output
        if schema is not None and PYDANTIC_AVAILABLE:
            # Get the schema fields for the prompt
            schema_fields = list(schema.model_fields.keys()) if hasattr(schema, 'model_fields') else []
            json_instruction = f"\n\nRespond with ONLY a valid JSON object with these fields: {schema_fields}. No other text."
            prompt = prompt + json_instruction

        # Tokenize input
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,  # Leave room for generation
        ).to(self.device)

        input_ids = inputs["input_ids"]
        prompt_length = input_ids.size(1)
        batch_size = input_ids.size(0)

        # Initialize for generation
        generated_ids = input_ids.clone()
        past_key_values = None

        with torch.no_grad():
            for step in range(max_new_tokens):
                # Determine what to process this step
                if use_cache and past_key_values is not None:
                    # Only process the last token when using cache
                    current_input = generated_ids[:, -1:]
                else:
                    # Process full sequence on first step or when not using cache
                    current_input = generated_ids

                # Create attention mask for full sequence length
                attention_mask = torch.ones(
                    batch_size, generated_ids.size(1),
                    dtype=torch.long, device=self.device
                )

                # Forward pass
                forward_kwargs = {
                    "input_ids": current_input,
                    "attention_mask": attention_mask,
                }

                # Add skip connections parameter if supported
                if hasattr(self._model, "forward"):
                    forward_code = self._model.forward.__code__
                    if "use_skip_connections" in forward_code.co_varnames:
                        forward_kwargs["use_skip_connections"] = self.use_skip_connections
                    if "past_key_values" in forward_code.co_varnames and use_cache:
                        forward_kwargs["past_key_values"] = past_key_values
                        forward_kwargs["use_cache"] = True

                outputs = self._model(**forward_kwargs)

                # Parse outputs - handle various return formats
                if use_cache and isinstance(outputs, tuple) and len(outputs) >= 2:
                    # With cache: (logits, past_key_values) or (loss, logits, past_key_values)
                    if len(outputs) == 2:
                        logits, past_key_values = outputs
                    elif len(outputs) == 3:
                        # (loss, logits, past_key_values)
                        logits = outputs[1]
                        past_key_values = outputs[2]
                    else:
                        logits = outputs[0]
                elif isinstance(outputs, tuple):
                    # Without cache: (loss, logits) or just logits
                    logits = outputs[1] if len(outputs) > 1 else outputs[0]
                elif hasattr(outputs, "logits"):
                    logits = outputs.logits
                    if hasattr(outputs, "past_key_values"):
                        past_key_values = outputs.past_key_values
                else:
                    logits = outputs

                next_token_logits = logits[:, -1, :]

                # Apply temperature
                if temperature > 0:
                    next_token_logits = next_token_logits / temperature

                    # Apply top-p filtering
                    if top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                        cumulative_probs = torch.cumsum(
                            torch.softmax(sorted_logits, dim=-1), dim=-1
                        )
                        sorted_indices_to_remove = cumulative_probs > top_p
                        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                        sorted_indices_to_remove[..., 0] = 0

                        indices_to_remove = sorted_indices_to_remove.scatter(
                            1, sorted_indices, sorted_indices_to_remove
                        )
                        next_token_logits[indices_to_remove] = float("-inf")

                    # Sample
                    probs = torch.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    # Greedy decoding
                    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

                # Check for EOS token
                if next_token.item() == self.tokenizer.eos_token_id:
                    break

                # Append to sequence
                generated_ids = torch.cat([generated_ids, next_token], dim=-1)

        # Decode only the generated tokens
        generated_text = self.tokenizer.decode(
            generated_ids[0, prompt_length:],
            skip_special_tokens=True,
        )

        # If schema is provided, parse JSON and return model instance
        if schema is not None and PYDANTIC_AVAILABLE:
            return self._parse_schema_response(generated_text, schema)

        return generated_text

    def _parse_schema_response(self, text: str, schema: Type[Any]) -> Any:
        """
        Parse generated text as JSON and return a Pydantic model instance.

        Handles various edge cases like extra text around JSON, markdown code blocks, etc.
        """
        # Try to extract JSON from the text
        json_str = text.strip()

        # Remove markdown code blocks if present
        if json_str.startswith("```json"):
            json_str = json_str[7:]
        if json_str.startswith("```"):
            json_str = json_str[3:]
        if json_str.endswith("```"):
            json_str = json_str[:-3]
        json_str = json_str.strip()

        # Try to find JSON object in the text
        json_match = re.search(r'\{[^{}]*\}', json_str, re.DOTALL)
        if json_match:
            json_str = json_match.group()

        try:
            # Parse JSON
            data = json.loads(json_str)
            # Create and return schema instance
            return schema(**data)
        except (json.JSONDecodeError, TypeError, ValueError) as e:
            # If parsing fails, try to extract the answer from text
            # This is a fallback for when the model doesn't produce valid JSON
            schema_fields = list(schema.model_fields.keys()) if hasattr(schema, 'model_fields') else []

            # Create a minimal valid response with the first answer letter found
            # This helps with MMLU where the model might just output "A" or "B"
            default_data = {}
            for field in schema_fields:
                if field.lower() == 'answer':
                    # For MMLU-style answers, try to extract A/B/C/D
                    answer_match = re.search(r'\b([A-D])\b', text.upper())
                    if answer_match:
                        default_data[field] = answer_match.group(1)
                    else:
                        # Just use the first character if it's A-D
                        first_char = text.strip()[:1].upper()
                        if first_char in 'ABCD':
                            default_data[field] = first_char
                        else:
                            default_data[field] = "A"  # Default to A
                else:
                    default_data[field] = ""

            try:
                return schema(**default_data)
            except Exception:
                # Last resort: create with all empty strings
                return schema(**{f: "" for f in schema_fields})

    async def a_generate(
        self,
        prompt: str,
        schema: Optional[Type[Any]] = None,
        **kwargs
    ) -> Union[str, Any]:
        """Async version of generate (required by DeepEval)."""
        return self.generate(prompt, schema=schema, **kwargs)

    def get_model_name(self) -> str:
        """Return the model name for logging."""
        if hasattr(self._model, "config") and hasattr(self._model.config, "model_type"):
            base_name = self._model.config.model_type
        else:
            base_name = self._model.__class__.__name__

        skip_str = "skip" if self.use_skip_connections else "no-skip"
        return f"BridgeLoRA-{base_name}-{skip_str}"

    def batch_generate(self, prompts: List[str], **kwargs) -> List[str]:
        """
        Generate text for multiple prompts.

        Note: This processes prompts sequentially. For efficiency,
        consider using batch processing with proper padding.
        """
        return [self.generate(prompt, **kwargs) for prompt in prompts]


def test_generation(wrapped_model: BridgeLoRAModel, num_tests: int = 3) -> bool:
    """
    Test that generation works correctly before running benchmarks.

    Args:
        wrapped_model: The wrapped model to test
        num_tests: Number of test prompts to try

    Returns:
        True if all tests passed, False otherwise
    """
    test_prompts = [
        "The capital of France is",
        "1 + 1 =",
        "Once upon a time,",
        "The quick brown fox",
        "In mathematics, pi is approximately",
    ][:num_tests]

    print("\n" + "=" * 60)
    print("GENERATION TEST (verifying model produces valid output)")
    print("=" * 60)

    all_passed = True
    for i, prompt in enumerate(test_prompts):
        try:
            # Generate with limited tokens for testing
            output = wrapped_model.generate(prompt, max_new_tokens=20)
            print(f"\nTest {i+1}:")
            print(f"  Prompt: '{prompt}'")
            print(f"  Output: '{output}'")

            if not output or len(output.strip()) == 0:
                print(f"  WARNING: Empty output!")
                all_passed = False
            else:
                print(f"  Status: OK ({len(output)} chars)")

        except Exception as e:
            print(f"\nTest {i+1}: FAILED")
            print(f"  Prompt: '{prompt}'")
            print(f"  Error: {e}")
            all_passed = False

    print("\n" + "=" * 60)
    if all_passed:
        print("All generation tests PASSED")
    else:
        print("Some generation tests FAILED - benchmark results may be unreliable")
    print("=" * 60 + "\n")

    return all_passed
