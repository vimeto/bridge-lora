"""Tests for training utilities."""

import math
import os
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from src.training.utils import (
    DEFAULT_EFFECTIVE_BATCH_SIZE,
    MAX_LOSS_FOR_PPL,
    MetricsAccumulator,
    compute_grad_accum_steps,
    compute_perplexity,
    get_device_id_for_distributed,
    get_grad_norm,
    get_hf_model_id,
    is_main_process,
    load_dataset_distributed,
    safe_divide,
)


class TestIsMainProcess:
    """Tests for is_main_process function."""

    def test_returns_true_when_not_distributed(self):
        """When distributed is not initialized, should return True."""
        with patch("src.training.utils.dist.is_initialized", return_value=False):
            assert is_main_process() is True

    def test_returns_true_when_rank_zero(self):
        """When distributed and rank 0, should return True."""
        with patch("src.training.utils.dist.is_initialized", return_value=True):
            with patch("src.training.utils.dist.get_rank", return_value=0):
                assert is_main_process() is True

    def test_returns_false_when_not_rank_zero(self):
        """When distributed and not rank 0, should return False."""
        with patch("src.training.utils.dist.is_initialized", return_value=True):
            with patch("src.training.utils.dist.get_rank", return_value=1):
                assert is_main_process() is False


class TestComputeGradAccumSteps:
    """Tests for compute_grad_accum_steps function."""

    def test_explicit_grad_accum_steps(self):
        """Explicit grad_accum_steps takes precedence."""
        result = compute_grad_accum_steps(
            batch_size=8,
            world_size=4,
            effective_batch_size=512,
            grad_accum_steps=4,
        )
        assert result == 4

    def test_zero_grad_accum_uses_default(self):
        """Zero grad_accum_steps treated as unset, uses default."""
        # When grad_accum_steps=0 (falsy), it falls through to default calculation
        result = compute_grad_accum_steps(
            batch_size=8,
            world_size=4,
            grad_accum_steps=0,
        )
        # batch_size=8, world_size=4 -> total=32
        # default=256 -> grad_accum = ceil(256/32) = 8
        expected = math.ceil(DEFAULT_EFFECTIVE_BATCH_SIZE / 32)
        assert result == expected

    def test_effective_batch_size_calculation(self):
        """Calculate grad accum from effective batch size."""
        # batch_size=8, world_size=4 -> total=32
        # effective=256 -> grad_accum = ceil(256/32) = 8
        result = compute_grad_accum_steps(
            batch_size=8,
            world_size=4,
            effective_batch_size=256,
        )
        assert result == 8

    def test_effective_batch_size_rounding_up(self):
        """Should round up when not evenly divisible."""
        # batch_size=8, world_size=4 -> total=32
        # effective=100 -> grad_accum = ceil(100/32) = 4
        result = compute_grad_accum_steps(
            batch_size=8,
            world_size=4,
            effective_batch_size=100,
        )
        assert result == 4

    def test_default_effective_batch_size(self):
        """When no effective batch size, use default."""
        # batch_size=8, world_size=4 -> total=32
        # default=256 -> grad_accum = ceil(256/32) = 8
        result = compute_grad_accum_steps(batch_size=8, world_size=4)
        assert result == math.ceil(DEFAULT_EFFECTIVE_BATCH_SIZE / 32)

    def test_single_gpu_large_batch(self):
        """Single GPU with large batch needs no accumulation."""
        result = compute_grad_accum_steps(
            batch_size=256,
            world_size=1,
            effective_batch_size=256,
        )
        assert result == 1


class TestComputePerplexity:
    """Tests for compute_perplexity function."""

    def test_normal_loss(self):
        """Perplexity should be exp(loss)."""
        loss = 2.5
        expected = math.exp(2.5)
        assert compute_perplexity(loss) == pytest.approx(expected)

    def test_zero_loss(self):
        """Zero loss should give perplexity of 1."""
        assert compute_perplexity(0.0) == 1.0

    def test_capped_loss(self):
        """Very high loss should be capped."""
        loss = 100.0
        expected = math.exp(MAX_LOSS_FOR_PPL)
        assert compute_perplexity(loss) == pytest.approx(expected)

    def test_exactly_max_loss(self):
        """Loss exactly at max should not be capped."""
        loss = MAX_LOSS_FOR_PPL
        expected = math.exp(MAX_LOSS_FOR_PPL)
        assert compute_perplexity(loss) == pytest.approx(expected)


class TestGetGradNorm:
    """Tests for get_grad_norm function."""

    def test_simple_model(self):
        """Test gradient norm on a simple model."""
        model = nn.Linear(10, 5)
        # Create fake gradients
        for p in model.parameters():
            p.grad = torch.ones_like(p)

        norm = get_grad_norm(model)
        # weight: 10*5=50 ones, bias: 5 ones -> total 55 ones
        # sqrt(55) ~= 7.416
        expected = math.sqrt(55)
        assert norm == pytest.approx(expected)

    def test_no_gradients(self):
        """Model with no gradients should return 0."""
        model = nn.Linear(10, 5)
        assert get_grad_norm(model) == 0.0

    def test_partial_gradients(self):
        """Only count parameters with gradients."""
        model = nn.Linear(10, 5)
        # Only set gradient on weight, not bias
        model.weight.grad = torch.ones_like(model.weight)
        norm = get_grad_norm(model)
        expected = math.sqrt(50)  # 10*5 ones
        assert norm == pytest.approx(expected)


class TestGetDeviceIdForDistributed:
    """Tests for get_device_id_for_distributed function."""

    def test_no_rocr_visible_devices(self):
        """Without ROCR_VISIBLE_DEVICES, use local_rank."""
        with patch.dict(os.environ, {}, clear=True):
            # Remove ROCR_VISIBLE_DEVICES if present
            os.environ.pop("ROCR_VISIBLE_DEVICES", None)
            assert get_device_id_for_distributed(3) == 3

    def test_with_rocr_visible_devices(self):
        """With ROCR_VISIBLE_DEVICES, always return 0."""
        with patch.dict(os.environ, {"ROCR_VISIBLE_DEVICES": "0"}):
            assert get_device_id_for_distributed(3) == 0


class TestSafeDivide:
    """Tests for safe_divide function."""

    def test_normal_division(self):
        """Normal division should work."""
        assert safe_divide(10.0, 2.0) == 5.0

    def test_zero_denominator_default(self):
        """Zero denominator returns default."""
        assert safe_divide(10.0, 0.0) == 0.0

    def test_zero_denominator_custom_default(self):
        """Zero denominator with custom default."""
        assert safe_divide(10.0, 0.0, default=-1.0) == -1.0

    def test_zero_numerator(self):
        """Zero numerator should return 0."""
        assert safe_divide(0.0, 5.0) == 0.0


class TestLoadDatasetDistributed:
    """Tests for load_dataset_distributed function."""

    def test_non_distributed(self):
        """In non-distributed mode, just call load_fn once."""
        load_fn = MagicMock(return_value="dataset")

        with patch("src.training.utils.dist.is_initialized", return_value=False):
            result = load_dataset_distributed(load_fn)

        assert result == "dataset"
        load_fn.assert_called_once()

    def test_distributed_rank_zero(self):
        """In distributed mode, rank 0 loads first."""
        load_fn = MagicMock(return_value="dataset")

        with patch("src.training.utils.dist.is_initialized", return_value=True):
            with patch("src.training.utils.dist.get_rank", return_value=0):
                with patch("src.training.utils.dist.barrier"):
                    result = load_dataset_distributed(load_fn)

        assert result == "dataset"
        assert load_fn.call_count == 1  # Only rank 0 in this mock

    def test_distributed_non_rank_zero(self):
        """In distributed mode, non-rank-0 loads after barrier."""
        load_fn = MagicMock(return_value="dataset")

        with patch("src.training.utils.dist.is_initialized", return_value=True):
            with patch("src.training.utils.dist.get_rank", return_value=1):
                with patch("src.training.utils.dist.barrier"):
                    result = load_dataset_distributed(load_fn)

        assert result == "dataset"
        load_fn.assert_called_once()


class TestMetricsAccumulator:
    """Tests for MetricsAccumulator class."""

    def test_initialization(self):
        """Accumulator should start at zero."""
        device = torch.device("cpu")
        acc = MetricsAccumulator(device)
        assert acc.total_loss.item() == 0.0
        assert acc.total_batches.item() == 0

    def test_update(self):
        """Update should accumulate loss and batches."""
        device = torch.device("cpu")
        acc = MetricsAccumulator(device)

        acc.update(torch.tensor(1.5))
        acc.update(torch.tensor(2.5))

        assert acc.total_loss.item() == 4.0
        assert acc.total_batches.item() == 2

    def test_update_multiple_batches(self):
        """Update with multiple batches at once."""
        device = torch.device("cpu")
        acc = MetricsAccumulator(device)

        acc.update(torch.tensor(3.0), num_batches=3)

        assert acc.total_loss.item() == 3.0
        assert acc.total_batches.item() == 3

    def test_reset(self):
        """Reset should clear accumulated values."""
        device = torch.device("cpu")
        acc = MetricsAccumulator(device)

        acc.update(torch.tensor(5.0))
        acc.reset()

        assert acc.total_loss.item() == 0.0
        assert acc.total_batches.item() == 0

    def test_aggregate_non_distributed(self):
        """Aggregate without distributed should just average."""
        device = torch.device("cpu")
        acc = MetricsAccumulator(device)

        acc.update(torch.tensor(2.0))
        acc.update(torch.tensor(4.0))

        with patch("src.training.utils.dist.is_initialized", return_value=False):
            avg = acc.aggregate()

        assert avg == 3.0  # (2+4)/2


class TestGetHfModelId:
    """Tests for get_hf_model_id function."""

    def test_qwen3(self):
        """Should return Qwen3 model ID."""
        assert get_hf_model_id("qwen3") == "Qwen/Qwen3-4B"

    def test_llama(self):
        """Should return Llama model ID."""
        assert get_hf_model_id("llama") == "meta-llama/Llama-3.2-3B"

    def test_unknown(self):
        """Unknown model should return None."""
        assert get_hf_model_id("unknown") is None
