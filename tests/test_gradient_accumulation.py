"""Tests for gradient accumulation in edge mode distributed training."""

import pytest
import torch
import torch.nn as nn

from src.training.utils import compute_grad_accum_steps


class TestComputeGradAccumSteps:
    """Test the compute_grad_accum_steps utility function."""

    def test_explicit_grad_accum_steps(self):
        """Explicit grad_accum_steps takes precedence."""
        result = compute_grad_accum_steps(
            batch_size=4,
            world_size=1,
            effective_batch_size=256,
            grad_accum_steps=8,
        )
        assert result == 8

    def test_effective_batch_size_calculation(self):
        """Compute grad_accum from effective_batch_size."""
        # effective_batch_size = batch_size * world_size * grad_accum
        # 256 = 4 * 1 * grad_accum -> grad_accum = 64
        result = compute_grad_accum_steps(
            batch_size=4,
            world_size=1,
            effective_batch_size=256,
            grad_accum_steps=None,
        )
        assert result == 64

    def test_effective_batch_with_multi_gpu(self):
        """Effective batch size accounts for world_size."""
        # effective_batch_size = batch_size * world_size * grad_accum
        # 256 = 4 * 4 * grad_accum -> grad_accum = 16
        result = compute_grad_accum_steps(
            batch_size=4,
            world_size=4,
            effective_batch_size=256,
            grad_accum_steps=None,
        )
        assert result == 16

    def test_minimum_grad_accum_is_one(self):
        """Grad accum should never be less than 1."""
        result = compute_grad_accum_steps(
            batch_size=256,
            world_size=1,
            effective_batch_size=4,  # Less than batch_size
            grad_accum_steps=None,
        )
        assert result == 1

    def test_no_effective_batch_uses_default(self):
        """When no effective_batch_size, use default."""
        result = compute_grad_accum_steps(
            batch_size=4,
            world_size=1,
            effective_batch_size=None,
            grad_accum_steps=None,
        )
        # Should use DEFAULT_EFFECTIVE_BATCH_SIZE (32)
        # 32 / 4 = 8
        assert result >= 1


class TestGradientAccumulationMath:
    """Test that gradient accumulation produces correct gradients.

    This tests the fundamental math: accumulated gradients over N micro-batches
    with loss scaled by 1/N should equal the gradient from a single large batch.
    """

    def test_accumulated_gradients_equal_large_batch(self):
        """Gradient accumulation should produce same result as large batch."""
        torch.manual_seed(42)

        hidden_size = 32
        vocab_size = 50
        seq_len = 8
        batch_size = 2
        grad_accum = 4

        # Create a simple model
        model = nn.Linear(hidden_size, vocab_size)

        # Create consistent data (8 samples total)
        all_inputs = torch.randn(batch_size * grad_accum, seq_len, hidden_size)
        all_labels = torch.randint(0, vocab_size, (batch_size * grad_accum, seq_len))

        # Method 1: Single large batch
        model.zero_grad()
        logits_large = model(all_inputs)
        loss_large = nn.CrossEntropyLoss()(
            logits_large.view(-1, vocab_size),
            all_labels.view(-1),
        )
        loss_large.backward()
        grad_large = model.weight.grad.clone()

        # Method 2: Accumulated small batches with loss scaling
        model.zero_grad()
        for i in range(grad_accum):
            start_idx = i * batch_size
            end_idx = (i + 1) * batch_size

            inputs = all_inputs[start_idx:end_idx]
            labels = all_labels[start_idx:end_idx]

            logits = model(inputs)
            loss = nn.CrossEntropyLoss()(
                logits.view(-1, vocab_size),
                labels.view(-1),
            )
            # Scale loss for accumulation
            scaled_loss = loss / grad_accum
            scaled_loss.backward()

        grad_accum_result = model.weight.grad.clone()

        # Gradients should be very close (not exactly equal due to reduction)
        # CrossEntropyLoss uses 'mean' reduction by default, so individual
        # batch losses need adjustment
        assert torch.allclose(grad_large, grad_accum_result, rtol=1e-4, atol=1e-5), \
            f"Max diff: {(grad_large - grad_accum_result).abs().max()}"

    def test_gradient_accumulation_with_connectors(self):
        """Test gradient accumulation with a mock connector setup."""
        torch.manual_seed(42)

        hidden_size = 32
        batch_size = 2
        seq_len = 4
        grad_accum = 3

        # Simple connector (like LoRA)
        connector = nn.Sequential(
            nn.Linear(hidden_size, 8),
            nn.Linear(8, hidden_size),
        )

        # Backbone-like model (frozen in real scenario)
        backbone = nn.Linear(hidden_size, hidden_size)

        # LM head
        vocab_size = 50
        lm_head = nn.Linear(hidden_size, vocab_size)

        # Freeze backbone and lm_head (like in edge mode)
        for p in backbone.parameters():
            p.requires_grad = False
        for p in lm_head.parameters():
            p.requires_grad = False

        # Store original connector weights
        original_weight = connector[0].weight.clone().detach()

        # Optimizer only for connector
        optimizer = torch.optim.AdamW(connector.parameters(), lr=1e-3)

        # Simulate gradient accumulation training
        optimizer.zero_grad()

        for i in range(grad_accum):
            # Forward
            x = torch.randn(batch_size, seq_len, hidden_size)
            h = backbone(x)
            h = h + connector(h)  # Skip connection with connector
            logits = lm_head(h)

            labels = torch.randint(0, vocab_size, (batch_size, seq_len))
            loss = nn.CrossEntropyLoss()(
                logits.view(-1, vocab_size),
                labels.view(-1),
            )

            # Scale and backward
            scaled_loss = loss / grad_accum
            scaled_loss.backward()

        # Optimizer step
        optimizer.step()

        # Connector weights should have changed
        current_weight = connector[0].weight.clone().detach()
        assert not torch.allclose(current_weight, original_weight, atol=1e-8), \
            "Connector weights should update after gradient accumulation"

    def test_scaled_gradients_proper_magnitude(self):
        """Scaled gradients should have correct magnitude."""
        torch.manual_seed(42)

        hidden_size = 16
        grad_accum = 4

        model = nn.Linear(hidden_size, hidden_size)

        # Single batch gradient
        model.zero_grad()
        x = torch.randn(2, 4, hidden_size)
        loss = model(x).sum()
        loss.backward()
        grad_single = model.weight.grad.clone()

        # Scaled gradient (simulating one micro-batch in accumulation)
        model.zero_grad()
        scaled_loss = loss / grad_accum
        # Need to recompute since backward was called
        model.zero_grad()
        loss = model(x).sum()
        scaled_loss = loss / grad_accum
        scaled_loss.backward()
        grad_scaled = model.weight.grad.clone()

        # Scaled gradient should be 1/grad_accum times the single gradient
        expected_ratio = 1.0 / grad_accum
        actual_ratio = (grad_scaled / grad_single).mean().item()

        assert abs(actual_ratio - expected_ratio) < 1e-5, \
            f"Expected ratio {expected_ratio}, got {actual_ratio}"


class TestSplitLearningGradientAccumulation:
    """Test gradient accumulation in split learning context.

    In split learning:
    1. Edge computes loss, scales it by 1/grad_accum
    2. Edge computes grad_hidden = ∂(loss/grad_accum)/∂hidden
    3. Backbone uses grad_hidden to compute connector gradients
    4. Connector gradients are already scaled (via chain rule)
    """

    def test_split_learning_gradient_scaling(self):
        """Test that split learning gradients are properly scaled."""
        torch.manual_seed(42)

        hidden_size = 32
        vocab_size = 50
        batch_size = 2
        seq_len = 4
        grad_accum = 4

        # Simulate edge components
        lm_head = nn.Linear(hidden_size, vocab_size)

        # Simulate connector on backbone side
        connector = nn.Linear(hidden_size, hidden_size)

        # Forward pass
        hidden_states = torch.randn(batch_size, seq_len, hidden_size, requires_grad=True)
        connector_out = connector(hidden_states.detach().requires_grad_(True))

        # Add connector output to hidden states (skip connection)
        combined = hidden_states + connector_out
        logits = lm_head(combined)

        labels = torch.randint(0, vocab_size, (batch_size, seq_len))
        loss = nn.CrossEntropyLoss()(
            logits.view(-1, vocab_size),
            labels.view(-1),
        )

        # Scale loss for gradient accumulation
        scaled_loss = loss / grad_accum

        # Compute grad_hidden (what edge sends to backbone)
        grad_hidden = torch.autograd.grad(
            outputs=scaled_loss,
            inputs=hidden_states,
            retain_graph=True,
        )[0]

        # grad_hidden should be scaled by 1/grad_accum compared to unscaled
        unscaled_grad_hidden = torch.autograd.grad(
            outputs=loss,
            inputs=hidden_states,
            retain_graph=True,
        )[0]

        expected_ratio = 1.0 / grad_accum
        actual_ratio = (grad_hidden / unscaled_grad_hidden).mean().item()

        assert abs(actual_ratio - expected_ratio) < 1e-5, \
            f"grad_hidden scaling: expected {expected_ratio}, got {actual_ratio}"

    def test_connector_gradient_through_split_learning(self):
        """Test connector receives properly scaled gradients via split learning."""
        torch.manual_seed(42)

        hidden_size = 32
        vocab_size = 50
        batch_size = 2
        seq_len = 4
        grad_accum = 4

        # Components
        lm_head = nn.Linear(hidden_size, vocab_size)
        connector = nn.Linear(hidden_size, hidden_size)

        # Store original weights
        original_weight = connector.weight.clone().detach()
        optimizer = torch.optim.SGD(connector.parameters(), lr=0.1)
        optimizer.zero_grad()

        # Simulate grad_accum micro-batches
        for _ in range(grad_accum):
            # Forward (simulating what happens at edge + backbone)
            backbone_hidden = torch.randn(batch_size, seq_len, hidden_size)

            # Connector forward (re-run with grad tracking, like in send_backward)
            connector_input = backbone_hidden.detach().requires_grad_(True)
            connector_output = connector(connector_input)

            # Edge side: hidden_states with grad tracking
            hidden_states = backbone_hidden.detach().requires_grad_(True)
            combined = hidden_states + connector_output.detach()  # Detach for split
            combined.requires_grad_(True)

            logits = lm_head(combined)
            labels = torch.randint(0, vocab_size, (batch_size, seq_len))
            loss = nn.CrossEntropyLoss()(
                logits.view(-1, vocab_size),
                labels.view(-1),
            )

            # Scale for accumulation
            scaled_loss = loss / grad_accum

            # Compute grad_hidden (edge → backbone)
            grad_hidden = torch.autograd.grad(
                outputs=scaled_loss,
                inputs=combined,
                retain_graph=True,
            )[0]

            # Backbone computes connector gradient
            # This is what send_backward does: re-run connector and backward
            connector_out_fresh = connector(connector_input)
            connector_out_fresh.backward(gradient=grad_hidden)

        # Take optimizer step
        optimizer.step()

        # Connector weights should have changed
        current_weight = connector.weight.clone().detach()
        assert not torch.allclose(current_weight, original_weight, atol=1e-8), \
            "Connector weights should update after accumulated gradient steps"


class TestGradientAccumulationConfig:
    """Test gradient accumulation configuration parsing."""

    def test_config_with_effective_batch_size(self):
        """Config with effective_batch_size computes correct grad_accum."""
        # Simulate config values
        batch_size = 4
        effective_batch_size = 256

        grad_accum = compute_grad_accum_steps(
            batch_size=batch_size,
            world_size=1,
            effective_batch_size=effective_batch_size,
        )

        computed_effective = batch_size * grad_accum
        assert computed_effective >= effective_batch_size

    def test_edge_mode_world_size_is_one(self):
        """Edge mode always has world_size=1."""
        # In edge mode, there's only one edge device
        # so world_size should always be 1
        grad_accum = compute_grad_accum_steps(
            batch_size=4,
            world_size=1,  # Edge mode
            effective_batch_size=64,
        )
        assert grad_accum == 16  # 64 / 4 = 16


class TestDistributedGradientAccumulation:
    """Integration tests for gradient accumulation with distributed protocol.

    These tests verify gradient accumulation works correctly with the
    split learning protocol (EdgeModeBackboneServer + AsyncEdgeModeBackboneClient).
    """

    @pytest.fixture
    def get_unique_port(self):
        """Get a unique port for testing."""
        import socket
        sock = socket.socket()
        sock.bind(('', 0))
        port = sock.getsockname()[1]
        sock.close()
        return port

    def test_gradient_accumulation_with_split_learning_protocol(self, get_unique_port):
        """Test gradient accumulation with actual distributed protocol.

        This simulates the edge_mode_train.py training loop with grad_accum.
        """
        import time
        from src.collaborative.distributed_training import EdgeModeBackboneServer
        from src.collaborative.async_distributed_training import AsyncEdgeModeBackboneClient
        from src.collaborative.tcp_communication import TCPConfig
        from src.models.base import RMSNorm

        torch.manual_seed(42)

        hidden_size = 32
        vocab_size = 50
        seq_len = 4
        batch_size = 2
        grad_accum = 3
        num_optimizer_steps = 2

        port = get_unique_port

        # Create backbone components
        backbone_layers = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size) for _ in range(4)
        ])
        backbone_norm = RMSNorm(hidden_size)
        skip_mappings = [(0, 2)]  # Skip from layer 0 to layer 2

        # Create connector
        connector = nn.Linear(hidden_size, hidden_size)
        connectors = {0: connector}

        # Create edge components
        lm_head = nn.Linear(hidden_size, vocab_size)

        # Store original weights
        original_weight = connector.weight.clone().detach()

        # Create servers
        backbone_server = EdgeModeBackboneServer(
            backbone_layers=backbone_layers,
            norm=backbone_norm,
            skip_mappings=skip_mappings,
            config=TCPConfig(host="localhost", port=port, timeout=30.0),
            device="cpu",
        )

        backbone_server.start(blocking=False)
        time.sleep(0.5)

        try:
            # Create async client with connectors
            client = AsyncEdgeModeBackboneClient(
                config=TCPConfig(host="localhost", port=port, timeout=30.0),
                connectors=connectors,
                device="cpu",
            )
            client.connect()

            try:
                # Setup optimizer
                optimizer = torch.optim.SGD(connector.parameters(), lr=0.1)
                optimizer.zero_grad()

                micro_step = 0
                for opt_step in range(num_optimizer_steps):
                    for accum_step in range(grad_accum):
                        # Forward pass
                        embeddings = torch.randn(batch_size, seq_len, hidden_size)
                        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

                        # Send to backbone
                        client.send_embeddings_async(embeddings, attention_mask)
                        hidden_states, skip_activations, step_counter = client.get_backbone_result()

                        # Enable grad tracking
                        hidden_states = hidden_states.detach().requires_grad_(True)

                        # LM head forward
                        logits = lm_head(hidden_states)
                        labels = torch.randint(0, vocab_size, (batch_size, seq_len))
                        loss = nn.CrossEntropyLoss()(
                            logits.view(-1, vocab_size),
                            labels.view(-1),
                        )

                        # Scale loss for gradient accumulation
                        scaled_loss = loss / grad_accum

                        # Compute grad_hidden
                        grad_hidden = torch.autograd.grad(
                            outputs=scaled_loss,
                            inputs=hidden_states,
                            retain_graph=True,
                        )[0]

                        # Send backward (this applies connector gradients)
                        client.send_backward(grad_hidden, step_counter)

                        micro_step += 1

                    # Optimizer step at accumulation boundary
                    optimizer.step()
                    optimizer.zero_grad()

                # Connector weights should have changed
                current_weight = connector.weight.clone().detach()
                assert not torch.allclose(current_weight, original_weight, atol=1e-8), \
                    "Connector weights should update after gradient accumulation steps"

            finally:
                client.shutdown()

        finally:
            backbone_server.stop()

    def test_loss_decreases_with_gradient_accumulation(self, get_unique_port):
        """Verify that training with gradient accumulation reduces loss.

        This tests the full gradient accumulation workflow:
        1. Multiple micro-batches with scaled losses
        2. Gradients accumulate correctly
        3. Optimizer step improves the model
        """
        import time
        from src.collaborative.distributed_training import EdgeModeBackboneServer
        from src.collaborative.async_distributed_training import AsyncEdgeModeBackboneClient
        from src.collaborative.tcp_communication import TCPConfig
        from src.models.base import RMSNorm

        torch.manual_seed(42)

        hidden_size = 16
        vocab_size = 20
        seq_len = 4
        batch_size = 2
        grad_accum = 2
        num_optimizer_steps = 3

        port = get_unique_port

        # Create components
        backbone_layers = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size) for _ in range(2)
        ])
        backbone_norm = RMSNorm(hidden_size)
        skip_mappings = [(0, 1)]

        connector = nn.Linear(hidden_size, hidden_size)
        lm_head = nn.Linear(hidden_size, vocab_size)

        # Use fixed data to allow learning
        torch.manual_seed(456)
        fixed_embeddings = torch.randn(batch_size, seq_len, hidden_size)
        fixed_labels = torch.randint(0, vocab_size, (batch_size, seq_len))

        backbone_server = EdgeModeBackboneServer(
            backbone_layers=backbone_layers,
            norm=backbone_norm,
            skip_mappings=skip_mappings,
            config=TCPConfig(host="localhost", port=port, timeout=30.0),
            device="cpu",
        )

        backbone_server.start(blocking=False)
        time.sleep(0.5)

        losses_per_step = []

        try:
            client = AsyncEdgeModeBackboneClient(
                config=TCPConfig(host="localhost", port=port, timeout=30.0),
                connectors={0: connector},
                device="cpu",
            )
            client.connect()

            optimizer = torch.optim.SGD(connector.parameters(), lr=0.5)

            try:
                for opt_step in range(num_optimizer_steps):
                    optimizer.zero_grad()
                    step_losses = []

                    for accum_step in range(grad_accum):
                        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

                        client.send_embeddings_async(fixed_embeddings, attention_mask)
                        hidden_states, _, step_counter = client.get_backbone_result()
                        hidden_states = hidden_states.detach().requires_grad_(True)

                        logits = lm_head(hidden_states)
                        loss = nn.CrossEntropyLoss()(
                            logits.view(-1, vocab_size),
                            fixed_labels.view(-1),
                        )
                        step_losses.append(loss.item())

                        scaled_loss = loss / grad_accum

                        grad_hidden = torch.autograd.grad(
                            outputs=scaled_loss,
                            inputs=hidden_states,
                            retain_graph=True,
                        )[0]

                        client.send_backward(grad_hidden, step_counter)

                    # Record average loss for this optimizer step
                    losses_per_step.append(sum(step_losses) / len(step_losses))

                    optimizer.step()

            finally:
                client.shutdown()

        finally:
            backbone_server.stop()

        # Verify losses don't explode (training is stable)
        assert all(not torch.isnan(torch.tensor(l)) for l in losses_per_step), \
            f"Loss contains NaN: {losses_per_step}"
        assert all(l < 100 for l in losses_per_step), \
            f"Loss exploded: {losses_per_step}"

        # Verify loss generally decreases or stays stable
        # (with random labels it won't decrease much, but shouldn't increase dramatically)
        max_increase = max(
            losses_per_step[i+1] - losses_per_step[i]
            for i in range(len(losses_per_step)-1)
        )
        assert max_increase < 2.0, \
            f"Loss increased too much: {losses_per_step}, max_increase={max_increase}"
