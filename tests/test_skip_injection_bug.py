"""Test to verify skip connector injection is working correctly.

This test verifies that skip connector outputs affect subsequent layer computations.
A connector from layer 0 -> 2 should affect the output of layers 2, 3, 4, etc.

If connector outputs are only added at the end (after all layers), they don't
affect the computation of subsequent layers - which is a bug.
"""

import pytest
import torch
import torch.nn as nn


class SimpleTransformerLayer(nn.Module):
    """A simple linear layer that simulates a transformer block."""
    def __init__(self, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        # Initialize to identity-like for predictability
        nn.init.eye_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x, attention_mask=None, position_ids=None):
        return self.linear(x) + x, None  # Residual connection


class SimpleConnector(nn.Module):
    """A simple connector that adds a learnable bias."""
    def __init__(self, hidden_size: int):
        super().__init__()
        # Initialize to add 1.0 to all elements
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x):
        return x + self.weight


def test_skip_injection_affects_subsequent_layers():
    """
    Test that skip connector injection at target layer affects subsequent layer outputs.

    Architecture:
        Layer 0 -> Layer 1 -> Layer 2 -> Layer 3 -> Norm
                             ↑
                    connector(layer0_output) injected here

    The connector output should affect layers 2 and 3, not just be added at the end.
    """
    hidden_size = 4
    num_layers = 4
    batch_size = 1
    seq_len = 2

    # Create components
    layers = nn.ModuleList([SimpleTransformerLayer(hidden_size) for _ in range(num_layers)])
    connector = SimpleConnector(hidden_size)
    norm = nn.Identity()  # No-op for simplicity

    skip_mappings = [(0, 2)]  # Layer 0 -> Layer 2
    skip_layers = {0}
    skip_targets = {2: [0]}

    # Input
    x = torch.zeros(batch_size, seq_len, hidden_size)

    # ========================================
    # CORRECT IMPLEMENTATION: Inject at target layer
    # ========================================
    skip_cache = {}
    hidden_correct = x.clone()

    for layer_idx, layer in enumerate(layers):
        hidden_correct, _ = layer(hidden_correct)

        # Inject at target layer
        if layer_idx in skip_targets:
            for source_layer_idx in skip_targets[layer_idx]:
                if source_layer_idx in skip_cache:
                    connector_output = connector(skip_cache[source_layer_idx])
                    hidden_correct = hidden_correct + connector_output

        # Cache at source layer
        if layer_idx in skip_layers:
            skip_cache[layer_idx] = hidden_correct.clone()

    output_correct = norm(hidden_correct)

    # ========================================
    # BROKEN IMPLEMENTATION: Add connector at the end
    # ========================================
    skip_cache_broken = {}
    hidden_broken = x.clone()

    for layer_idx, layer in enumerate(layers):
        hidden_broken, _ = layer(hidden_broken)

        # Only cache, no injection!
        if layer_idx in skip_layers:
            skip_cache_broken[layer_idx] = hidden_broken.clone()

    output_broken = norm(hidden_broken)

    # Now add connector outputs at the end (WRONG!)
    for source_layer_idx in skip_layers:
        connector_output = connector(skip_cache_broken[source_layer_idx])
        output_broken = output_broken + connector_output

    # ========================================
    # VERIFICATION
    # ========================================

    # The outputs should be DIFFERENT because:
    # - In correct impl: connector output goes through layers 2 and 3
    # - In broken impl: connector output is just added at the end

    print(f"Correct output:\n{output_correct}")
    print(f"Broken output:\n{output_broken}")
    print(f"Difference:\n{output_correct - output_broken}")

    # They should NOT be equal
    diff = (output_correct - output_broken).abs().max().item()
    print(f"Max difference: {diff}")

    # If the implementations were equivalent, diff would be 0
    # But since connector output propagates through more layers in correct impl,
    # the outputs should differ
    assert diff > 0.1, (
        f"Outputs are too similar (diff={diff}). "
        "This suggests skip connector injection timing doesn't matter, "
        "which would mean the test is flawed."
    )

    print("\n✓ Test passed: Skip connector injection timing matters!")
    print("  Injecting at target layer (correct) produces different output than")
    print("  adding at the end (broken).")


def test_edge_mode_simulation():
    """
    Simulate the edge mode architecture to demonstrate the bug.

    Edge Mode Flow (current broken implementation):
    1. Backbone runs ALL layers (0-35)
    2. Backbone sends final hidden states + skip activations to Edge
    3. Edge applies connectors to skip activations
    4. Edge adds connector outputs to final hidden states
    5. Edge applies LM head

    This is wrong because connector outputs should be injected DURING
    backbone processing at their target layers.
    """
    hidden_size = 4
    num_layers = 4
    batch_size = 1
    seq_len = 2

    layers = nn.ModuleList([SimpleTransformerLayer(hidden_size) for _ in range(num_layers)])
    connector = SimpleConnector(hidden_size)
    norm = nn.Identity()

    skip_mappings = [(0, 2)]
    skip_layers = {0}

    x = torch.zeros(batch_size, seq_len, hidden_size)

    # ========================================
    # EDGE MODE (broken) - what the code currently does
    # ========================================

    # Backbone side (EdgeModeBackboneServer._handle_forward)
    backbone_skip_cache = {}
    backbone_hidden = x.clone()

    with torch.no_grad():  # Backbone runs with no_grad
        for layer_idx, layer in enumerate(layers):
            backbone_hidden, _ = layer(backbone_hidden)

            # Only caches - no injection!
            if layer_idx in skip_layers:
                backbone_skip_cache[layer_idx] = backbone_hidden.clone()

        backbone_output = norm(backbone_hidden)

    # Backbone sends: (backbone_output, skip_cache)

    # Edge side (async_forward_through_backbone_finish)
    hidden_states = backbone_output.clone()
    hidden_states.requires_grad_(True)

    for source_layer in skip_layers:
        skip_activation = backbone_skip_cache[source_layer].clone()
        skip_activation.requires_grad_(True)
        connector_output = connector(skip_activation)
        hidden_states = hidden_states + connector_output  # Adding to FINAL output!

    edge_mode_output = hidden_states

    # ========================================
    # CORRECT - what it should do
    # ========================================
    skip_cache = {}
    correct_hidden = x.clone()

    for layer_idx, layer in enumerate(layers):
        correct_hidden, _ = layer(correct_hidden)

        # Inject at target layer 2
        if layer_idx == 2:
            for source_layer_idx in [0]:
                if source_layer_idx in skip_cache:
                    connector_output = connector(skip_cache[source_layer_idx])
                    correct_hidden = correct_hidden + connector_output

        if layer_idx in skip_layers:
            skip_cache[layer_idx] = correct_hidden.clone()

    correct_output = norm(correct_hidden)

    # ========================================
    # COMPARE
    # ========================================
    diff = (edge_mode_output.detach() - correct_output).abs().max().item()

    print(f"\nEdge mode (current broken) output:\n{edge_mode_output}")
    print(f"\nCorrect output:\n{correct_output}")
    print(f"\nMax difference: {diff}")

    # The outputs SHOULD be different, proving the bug
    assert diff > 0.1, (
        f"Outputs are too similar (diff={diff}). "
        "Either the test is flawed or the issue is not present in this simple case."
    )

    print("\n✓ Bug confirmed: Edge mode produces different output than correct implementation!")
    print("  This proves that connector outputs are not being injected during")
    print("  backbone processing, but only added at the end.")


if __name__ == "__main__":
    print("=" * 60)
    print("Testing Skip Connector Injection Bug")
    print("=" * 60)

    print("\nTest 1: Skip injection affects subsequent layers")
    print("-" * 60)
    test_skip_injection_affects_subsequent_layers()

    print("\n" + "=" * 60)
    print("\nTest 2: Edge mode simulation")
    print("-" * 60)
    test_edge_mode_simulation()

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
