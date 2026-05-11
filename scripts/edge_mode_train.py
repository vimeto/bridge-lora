#!/usr/bin/env python
"""Edge mode distributed training script.

This script runs the edge side of edge mode distributed training. The edge device
handles embedding, connectors, LM head, loss computation, and optimizer steps.

Architecture (edge mode):
    Backbone Server: frozen transformer layers
    Edge Server (this script): embedding, connectors, LM head, loss, optimizer

Usage:
    # Terminal 1: Start backbone server first
    python scripts/backbone_server.py --config configs/experiments/distributed/lora_gap2_edge_distributed.yaml

    # Terminal 2: Start edge training
    python scripts/edge_mode_train.py --config configs/experiments/distributed/lora_gap2_edge_distributed.yaml

Communication Flow:
    1. Edge embeds input_ids
    2. Edge sends embeddings to backbone
    3. Backbone runs transformer layers
    4. Backbone sends hidden states to edge
    5. Edge applies LM head and computes loss
    6. Edge runs backward pass
    7. Edge sends gradients to backbone
    8. Backbone propagates gradients
    9. Edge runs optimizer step
"""

import argparse
import math
import signal
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config.parser import load_config
from src.collaborative.distributed_training import (
    EdgeModeTrainingServer,
    EdgeModeTrainingClient,
)
from src.collaborative.async_distributed_training import AsyncEdgeModeBackboneClient
from src.collaborative.tcp_communication import TCPConfig
from src.collaborative.quantization import QuantizationConfig
from src.data.sft_loaders import load_aya_sft_train_val, SFTDataCollator
from src.training.utils import compute_grad_accum_steps

# Use shared utilities
from src.utils.skip_mappings import (
    generate_skip_mappings_from_config,
    get_hidden_size,
    get_hf_model_id,
)
from src.utils.wandb_setup import setup_wandb as _setup_wandb, finish_wandb
from src.connectors.factory import create_connectors_from_config


def get_dtype(precision: str) -> torch.dtype:
    """Convert precision string to torch dtype."""
    if precision == "bf16":
        return torch.bfloat16
    elif precision == "fp16":
        return torch.float16
    else:
        return torch.float32


def load_edge_components(config, device: str):
    """Load embedding, norm, and LM head for edge mode."""
    from src.models.qwen3 import Qwen3ForCausalLM
    from src.models.llama import LlamaForCausalLM
    from src.models.config import Qwen3Config, LlamaConfig
    from src.models.utils import load_weights_from_hf

    # Get dtype from config
    dtype = get_dtype(config.hardware.precision)
    print(f"[EdgeModeTrain] Loading {config.model.name} components for edge mode in {config.hardware.precision}...")

    # Use shared utility for model info
    hf_model_name = get_hf_model_id(config.model.name)
    hidden_size = get_hidden_size(config.model.name)

    if config.model.name == "qwen3":
        model_config = Qwen3Config()
        model = Qwen3ForCausalLM(model_config)
    else:
        model_config = LlamaConfig()
        model = LlamaForCausalLM(model_config)

    # Load pretrained weights with specified dtype
    model = load_weights_from_hf(model, hf_model_name, device=device, dtype=dtype)

    # Extract components for edge mode
    embed_tokens = model.model.embed_tokens
    norm = model.model.norm
    lm_head = model.lm_head

    # Move to device
    embed_tokens = embed_tokens.to(device)
    norm = norm.to(device)
    lm_head = lm_head.to(device)

    # By default, freeze embedding and LM head (only train connectors)
    # Can be made trainable via config if desired
    for param in embed_tokens.parameters():
        param.requires_grad = False
    for param in norm.parameters():
        param.requires_grad = False
    for param in lm_head.parameters():
        param.requires_grad = False

    print(f"[EdgeModeTrain] Loaded embedding ({embed_tokens.weight.shape}), "
          f"norm, lm_head ({lm_head.weight.shape})")

    return embed_tokens, norm, lm_head, hidden_size


def setup_wandb(config, disabled: bool = False):
    """Initialize WandB logging using shared utility."""
    return _setup_wandb(config, mode="edge_mode", disabled=disabled)


def compute_perplexity(loss: float) -> float:
    """Compute perplexity from loss."""
    return math.exp(min(loss, 100))


def forward_through_backbone(
    edge_server: EdgeModeTrainingServer,
    embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Send embeddings through the backbone server and receive hidden states.

    This communicates via TCP with the backbone server which runs the
    transformer layers. The backbone also sends skip activations which
    are processed by connectors on the edge.

    Args:
        edge_server: The edge training server (has backbone connection)
        embeddings: Embedded input tokens
        attention_mask: Attention mask

    Returns:
        Hidden states from backbone (after transformer layers, norm, and connector outputs)
    """
    import pickle
    from src.collaborative.distributed_training import (
        _serialize_tensor,
        _deserialize_tensor,
        _send_message,
        _recv_message,
        MessageType,
    )

    step_counter = edge_server._step_counter
    edge_server._step_counter += 1

    # Send embeddings to backbone server
    backbone_data = pickle.dumps((
        _serialize_tensor(embeddings.detach()),
        _serialize_tensor(attention_mask),
        step_counter,
    ))
    _send_message(edge_server._backbone_socket, MessageType.EDGE_EMBEDDINGS, backbone_data)

    # Receive hidden states and skip activations from backbone
    msg_type, response_data = _recv_message(
        edge_server._backbone_socket, edge_server.config.buffer_size
    )
    if msg_type != MessageType.BACKBONE_HIDDEN_STATES:
        raise RuntimeError(f"Unexpected message type from backbone: {msg_type}")

    hidden_states_data, skip_activations_data, recv_step = pickle.loads(response_data)
    hidden_states = _deserialize_tensor(hidden_states_data).to(edge_server.device)

    # Enable gradient tracking for backward pass
    hidden_states = hidden_states.detach().requires_grad_(True)

    # Apply connectors to skip activations and add to hidden states
    # This is where the trainable parameters are used!
    for source_layer, skip_data in skip_activations_data.items():
        if source_layer in edge_server.connectors:
            connector = edge_server.connectors[source_layer]
            # Get connector dtype from its parameters
            connector_dtype = next(connector.parameters()).dtype
            # Deserialize skip activation and match connector dtype
            skip_activation = _deserialize_tensor(skip_data).to(
                device=edge_server.device, dtype=connector_dtype
            )
            # Enable gradient tracking for skip activation
            skip_activation = skip_activation.detach().requires_grad_(True)
            # Apply connector (this has trainable parameters)
            connector_output = connector(skip_activation)
            # Add connector output to hidden states
            hidden_states = hidden_states + connector_output

    return hidden_states


def async_forward_through_backbone_start(
    async_client: AsyncEdgeModeBackboneClient,
    embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
) -> None:
    """
    Start async forward pass through backbone server.

    This initiates the backbone computation asynchronously and returns immediately.
    Call async_forward_through_backbone_finish() to get the results.

    Args:
        async_client: The async backbone client
        embeddings: Embedded input tokens
        attention_mask: Attention mask
    """
    import sys
    print(f"[EdgeModeTrain] async_forward_through_backbone_start: embeddings shape={embeddings.shape}")
    sys.stdout.flush()
    async_client.send_embeddings_async(embeddings.detach(), attention_mask)
    print(f"[EdgeModeTrain] async_forward_through_backbone_start: async request submitted")
    sys.stdout.flush()


def async_forward_through_backbone_finish(
    async_client: AsyncEdgeModeBackboneClient,
    connectors: Dict[int, nn.Module],
    device: str,
    timeout: Optional[float] = None,
) -> Tuple[torch.Tensor, int]:
    """
    Finish async forward pass.

    SPLIT LEARNING: Connector outputs are applied during backbone forward pass.
    The hidden states returned already have connector outputs injected at the
    correct target layers.

    Gradient flow is handled by the backbone server, which computes gradients
    w.r.t. connector outputs and sends them back during backward pass.

    NOTE: The old "swap trick" has been removed because it was mathematically
    incorrect. Gradients now flow correctly through the split learning protocol.

    Args:
        async_client: The async backbone client
        connectors: Dict mapping source layer to connector module (unused, kept for API compat)
        device: Device to move tensors to
        timeout: Optional timeout in seconds

    Returns:
        Tuple of (hidden_states with gradient tracking, step_counter)
    """
    import sys
    print(f"[EdgeModeTrain] async_forward_through_backbone_finish: waiting for result...")
    sys.stdout.flush()
    # Wait for backbone result
    hidden_states, skip_activations, step_counter = async_client.get_backbone_result(timeout)
    print(f"[EdgeModeTrain] async_forward_through_backbone_finish: got result, hidden_states shape={hidden_states.shape}")
    sys.stdout.flush()

    # Move to device
    hidden_states = hidden_states.to(device)

    # Enable gradient tracking for backward pass
    # Gradients are computed by backbone server during backward pass and sent back
    # via CONNECTOR_GRADIENTS message - see EdgeModeTrainingServer._handle_backward
    hidden_states_with_grad = hidden_states.detach().requires_grad_(True)

    return hidden_states_with_grad, step_counter


def train(
    config,
    edge_server: EdgeModeTrainingServer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    wb=None,
    max_steps: Optional[int] = None,
    async_client: Optional[AsyncEdgeModeBackboneClient] = None,
):
    """Run edge mode training loop with gradient accumulation support.

    Args:
        config: Experiment configuration
        edge_server: Edge training server with connectors and components
        train_loader: Training data loader
        val_loader: Validation data loader
        wb: WandB logger (optional)
        max_steps: Maximum training steps (optional)
        async_client: Async backbone client for overlapped computation (optional)

    Gradient Accumulation:
        When config.training.effective_batch_size > batch_size, gradients are
        accumulated over multiple micro-batches before optimizer step. This
        reduces the number of expensive backward passes through the backbone.
    """
    device = edge_server.device
    optimizer = edge_server.optimizer
    async_mode = async_client is not None

    # Compute gradient accumulation steps
    # For edge mode, world_size is always 1 (single edge device)
    grad_accum = compute_grad_accum_steps(
        batch_size=config.training.batch_size,
        world_size=1,
        effective_batch_size=config.training.effective_batch_size,
        grad_accum_steps=config.training.grad_accum_steps,
    )
    effective_batch_size = config.training.batch_size * grad_accum

    # Setup learning rate scheduler
    # total_steps is in optimizer steps, not micro-batches
    micro_batches_per_epoch = len(train_loader)
    optimizer_steps_per_epoch = math.ceil(micro_batches_per_epoch / grad_accum)
    total_steps = max_steps or (optimizer_steps_per_epoch * config.training.epochs)
    warmup_steps = config.training.scheduler.warmup_steps

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return config.training.learning_rate * (step / warmup_steps)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return config.training.scheduler.min_lr + 0.5 * (
            config.training.learning_rate - config.training.scheduler.min_lr
        ) * (1 + math.cos(math.pi * progress))

    # Training loop
    global_step = 0  # Optimizer steps (not micro-batches)
    micro_step = 0   # Micro-batch counter within accumulation window
    running_loss = 0.0
    accum_loss = 0.0  # Loss accumulated over grad_accum micro-batches
    start_time = time.time()

    mode_str = "ASYNC" if async_mode else "SYNC"
    print(f"\n[EdgeModeTrain] Starting training for {total_steps} optimizer steps ({mode_str} mode)", flush=True)
    print(f"[EdgeModeTrain] Gradient accumulation: {grad_accum} micro-batches per step", flush=True)
    print(f"[EdgeModeTrain] Effective batch size: {effective_batch_size}", flush=True)

    # When max_steps is set, we cycle through epochs until we reach it
    # Otherwise, train for the configured number of epochs
    num_epochs = config.training.epochs if not max_steps else float('inf')
    epoch = 0
    training_complete = False

    while epoch < num_epochs and not training_complete:
        batch_iter = iter(train_loader)

        for batch_idx, batch in enumerate(batch_iter, start=1):
            if max_steps and global_step >= max_steps:
                training_complete = True
                break

            # Move batch to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Forward pass: embed tokens
            embeddings = edge_server.embed_tokens(input_ids)

            step_counter = None  # Track step for backward
            if async_mode:
                # ASYNC MODE: Start backbone computation, then do work while waiting
                async_forward_through_backbone_start(async_client, embeddings, attention_mask)

                # Wait for backbone result
                hidden_states, step_counter = async_forward_through_backbone_finish(
                    async_client, edge_server.connectors, device
                )
            else:
                # SYNC MODE: Send embeddings through backbone server (blocking)
                hidden_states = forward_through_backbone(edge_server, embeddings, attention_mask)

            # The backbone has already applied norm, so apply LM head directly
            logits = edge_server.lm_head(hidden_states)

            # Compute loss (scaled by grad_accum for proper averaging)
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
            # Scale loss for gradient accumulation (so accumulated gradients are averaged)
            scaled_loss = loss / grad_accum

            # SPLIT LEARNING BACKWARD:
            # 1. Compute gradient w.r.t. hidden_states locally (for LM head)
            # 2. Send to backbone server to get connector gradients
            # 3. Backbone applies gradients to connector params and sends confirmation
            if async_mode and step_counter is not None:
                # Compute grad_hidden: ∂L/∂hidden_states (using scaled loss)
                grad_hidden = torch.autograd.grad(
                    outputs=scaled_loss,
                    inputs=hidden_states,
                    retain_graph=True,  # Keep for LM head backward
                )[0]

                # Send backward request to backbone, get connector gradients, apply them
                # The grad_hidden is already scaled by 1/grad_accum
                async_client.send_backward(grad_hidden, step_counter)

                # LM head backward (accumulates grads on lm_head params if trainable)
                # In edge_mode, lm_head is typically frozen, so this is often a no-op
                scaled_loss.backward(retain_graph=False)
            else:
                # SYNC MODE: Standard backward through EdgeModeTrainingServer
                scaled_loss.backward()

            # Track unscaled loss for logging
            accum_loss += loss.item()
            micro_step += 1

            # Only do optimizer step every grad_accum micro-batches (or at end of epoch)
            is_accum_boundary = (batch_idx % grad_accum == 0) or (batch_idx == len(train_loader))

            if is_accum_boundary:
                # Increment global_step first (so LR calculation uses correct step)
                global_step += 1

                # Update learning rate for this optimizer step
                # Note: step 1 uses lr = base_lr * (1/warmup_steps), not 0
                lr = get_lr(global_step)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr

                # Gradient clipping - only for connectors
                all_connector_params = []
                if async_mode and async_client:
                    for c in async_client.connectors.values():
                        all_connector_params.extend(p for p in c.parameters() if p.requires_grad)
                else:
                    for c in edge_server.connectors.values():
                        all_connector_params.extend(p for p in c.parameters() if p.requires_grad)

                if config.training.gradient_clip > 0 and all_connector_params:
                    torch.nn.utils.clip_grad_norm_(all_connector_params, config.training.gradient_clip)

                # Optimizer step
                optimizer.step()
                optimizer.zero_grad()

                # Update metrics (average loss over accumulated micro-batches)
                avg_accum_loss = accum_loss / micro_step
                running_loss += avg_accum_loss

                # Reset accumulation counters
                accum_loss = 0.0
                micro_step = 0

                # Logging - log first step and every log_interval steps
                if global_step == 1 or global_step % config.logging.log_interval == 0:
                    # For step 1, we only have 1 loss value accumulated
                    # For other steps, we have log_interval losses accumulated
                    steps_since_log = 1 if global_step == 1 else config.logging.log_interval
                    avg_loss = running_loss / steps_since_log
                    perplexity = compute_perplexity(avg_loss)
                    elapsed = time.time() - start_time
                    ms_per_step = (elapsed * 1000) / global_step

                    print(
                        f"Step {global_step}/{total_steps} | "
                        f"Loss: {avg_loss:.4f} | PPL: {perplexity:.2f} | "
                        f"Time: {ms_per_step:.1f}ms/step | LR: {lr:.2e}",
                        flush=True
                    )

                    if wb:
                        wb.log({
                            "train/loss": avg_loss,
                            "train/perplexity": perplexity,
                            "train/learning_rate": lr,
                            "train/ms_per_step": ms_per_step,
                            "train/step": global_step,
                        })

                    running_loss = 0.0

                # Validation
                if config.logging.val_interval and global_step % config.logging.val_interval == 0:
                    val_loss = validate(edge_server, val_loader, device, async_client)
                    val_ppl = compute_perplexity(val_loss)
                    print(f"[Validation] loss={val_loss:.4f}, ppl={val_ppl:.2f}")

                    if wb:
                        wb.log({
                            "val/loss": val_loss,
                            "val/perplexity": val_ppl,
                            "val/step": global_step,
                        })

                # Checkpoint
                if config.logging.save_interval and global_step % config.logging.save_interval == 0:
                    save_dir = Path(config.logging.save_dir)
                    save_dir.mkdir(parents=True, exist_ok=True)
                    ckpt_path = save_dir / f"checkpoint_{global_step}.pt"
                    edge_server.save_checkpoint(str(ckpt_path))
                    print(f"[Checkpoint] Saved to {ckpt_path}")

        # Increment epoch counter after completing an epoch
        epoch += 1
        if epoch > 0 and max_steps:
            print(f"[EdgeModeTrain] Completed epoch {epoch}, step {global_step}/{max_steps}", flush=True)

    return global_step


def validate(
    edge_server: EdgeModeTrainingServer,
    val_loader: DataLoader,
    device: str,
    async_client: Optional[AsyncEdgeModeBackboneClient] = None,
) -> float:
    """Run validation and return average loss."""
    total_loss = 0.0
    num_batches = 0
    async_mode = async_client is not None

    # Enable validation mode on backbone server to prevent computation graph buildup
    # This tells the server to skip requires_grad=True on connector outputs
    if async_client is not None:
        try:
            async_client.set_validation_mode(True)
            async_client.reset_cache()
        except Exception as e:
            print(f"[Validate] Warning: Failed to set validation mode: {e}")

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Forward pass: embed tokens
            embeddings = edge_server.embed_tokens(input_ids)

            if async_mode:
                # ASYNC MODE
                async_forward_through_backbone_start(async_client, embeddings, attention_mask)
                hidden_states, _ = async_forward_through_backbone_finish(
                    async_client, edge_server.connectors, device
                )
            else:
                # SYNC MODE: Send embeddings through backbone server (blocking)
                hidden_states = forward_through_backbone(edge_server, embeddings, attention_mask)

            # Apply LM head (backbone already applied norm)
            logits = edge_server.lm_head(hidden_states)

            # Compute loss
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

            total_loss += loss.item()
            num_batches += 1

            if num_batches >= 50:  # Limit validation batches
                break

    # Disable validation mode and clear cache after validation
    if async_client is not None:
        try:
            async_client.set_validation_mode(False)
            async_client.reset_cache()
        except Exception as e:
            print(f"[Validate] Warning: Failed to reset after validation: {e}")

    return total_loss / max(num_batches, 1)


def main():
    parser = argparse.ArgumentParser(description="Edge mode distributed training")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config file",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for edge computations (default: from config)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override max training steps",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable WandB logging",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Host address for backbone server (default: from config)",
    )
    parser.add_argument(
        "--base-port",
        type=int,
        default=None,
        help="Base port for TCP communication (default: from config)",
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Verify edge mode is enabled
    if config.collaborative.distributed.edge_mode != "edge":
        print(f"[EdgeModeTrain] Warning: edge_mode is '{config.collaborative.distributed.edge_mode}'")
        print("[EdgeModeTrain] This script is for edge mode only.")

    # Get device
    if args.device:
        device = args.device
    else:
        device = config.collaborative.distributed.edge_device

    # Get host and port (CLI args override config)
    host = args.host or config.collaborative.distributed.host
    base_port = args.base_port or config.collaborative.distributed.base_port

    print(f"[EdgeModeTrain] Using device: {device}")
    print(f"[EdgeModeTrain] Using host: {host}, base_port: {base_port}")

    # Setup WandB
    wb = setup_wandb(config, disabled=args.no_wandb)

    # Load tokenizer
    from transformers import AutoTokenizer
    hf_model_id = get_hf_model_id(config.model.name)
    tokenizer = AutoTokenizer.from_pretrained(hf_model_id)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load dataset
    print(f"[EdgeModeTrain] Loading dataset: {config.data.dataset}")
    train_dataset, val_dataset = load_aya_sft_train_val(
        tokenizer=tokenizer,
        languages=config.data.languages,
        max_length=config.data.max_length,
        max_samples=config.data.max_samples,
        val_split=config.data.val_split,
    )

    collator = SFTDataCollator(tokenizer=tokenizer)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )

    print(f"[EdgeModeTrain] Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Load edge components
    embed_tokens, norm, lm_head, hidden_size = load_edge_components(config, device)

    # Create connectors with same dtype as model using shared utility
    dtype = get_dtype(config.hardware.precision)
    print("[EdgeModeTrain] Creating connectors...")
    connectors = create_connectors_from_config(config, device=device, dtype=dtype, verbose=True)

    # Get skip mappings using shared utility
    skip_mappings = generate_skip_mappings_from_config(config)

    # Create optimizer
    trainable_params = list(connectors.values())
    all_params = []
    for connector in trainable_params:
        all_params.extend(connector.parameters())

    optimizer = torch.optim.AdamW(
        all_params,
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    # Create edge training server
    tcp_config = TCPConfig(
        host=host,
        port=base_port + 1,  # Edge port
        timeout=config.collaborative.distributed.timeout,
        tcp_nodelay=config.collaborative.distributed.tcp_nodelay,
    )

    edge_server = EdgeModeTrainingServer(
        embed_tokens=embed_tokens,
        connectors=connectors,
        norm=norm,
        lm_head=lm_head,
        skip_mappings=skip_mappings,
        config=tcp_config,
        device=device,
        optimizer=optimizer,
        backbone_host=host,
        backbone_port=base_port,
    )

    # Check if async mode is enabled
    async_mode = config.collaborative.distributed.async_mode
    async_client = None

    if async_mode:
        # Create async backbone client for overlapped computation
        # IMPORTANT: Pass connectors so the client can process SKIP_ACTIVATION messages
        backbone_tcp_config = TCPConfig(
            host=host,
            port=base_port,
            timeout=config.collaborative.distributed.timeout,
            tcp_nodelay=config.collaborative.distributed.tcp_nodelay,
            added_latency_ms=config.collaborative.distributed.added_latency_ms,
        )
        # Get quantization config from YAML config
        quant_cfg = config.collaborative.distributed.quantization
        quantization_config = QuantizationConfig(
            enabled=quant_cfg.enabled,
            quantize_activations=quant_cfg.quantize_activations,
            quantize_gradients=quant_cfg.quantize_gradients,
        )
        async_client = AsyncEdgeModeBackboneClient(
            config=backbone_tcp_config,
            connectors=connectors,
            device=device,
            quantization_config=quantization_config,
        )
        quant_status = "ENABLED" if quant_cfg.enabled else "DISABLED"
        print(f"[EdgeModeTrain] Using ASYNC mode for backbone communication")
        print(f"[EdgeModeTrain] INT8 quantization: {quant_status}")
        print(f"[EdgeModeTrain] Connecting to backbone server at {host}:{base_port}...")
        async_client.connect()
        print("[EdgeModeTrain] Connected to backbone server (async)")
    else:
        # Connect to backbone server before training (sync mode)
        print(f"[EdgeModeTrain] Using SYNC mode for backbone communication")
        print(f"[EdgeModeTrain] Connecting to backbone server at {host}:{base_port}...")
        edge_server._connect_to_backbone()
        print("[EdgeModeTrain] Connected to backbone server (sync)")

    # Handle shutdown signals
    def signal_handler(signum, frame):
        print("\n[EdgeModeTrain] Received shutdown signal, stopping...")
        # Disconnect from backbone
        if async_client:
            try:
                async_client.shutdown()
            except Exception:
                pass
        if edge_server._backbone_socket:
            try:
                edge_server._backbone_socket.close()
            except Exception:
                pass
        finish_wandb(wb)
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Determine max steps
    max_steps = args.max_steps or config.training.max_steps

    try:
        # Run training
        final_step = train(
            config=config,
            edge_server=edge_server,
            train_loader=train_loader,
            val_loader=val_loader,
            wb=wb,
            max_steps=max_steps,
            async_client=async_client,
        )

        print(f"\n[EdgeModeTrain] Training complete! Final step: {final_step}")

        # Save final checkpoint
        save_dir = Path(config.logging.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        final_ckpt = save_dir / "checkpoint_final.pt"
        edge_server.save_checkpoint(str(final_ckpt))
        print(f"[EdgeModeTrain] Saved final checkpoint to {final_ckpt}")

    finally:
        # Disconnect from backbone
        if async_client:
            try:
                async_client.shutdown()
            except Exception:
                pass
        if edge_server._backbone_socket:
            try:
                edge_server._backbone_socket.close()
            except Exception:
                pass
        finish_wandb(wb)


if __name__ == "__main__":
    main()
