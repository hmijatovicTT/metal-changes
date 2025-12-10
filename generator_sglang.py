# SPDX-FileCopyrightText: © 2024 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from typing import List

import torch
from loguru import logger
from tqdm import tqdm

import ttnn
from models.common.utility_functions import is_wormhole_b0
from models.tt_transformers.tt.generator import Generator, create_submeshes
from models.tt_transformers.tt.model import Transformer
from models.tt_transformers.tt.model_config import DecodersPrecision, ModelArgs


def allocate_sglang_kv_cache(kv_cache_shape, dtype, num_layers, dp_model: List[Transformer], tt_cache_path):
    """Allocate KV cache for sglang integration."""
    submesh_devices = [model.mesh_device for model in dp_model]
    kv_cache = []
    for mesh_idx, submesh in enumerate(submesh_devices):
        cache_kv = torch.zeros(kv_cache_shape, dtype=dtype)
        kv_tt = []
        for _ in tqdm(range(num_layers), desc=f"Allocating TT kv caches for each layer (submesh {mesh_idx+1})"):
            kv_tt_i = [
                ttnn.as_tensor(
                    cache_kv,
                    device=submesh,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(submesh),
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    dtype=ttnn.bfloat8_b,
                    cache_file_name=tt_cache_path / f"empty_{kv}cache_paged_attention{kv_cache_shape}",
                )
                for kv in ["k", "v"]
            ]
            kv_tt.append(kv_tt_i)
        kv_cache.append(kv_tt)
    return kv_cache


def initialize_sglang_text_transformer(
    hf_config,
    tt_data_parallel,
    mesh_device,
    max_batch_size,
    max_seq_len,
    n_layers=None,
    dtype=ttnn.bfloat8_b,
    optimizations=DecodersPrecision.performance,
):
    """Initialize text transformer for sglang integration."""
    import os
    import sys
    
    logger.info("[INIT_TEXT] Starting initialize_sglang_text_transformer...")
    logger.info(f"[INIT_TEXT] HF_MODEL env: {os.getenv('HF_MODEL', 'NOT SET')}")
    logger.info(f"[INIT_TEXT] HF model from config: {hf_config._name_or_path}")
    logger.info(f"[INIT_TEXT] mesh_device: {mesh_device}, num_devices: {mesh_device.get_num_devices() if mesh_device else 'None'}")
    sys.stdout.flush()
    sys.stderr.flush()
    
    logger.info("[INIT_TEXT] Creating submeshes...")
    submesh_devices = create_submeshes(mesh_device, tt_data_parallel)
    logger.info(f"[INIT_TEXT] Created {len(submesh_devices)} submesh devices")
    sys.stdout.flush()
    sys.stderr.flush()
    
    model_args = []

    logger.info(f"[INIT_TEXT] Creating ModelArgs for {len(submesh_devices)} submesh devices...")
    sys.stdout.flush()
    sys.stderr.flush()
    
    for idx, submesh in enumerate(submesh_devices):
        logger.info(f"[INIT_TEXT] ModelArgs {idx+1}/{len(submesh_devices)}: Creating ModelArgs object...")
        sys.stdout.flush()
        sys.stderr.flush()
        
        model_args_i = ModelArgs(
            submesh,
            instruct=(
                "Instruct" in hf_config._name_or_path or "DeepSeek-R1-Distill-Llama-70B" in hf_config._name_or_path
            ),
            max_batch_size=max_batch_size // tt_data_parallel,
            optimizations=lambda model_args: optimizations(model_args.n_layers, model_args.model_name),
            max_seq_len=max_seq_len,
        )
        
        logger.info(f"[INIT_TEXT] ModelArgs {idx+1}: model_name={model_args_i.model_name}, n_layers={model_args_i.n_layers}")
        sys.stdout.flush()
        sys.stderr.flush()

        assert model_args_i.model_name.replace("-", "") in hf_config._name_or_path.replace(
            "-", ""
        ), f"The model specified in sglang ({hf_config._name_or_path}) does not match the model name ({model_args_i.model_name}) with model weights ({model_args_i.CKPT_DIR})."

        if n_layers is not None:
            model_args_i.n_layers = n_layers

        model_args.append(model_args_i)
    
    logger.info(f"[INIT_TEXT] All ModelArgs created. Loading state dict from {model_args[0].CKPT_DIR}...")
    sys.stdout.flush()
    sys.stderr.flush()
    
    state_dict = model_args[0].load_state_dict()
    logger.info(f"[INIT_TEXT] State dict loaded successfully with {len(state_dict)} keys")
    sys.stdout.flush()
    sys.stderr.flush()

    logger.info("[INIT_TEXT] Initializing Transformer models on TT-Metal device...")
    sys.stdout.flush()
    sys.stderr.flush()
    
    tt_model = []
    for i, submesh in enumerate(submesh_devices):
        logger.info(f"[INIT_TEXT] Creating Transformer model {i+1}/{len(submesh_devices)}...")
        sys.stdout.flush()
        sys.stderr.flush()
        
        tt_model_i = Transformer(
            args=model_args[i],
            mesh_device=submesh,
            dtype=dtype,
            state_dict=state_dict,
            weight_cache_path=model_args[i].weight_cache_path(dtype),
            use_paged_kv_cache=True,
        )
        logger.info(f"[INIT_TEXT] Transformer model {i+1}/{len(submesh_devices)} created successfully")
        sys.stdout.flush()
        sys.stderr.flush()
        
        tt_model.append(tt_model_i)

    logger.info("[INIT_TEXT] initialize_sglang_text_transformer completed successfully")
    sys.stdout.flush()
    sys.stderr.flush()
    
    return tt_model, model_args


class LlamaForCausalLM(Generator):
    """Llama model for sglang integration."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @classmethod
    def initialize_sglang_model(
        cls,
        hf_config,
        mesh_device,
        max_batch_size,
        max_seq_len,
        n_layers=None,
        tt_data_parallel=1,
        optimizations: str = "performance",
    ):
        """Initialize model for sglang."""
        import sys
        sys.stdout.flush()
        sys.stderr.flush()
        
        hf_model_name = hf_config._name_or_path
        logger.info(f"[SGLANG] Starting LlamaForCausalLM.initialize_sglang_model with model={hf_model_name}")
        logger.info(f"[SGLANG] Parameters: batch={max_batch_size}, seq_len={max_seq_len}, dp={tt_data_parallel}")
        logger.info(f"[SGLANG] mesh_device is None: {mesh_device is None}")

        # Expect device to be pre-opened following vLLM pattern
        if mesh_device is None:
            logger.warning("[SGLANG] mesh_device is None! Attempting to open device inside generator_sglang...")
            logger.warning("[SGLANG] This is NOT the recommended vLLM pattern, but trying anyway...")
            
            # Try to open device here as fallback
            logger.info("[SGLANG] Attempting to open mesh device as fallback...")
            sys.stdout.flush()
            sys.stderr.flush()
            
            try:
                import ttnn
                logger.info("[SGLANG] Calling ttnn.open_mesh_device(ttnn.MeshShape(1, 1))...")
                sys.stdout.flush()
                sys.stderr.flush()
                
                mesh_device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
                logger.info(f"[SGLANG] SUCCESS! Opened mesh device with {mesh_device.get_num_devices()} device(s)")
                sys.stdout.flush()
                sys.stderr.flush()
            except Exception as e:
                logger.error(f"[SGLANG] FAILED to open mesh device: {e}")
                import traceback
                logger.error(f"[SGLANG] Traceback: {traceback.format_exc()}")
                raise RuntimeError(
                    f"mesh_device cannot be None and failed to open device: {e}\n"
                    f"Try pre-opening device using vLLM pattern first."
                ) from e
        
        logger.info(f"[SGLANG] Using mesh_device with {mesh_device.get_num_devices()} device(s)")

        if "3.1-8B" in hf_model_name and mesh_device.get_num_devices() == 1 and is_wormhole_b0():
            logger.info("[SGLANG] Checking 3.1-8B Wormhole B0 constraints...")
            MAX_PROMPT_LEN = 65536
            if max_seq_len > MAX_PROMPT_LEN:
                raise ValueError(
                    f"TT-Llama8B does not support max_model_len greater than {MAX_PROMPT_LEN} on N150 "
                    f"(received {max_seq_len}). Set max_seq_len to {MAX_PROMPT_LEN} or lower."
                )

        logger.info("[SGLANG] Calling initialize_sglang_text_transformer...")
        sys.stdout.flush()
        sys.stderr.flush()
        
        tt_model, model_args = initialize_sglang_text_transformer(
            hf_config,
            tt_data_parallel,
            mesh_device,
            max_batch_size,
            max_seq_len=max_seq_len,
            n_layers=n_layers,
            dtype=ttnn.bfloat8_b,
            optimizations=DecodersPrecision.from_string(optimizations)
            if optimizations is not None
            else DecodersPrecision.performance,
        )
        
        logger.info("[SGLANG] initialize_sglang_text_transformer returned successfully")
        logger.info(f"[SGLANG] tt_model count: {len(tt_model)}, model_args count: {len(model_args)}")
        sys.stdout.flush()
        sys.stderr.flush()

        logger.info(f"[SGLANG] Initialized Llama8B model with max_seq_len={max_seq_len}, max_batch_size={max_batch_size}")
        logger.info("[SGLANG] Creating LlamaForCausalLM instance...")
        sys.stdout.flush()
        sys.stderr.flush()
        
        instance = cls(tt_model, model_args, mesh_device)
        logger.info("[SGLANG] LlamaForCausalLM initialization complete!")
        sys.stdout.flush()
        sys.stderr.flush()
        
        return instance

    @property
    def cache_path(self):
        return self.model_args[0].model_cache_path

    def prefill_forward(self, *args, **kwargs):
        """Forward pass for prompt encoding phase."""
        return super().prefill_forward_text(*args, **kwargs)

    def decode_forward(self, *args, **kwargs):
        """Forward pass for token generation phase."""
        return super().decode_forward_text(*args, **kwargs)

    def allocate_kv_cache(self, *args, **kwargs):
        """Allocate KV cache for inference."""
        return allocate_sglang_kv_cache(*args, **kwargs, dp_model=self.model, tt_cache_path=self.cache_path)
