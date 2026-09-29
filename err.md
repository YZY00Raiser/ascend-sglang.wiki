```
[2026-09-29 20:53:35] The 'attentions' library is not installed. Falling back to native layernorm. Installing this library may improve performance on NPU. See: sgl-project/sgl-kernel-npu
[2026-09-29 20:53:38] deepep MoE is enabled. The expert parallel size is adjusted from 1 to the tensor parallel size [32].
[2026-09-29 20:53:38] get env SGLANG_RAGGED_VERIFY_MODE = static
[2026-09-29 20:53:38] get env HOSTNAME = 133_C01_B04_CPU5
[2026-09-29 20:53:39] server_args={'model_path': '/mnt/share/recipes/kimi/kimi_k3_27', 'tokenizer_path': '/mnt/share/recipes/kimi/kimi_k3_27', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': False, 'load_format': 'auto', 'model_loader_extra_config': '{"enable_multithread_load": true}', 'trust_remote_code': True, 'context_length': None, 'is_embedding': False, 'enable_multimodal': None, 'revision': None, 'model_impl': 'auto', 'model_config_parser': 'auto', 'json_model_override_args': '{}', 'dtype': 'bfloat16', 'quantization': None, 'quantization_param_path': None, 'kv_cache_dtype': 'auto', 'enable_fp32_lm_head': False, 'modelopt_quant': None, 'modelopt_checkpoint_restore_path': None, 'modelopt_checkpoint_save_path': None, 'modelopt_export_path': None, 'quantize_and_serve': False, 'rl_quant_profile': None, 'enable_tf32_matmul': False, 'mem_fraction_static': 0.9, 'max_running_requests': 32, 'max_queued_requests': None, 'max_total_tokens': None, 'chunked_prefill_size': 8192, 'prefill_decode_interval': 0, 'enable_dynamic_chunking': False, 'max_prefill_tokens': 16384, 'prefill_max_requests': None, 'schedule_policy': 'fcfs', 'enable_priority_scheduling': False, 'disable_priority_preemption': False, 'default_priority_value': None, 'abort_on_priority_when_disabled': False, 'schedule_low_priority_values_first': False, 'priority_scheduling_preemption_threshold': 10, 'retraction_policy': 'length', 'schedule_conservativeness': 1.0, 'page_size': 128, 'c128_page_size': 16, 'swa_full_tokens_ratio': 0.8, 'disable_hybrid_swa_memory': False, 'radix_eviction_policy': 'lru', 'radix_eviction_policy_config': None, 'prefill_only_disable_kv_cache': False, 'disable_radix_cache': True, 'enable_page_major_kv_layout': False, 'enable_unified_memory': False, 'disable_chunked_prefix_cache': False, 'disable_overlap_schedule': False, 'num_continuous_decode_steps': 1, 'scheduler_recv_interval': 1, 'enable_mixed_chunk': False, 'nccl_port': None, 'dist_timeout': None, 'dist_init_addr': '141.61.94.111:20000', 'gated_launch_port': None, 'nnodes': 4, 'node_rank': 0, 'tp_size': 32, 'dcp_size': 1, 'pp_size': 1, 'pp_max_micro_batch_size': None, 'pp_async_batch_depth': 0, 'dp_size': 1, 'load_balance_method': 'round_robin', 'attn_cp_size': 1, 'moe_dp_size': 1, 'dwdp_size': 1, 'dcp_comm_backend': 'ag_rs', 'dcp_replicate_q_proj': None, 'enable_prefill_cp': False, 'cp_strategy': None, 'enable_dsa_cache_layer_split': False, 'enable_cp_decode_attn_tp': False, 'enable_dp_attention': False, 'enable_dp_attention_local_control_broadcast': False, 'enable_dp_lm_head': False, 'enable_tp_lm_head_all_to_all': False, 'enable_attn_tp_input_scattered': False, 'enable_shared_experts_attn_tp': True, 'shared_experts_tp_size': 4, 'enable_dense_mlp_attn_tp': True, 'enable_layernorm_sp': False, 'disable_attn_tp_gather': False, 'enable_p2p_check': False, 'device': 'npu', 'base_gpu_id': 0, 'gpu_id_step': 1, 'random_seed': 712054162, 'mlx_enable_sampling': False, 'watchdog_timeout': 9000.0, 'soft_watchdog_timeout': None, 'sleep_on_idle': False, 'use_ray': False, 'custom_sigquit_handler': None, 'numa_node': None, 'gc_threshold': None, 'host': '0.0.0.0', 'port': 30000, 'fastapi_root_path': '', 'smg_grpc_mode': False, 'grpc_mode': False, 'grpc_port': None, 'grpc_worker_threads': 4, 'sidecar': None, 'sidecar_args': None, 'skip_server_warmup': False, 'warmups': None, 'enable_http2': False, 'http2_max_concurrent_streams': 200, 'http2_initial_connection_window_size': 1048576, 'ssl_keyfile': None, 'ssl_certfile': None, 'ssl_ca_certs': None, 'ssl_keyfile_password': None, 'enable_ssl_refresh': False, 'api_key': None, 'admin_api_key': None, 'served_model_name': '/mnt/share/recipes/kimi/kimi_k3_27', 'weight_version': 'default', 'chat_template': None, 'hf_chat_template_name': None, 'completion_template': None, 'file_storage_path': 'sglang_storage', 'enable_cache_report': False, 'return_input_ids': False, 'return_output_ids': False, 'reasoning_parser': 'kimi_k3', 'default_chat_template_kwargs': None, 'strip_thinking_cache': False, 'enable_strict_thinking': False, 'tool_call_parser': None, 'tool_server': None, 'sampling_defaults': 'model', 'asr_max_buffer_seconds': 60, 'asr_max_concurrent_sessions': 32, 'preferred_sampling_params': None, 'allow_auto_truncate': False, 'stream_interval': 1, 'batch_notify_size': 16, 'stream_response_default_include_usage': False, 'incremental_streaming_output': False, 'enable_streaming_session': False, 'enable_session_radix_cache': False, 'log_level': 'info', 'log_level_http': None, 'log_requests': False, 'log_requests_level': 2, 'log_requests_format': 'text', 'log_requests_target': None, 'uvicorn_access_log_exclude_prefixes': [], 'crash_dump_folder': None, 'show_time_cost': False, 'enable_metrics': False, 'smg_http_sidecar_port': None, 'enable_mfu_metrics': False, 'enable_metrics_for_all_schedulers': False, 'load_snapshot_publish_interval': 15, 'tokenizer_metrics_custom_labels_header': 'x-custom-labels', 'tokenizer_metrics_allowed_custom_labels': None, 'extra_metric_labels': None, 'bucket_time_to_first_token': None, 'bucket_inter_token_latency': None, 'bucket_e2e_request_latency': None, 'prompt_tokens_buckets': None, 'generation_tokens_buckets': None, 'gc_warning_threshold_secs': 0.0, 'decode_log_interval': 40, 'enable_request_time_stats_logging': False, 'kv_events_config': None, 'load_publish_endpoint': None, 'enable_forward_pass_metrics': False, 'forward_pass_metrics_worker_id': '', 'forward_pass_metrics_ipc_name': None, 'enable_trace': False, 'trace_modules': 'request', 'otlp_traces_endpoint': 'localhost:4317', 'export_metrics_to_file': False, 'export_metrics_to_file_dir': None, 'stat_loggers': None, 'constrained_json_whitespace_pattern': None, 'constrained_json_disable_any_whitespace': False, 'constrained_json_max_whitespace_cnt': None, 'attention_backend': 'ascend', 'decode_attention_backend': 'ascend', 'enable_lean_attention': None, 'prefill_attention_backend': 'ascend', 'sampling_backend': 'pytorch', 'grammar_backend': 'xgrammar', 'radix_cache_backend': None, 'mm_attention_backend': None, 'fp8_gemm_runner_backend': 'auto', 'fp4_gemm_runner_backend': 'auto', 'bf16_gemm_backend': 'auto', 'dsa_prefill_backend': None, 'dsv4_prefill_backend': 'auto', 'dsa_decode_backend': None, 'dsa_paged_mqa_logits_backend': 'auto', 'dsa_topk_backend': 'sgl-kernel', 'disable_flashinfer_autotune': False, 'flashinfer_autotune_skip_ops': None, 'mamba_backend': 'triton', 'cuda_graph_config': {'decode': {'backend': 'full', 'max_bs': 32, 'bs': [32], 'tc_compiler': 'eager', 'max_context_size': None, 'full_prefill_max_req': None, 'full_prefill_prefix_chunk_tokens': None, 'max_seq_len': None}, 'prefill': {'backend': 'disabled', 'max_bs': 2048, 'bs': [4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048], 'tc_compiler': 'eager', 'max_context_size': None, 'full_prefill_max_req': None, 'full_prefill_prefix_chunk_tokens': None, 'max_seq_len': None}}, 'cuda_graph_backend_decode': None, 'cuda_graph_backend_prefill': None, 'cuda_graph_max_bs_decode': None, 'cuda_graph_max_bs_prefill': None, 'cuda_graph_bs_decode': [32], 'cuda_graph_bs_prefill': None, 'cuda_graph_prefill_max_context': None, 'cuda_graph_tc_compiler': None, 'disable_prefill_cuda_graph': False, 'disable_decode_cuda_graph': False, 'disable_cuda_graph': False, 'disable_cuda_graph_padding': False, 'enable_profile_cuda_graph': False, 'enable_cudagraph_gc': False, 'debug_cuda_graph': False, 'enable_layerwise_nvtx_marker': False, 'enable_nccl_nvls': False, 'enable_symm_mem': False, 'triton_attention_reduce_in_fp32': False, 'triton_attention_num_kv_splits': 8, 'triton_attention_split_tile_size': None, 'flashinfer_mla_disable_ragged': False, 'enable_fused_qk_norm_rope': False, 'enable_precise_embedding_interpolation': False, 'enable_fused_moe_sum_all_reduce': False, 'enable_deepseek_v4_fp4_indexer': False, 'disable_custom_all_reduce': True, 'enable_mscclpp': False, 'enable_torch_symm_mem': False, 'enable_scattered_sconv': False, 'pre_warm_nccl': False, 'enable_quant_communications': False, 'enable_flashinfer_allreduce_fusion': False, 'enforce_disable_flashinfer_allreduce_fusion': False, 'flashinfer_allreduce_fusion_backend': None, 'enable_aiter_allreduce_fusion': False, 'enable_torch_compile': False, 'enable_torch_compile_debug_mode': False, 'torch_compile_max_bs': 32, 'speculative_algorithm': 'DSPARK', 'uno_lora_path': None, 'speculative_draft_model_path': '/mnt/share/recipes/kimi/RadixArk-Kimi-K3-DSpark', 'speculative_draft_model_revision': 'main', 'speculative_draft_load_format': None, 'speculative_num_steps': 1, 'speculative_eagle_topk': 1, 'speculative_num_draft_tokens': 8, 'speculative_dflash_block_size': None, 'speculative_dspark_block_size': 7, 'speculative_dspark_sps_table_path': None, 'speculative_dspark_confidence_sts_path': None, 'speculative_dspark_align_verify_tokens_to_graph_tier': False, 'speculative_accept_threshold_single': 1.0, 'speculative_accept_threshold_acc': 1.0, 'speculative_use_rejection_sampling': False, 'speculative_token_map': None, 'speculative_attention_mode': 'prefill', 'speculative_draft_attention_backend': 'ascend', 'speculative_dsa_topk_backend': 'sgl-kernel', 'speculative_draft_kv_cache_dtype': None, 'speculative_draft_window_size': None, 'speculative_moe_runner_backend': 'auto', 'speculative_moe_a2a_backend': None, 'speculative_draft_model_quantization': None, '_speculative_draft_quantization_explicitly_set': True, 'speculative_skip_dp_mlp_sync': False, 'enable_multi_layer_eagle': False, 'speculative_adaptive': False, 'speculative_adaptive_config': None, 'decoupled_spec_bind_endpoint': None, 'decoupled_spec_connect_endpoints': None, 'decoupled_spec_rank': None, 'decoupled_spec_role': 'null', 'spec_trace_dir': None, 'speculative_ngram_min_bfs_breadth': 1, 'speculative_ngram_max_bfs_breadth': 10, 'speculative_ngram_match_type': 'BFS', 'speculative_ngram_max_trie_depth': 18, 'speculative_ngram_capacity': 10000000, 'speculative_ngram_external_corpus_path': None, 'speculative_ngram_external_sam_budget': 0, 'speculative_ngram_external_corpus_max_tokens': 10000000, 'ep_size': 32, 'moe_a2a_backend': 'deepep', 'enable_w4a4_mxfp4_megamoe': False, 'deepep_v2_mode': 'direct', 'moe_runner_backend': 'auto', 'flashinfer_mxfp4_moe_precision': 'default', 'deepep_mode': 'auto', 'fuseep_mode': 2, 'deepep_dispatcher_output_dtype': 'auto', 'ep_num_redundant_experts': 0, 'ep_dispatch_algorithm': None, 'init_expert_location': 'trivial', 'enable_eplb': False, 'eplb_algorithm': 'auto', 'eplb_rebalance_num_iterations': 1000, 'eplb_rebalance_layers_per_chunk': None, 'eplb_min_rebalancing_utilization_threshold': 1.0, 'expert_distribution_recorder_mode': None, 'expert_distribution_recorder_buffer_size': 1000, 'expert_balancedness_report_mode': 'off', 'deepep_config': None, 'moe_dense_tp_size': None, 'elastic_ep_backend': None, 'enable_elastic_expert_backup': False, 'mooncake_ib_device': None, 'enable_waterfill': False, 'ep_join_mode': None, 'ep_join_rank_offset': 0, 'elastic_ep_initial_size': None, 'max_ep_size': None, 'elastic_ep_scale_timeout': 600, 'disable_flashinfer_cutlass_moe_fp4_allgather': False, 'disable_shared_experts_fusion': False, 'enforce_shared_experts_fusion': False, 'max_mamba_cache_size': None, 'mamba_ssm_dtype': None, 'mamba_max_states_per_path': -1, 'enable_mamba_cache_stochastic_rounding': False, 'mamba_cache_philox_rounds': 0, 'mamba_full_memory_ratio': 0.9, 'mamba_radix_cache_strategy': 'auto', 'uses_mamba_radix_cache': False, 'mamba_track_interval': 256, 'enable_int8_mamba_checkpoint': False, 'int8_mamba_ckpt_size': None, 'linear_attn_backend': 'triton', 'linear_attn_decode_backend': None, 'linear_attn_prefill_backend': None, 'linear_attn_verify_backend': 'triton', 'enable_linear_replayssm': False, 'linear_replayssm_cache_len': 16, 'enable_linear_replayssm_spec': False, 'enable_hierarchical_cache': False, 'hicache_host_memory_mode': 'cache', 'hicache_ratio': 2.0, 'hicache_size': 0, 'hicache_write_policy': 'write_through', 'hicache_io_backend': 'kernel', 'hicache_mem_layout': 'page_first', 'hicache_storage_backend': None, 'hicache_storage_prefetch_policy': 'timeout', 'hicache_storage_backend_extra_config': None, 'hicache_storage_prefetch_retry_poll_interval': 8, 'hicache_storage_prefetch_retry_max_attempts': 8, 'enable_unified_cache_external_linker': False, 'unified_cache_external_linker_backend': 'mooncake', 'enable_hisparse': False, 'hisparse_config': None, 'enable_broadcast_mm_inputs_process': False, 'enable_prefix_mm_cache': False, 'mm_enable_dp_encoder': False, 'mm_process_config': {}, 'mm_processor_worker_num': 0, 'mm_io_worker_num': 0, 'allowed_media_domains': [], 'media_url_max_file_size_mb': 64, 'mm_preprocess_cache_size_mb': None, 'trust_mm_content_hashes': False, 'limit_mm_data_per_request': None, 'enable_mm_global_cache': False, 'image_processor_backend': 'auto', 'mm_global_cache_backend': 'mooncake', 'disable_fast_image_processor': False, 'mm_feature_transport': 'cpu', 'enable_lora': None, 'enable_lora_overlap_loading': None, 'max_lora_rank': None, 'lora_target_modules': None, 'lora_paths': None, 'max_loaded_loras': None, 'max_loras_per_batch': 8, 'lora_eviction_policy': 'lru', 'lora_backend': 'csgmv', 'max_lora_chunk_size': 16, 'experts_shared_outer_loras': None, 'lora_use_virtual_experts': False, 'lora_strict_loading': False, 'lora_drain_wait_threshold': 0.0, 'enable_two_batch_overlap': False, 'enable_single_batch_overlap': False, 'tbo_token_distribution_threshold': 0.48, 'cpu_offload_gb': 0, 'offload_group_size': -1, 'offload_num_in_group': 1, 'offload_prefetch_step': 1, 'offload_mode': 'cpu', 'enable_lmcache': False, 'lmcache_config_file': None, 'enable_flexkv': False, 'flexkv_config_file': None, 'kt_weight_path': None, 'kt_method': 'AMXINT4', 'kt_cpuinfer': None, 'kt_threadpool_count': 2, 'kt_num_gpu_experts': None, 'kt_max_deferred_experts_per_token': None, 'dllm_algorithm': None, 'dllm_algorithm_config': None, 'dllm_fdfo': True, 'disaggregation_mode': 'null', 'disaggregation_transfer_backend': 'mooncake', 'disaggregation_bootstrap_port': 8998, 'disaggregation_ib_device': None, 'disaggregation_decode_enable_radix_cache': False, 'disaggregation_decode_enable_offload_kvcache': False, 'disaggregation_decode_retraction_backup': None, 'num_reserved_decode_tokens': 512, 'disaggregation_decode_extra_slots': None, 'disaggregation_decode_polling_interval': 1, 'optimistic_prefill_attempts': 0, 'encoder_only': False, 'language_only': False, 'language_model_only': False, 'encoder_transfer_backend': 'zmq_to_tokenizer', 'encoder_urls': [], 'encoder_bootstrap_port': 8997, 'encoder_register_urls': [], 'enable_adaptive_dispatch_to_encoder': False, 'enable_pdmux': False, 'pdmux_config_path': None, 'sm_group_num': 8, 'startup_weight_load_mode': 'serial', 'custom_weight_loader': [], 'weight_loader_disable_mmap': False, 'weight_loader_prefetch_checkpoints': False, 'weight_loader_prefetch_num_threads': 4, 'weight_loader_drop_cache_after_load': False, 'remote_instance_weight_loader_seed_instance_ip': None, 'remote_instance_weight_loader_seed_instance_service_port': None, 'remote_instance_weight_loader_send_weights_group_ports': None, 'remote_instance_weight_loader_backend': 'nccl', 'remote_instance_weight_loader_start_seed_via_transfer_engine': False, 'engine_info_bootstrap_port': 6789, 'modelexpress_config': None, 'download_dir': None, 'model_checksum': None, 'delete_ckpt_after_loading': False, 'decrypted_config_file': None, 'decrypted_draft_config_file': None, 'checkpoint_engine_wait_weights_before_ready': False, 'enable_prefill_delayer': False, 'prefill_delayer_max_delay_passes': 30, 'prefill_delayer_token_usage_low_watermark': None, 'prefill_delayer_forward_passes_buckets': None, 'prefill_delayer_wait_seconds_buckets': None, 'prefill_delayer_queue_min_ratio': None, 'prefill_delayer_max_delay_ms': None, 'min_free_slots_delay': None, 'enable_deterministic_inference': False, 'rl_on_policy_target': None, 'kv_canary': 'none', 'kv_canary_real_data': 'none', 'kv_canary_sweep_interval': 0, 'enable_dynamic_batch_tokenizer': False, 'dynamic_batch_tokenizer_batch_size': 32, 'dynamic_batch_tokenizer_batch_timeout': 0.002, 'enable_tokenizer_batch_encode': False, 'disable_tokenizer_batch_decode': False, 'debug_tensor_dump_output_folder': None, 'debug_tensor_dump_layers': None, 'debug_tensor_dump_input_file': None, 'enable_memory_saver': False, 'enable_weights_cpu_backup': False, 'enable_draft_weights_cpu_backup': False, 'enable_custom_logit_processor': False, 'enable_return_hidden_states': False, 'return_hidden_states_mode': None, 'enable_return_routed_experts': False, 'enable_return_indexer_topk': False, 'sampling_mask_max_tokens': 4096, 'disable_outlines_disk_cache': False, 'enable_mis': False, 'weight_cache_mode': 'off', 'weight_cache_socket': None, 'weight_cache_timeout': 1800, 'forward_hooks': None, 'msprobe_dump_config': None, 'ple_offload_embedding': None, 'ple_offload_backend': 'pinned', 'ple_offload_dir': None, 'disaggregation_enable_kv_checksum': False, 'enable_pd_role_switch': False, 'speculative_domino_candidate_pool_size': 2048, 'flashinfer_a2a_dispatch_type': None, 'cuda_graph_max_seq_len_prefill': None, 'prefill_kv_cache_dequant_dtype': 'auto', 'dsv4_attn_backend': 'auto', 'otlp_service_name': None, '_radix_eviction_policy_explicitly_set': False, 'hicache_host_memory_fraction': 0.8, 'enable_linker_mla_dedup': False, '_swa_full_tokens_ratio_explicitly_set': False, 'swa_prefix_tails': None, 'enable_encoder_swa_bounded_replay': False, 'enable_decoder_swa_bounded_replay': False, 'enable_response_store': False, 'disaggregation_decode_host_receive_threshold': 0.0, 'speculative_draft_sink_size': None, 'disable_aiter_allreduce_fusion_in_prefill': False, 'disable_aiter_allreduce_fusion_in_decode': False, 'grpc_response_timeout_secs': 300}
[2026-09-29 20:53:39] get env SGLANG_ENABLE_TORCH_COMPILE = 0
[2026-09-29 20:53:39] Cannot detect CUDA architecture.
[2026-09-29 20:53:39] Ignore import error when loading sglang.srt.multimodal.processors.inkling: No module named 'cutlass'
[2026-09-29 20:53:39] torchcodec is not installed; audio inputs will fail at request time
[2026-09-29 20:53:39] Ignore import error when loading sglang.srt.multimodal.processors.mimo_v2: No module named 'torchcodec'
[2026-09-29 20:53:39] get env TRITON_CACHE_DIR = /root/.cache/sglang/triton
[transformers] `KimiK3Processor` defines `image_processor_class = 'AutoImageProcessor'`, which is deprecated. Register the correct mapping in `AutoImageProcessor` instead.
[2026-09-29 20:53:40] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 20:53:40] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 20:53:40] Ignore import error when loading sglang.srt.models.bailing_moe_linear: No module named 'vllm'
[2026-09-29 20:53:40] Ignore import error when loading sglang.srt.models.bailing_moe_nextn: No module named 'vllm'
[2026-09-29 20:53:40] Ignore import error when loading sglang.srt.models.falcon_mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:53:40] Ignore import error when loading sglang.srt.models.inkling: No module named 'cutlass'
[2026-09-29 20:53:40] Ignore import error when loading sglang.srt.models.mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:53:40] Ignore import error when loading sglang.srt.models.mindspore: No module named 'mindspore'
[2026-09-29 20:53:40] Multimodal preprocess cache enabled for KimiK3ImageProcessor: 256 MiB total (256 MiB per tokenizer worker), at most 8192 entries; caller content hashes are verified.
[2026-09-29 20:53:40] Multimodal data loading enabled with 16 worker threads (auto).
[2026-09-29 20:53:40] No HuggingFace chat template found
[2026-09-29 20:53:40] No chat template found, defaulting to 'string' content format
[2026-09-29 20:53:54 TP5 EP5] Init parallel begin.
[2026-09-29 20:53:56 TP5 EP5] get env HCCL_BUFFSIZE = 2000
[2026-09-29 20:53:56 TP4 EP4] Init parallel begin.
[2026-09-29 20:53:58 TP4 EP4] get env HCCL_BUFFSIZE = 2000
[2026-09-29 20:53:59 TP1 EP1] Init parallel begin.
[2026-09-29 20:53:59 TP3 EP3] Init parallel begin.
[2026-09-29 20:53:59 TP7 EP7] Init parallel begin.
[2026-09-29 20:54:00] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 20:54:00] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 20:54:00 TP2 EP2] Init parallel begin.
/sgl-workspace/sglang/python/sglang/srt/utils/hf_transformers/tokenizer.py:433: UserWarning: Using a slow tokenizer. This might cause a significant slowdown. Consider using a fast tokenizer instead.
  warnings.warn(
[2026-09-29 20:54:00] Applying special tokens cache patch for Kimi tokenizer: <class 'transformers_modules.kimi_k3_27.caf40b2773f9029e.tokenization_kimi.TikTokenTokenizer'>
[2026-09-29 20:54:00 TP0 EP0] Init parallel begin.
[2026-09-29 20:54:01 TP6 EP6] Init parallel begin.
[2026-09-29 20:54:01 TP1 EP1] get env HCCL_BUFFSIZE = 2000
[2026-09-29 20:54:01 TP3 EP3] get env HCCL_BUFFSIZE = 2000
[2026-09-29 20:54:02 TP7 EP7] get env HCCL_BUFFSIZE = 2000
[2026-09-29 20:54:02 TP2 EP2] get env HCCL_BUFFSIZE = 2000
[2026-09-29 20:54:02 TP0 EP0] get env HCCL_BUFFSIZE = 2000
[2026-09-29 20:54:03 TP6 EP6] get env HCCL_BUFFSIZE = 2000
[Gloo] Rank 0 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 6 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 7 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 2 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 3 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 1 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 4 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 5 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 0 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 5 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 4 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 7 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 3 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 6 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 2 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 1 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[2026-09-29 20:54:09 TP0 EP0] get env SGLANG_HOST_IP = 141.61.94.111
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 2 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 0 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 1 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 3 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 1 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 2 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 3 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 1 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 6 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 3 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 7 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 5 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 4 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 2 is connected to 31 peer ranks. Expected number of connected peer ranks is : 31
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[2026-09-29 20:54:09 TP0 EP0] Init parallel ends. elapsed=9.02 s
[2026-09-29 20:54:09 TP1 EP1] Init parallel ends. elapsed=10.69 s
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[2026-09-29 20:54:09 TP4 EP4] Init parallel ends. elapsed=13.31 s
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[2026-09-29 20:54:09 TP6 EP6] Init parallel ends. elapsed=8.64 s
[2026-09-29 20:54:09 TP7 EP7] Init parallel ends. elapsed=10.00 s
[2026-09-29 20:54:09 TP2 EP2] Init parallel ends. elapsed=9.47 s
[2026-09-29 20:54:09 TP5 EP5] Init parallel ends. elapsed=15.25 s
[2026-09-29 20:54:09 TP3 EP3] Init parallel ends. elapsed=10.63 s
[transformers] `KimiK3Processor` defines `image_processor_class = 'AutoImageProcessor'`, which is deprecated. Register the correct mapping in `AutoImageProcessor` instead.
[transformers] `KimiK3Processor` defines `image_processor_class = 'AutoImageProcessor'`, which is deprecated. Register the correct mapping in `AutoImageProcessor` instead.
[transformers] `KimiK3Processor` defines `image_processor_class = 'AutoImageProcessor'`, which is deprecated. Register the correct mapping in `AutoImageProcessor` instead.
[transformers] `KimiK3Processor` defines `image_processor_class = 'AutoImageProcessor'`, which is deprecated. Register the correct mapping in `AutoImageProcessor` instead.
[transformers] `KimiK3Processor` defines `image_processor_class = 'AutoImageProcessor'`, which is deprecated. Register the correct mapping in `AutoImageProcessor` instead.
[transformers] `KimiK3Processor` defines `image_processor_class = 'AutoImageProcessor'`, which is deprecated. Register the correct mapping in `AutoImageProcessor` instead.
[transformers] `KimiK3Processor` defines `image_processor_class = 'AutoImageProcessor'`, which is deprecated. Register the correct mapping in `AutoImageProcessor` instead.
[transformers] `KimiK3Processor` defines `image_processor_class = 'AutoImageProcessor'`, which is deprecated. Register the correct mapping in `AutoImageProcessor` instead.
[2026-09-29 20:54:10 TP0 EP0] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 20:54:10 TP0 EP0] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 20:54:10 TP1 EP1] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 20:54:10 TP1 EP1] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 20:54:10 TP4 EP4] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 20:54:10 TP4 EP4] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 20:54:10 TP2 EP2] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 20:54:10 TP2 EP2] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 20:54:10 TP6 EP6] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 20:54:10 TP6 EP6] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 20:54:10 TP7 EP7] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 20:54:10 TP7 EP7] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 20:54:10 TP5 EP5] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 20:54:10 TP5 EP5] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 20:54:10 TP3 EP3] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 20:54:10 TP3 EP3] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 20:54:10 TP0 EP0] get env SGLANG_ENABLE_TORCH_COMPILE = 0
[2026-09-29 20:54:10 TP0 EP0] Cannot detect CUDA architecture.
[2026-09-29 20:54:10 TP4 EP4] get env SGLANG_ENABLE_TORCH_COMPILE = 0
[2026-09-29 20:54:10 TP2 EP2] get env SGLANG_ENABLE_TORCH_COMPILE = 0
[2026-09-29 20:54:10 TP4 EP4] Cannot detect CUDA architecture.
[2026-09-29 20:54:10 TP2 EP2] Cannot detect CUDA architecture.
[2026-09-29 20:54:10 TP1 EP1] get env SGLANG_ENABLE_TORCH_COMPILE = 0
[2026-09-29 20:54:10 TP1 EP1] Cannot detect CUDA architecture.
[2026-09-29 20:54:10 TP7 EP7] get env SGLANG_ENABLE_TORCH_COMPILE = 0
[2026-09-29 20:54:10 TP7 EP7] Cannot detect CUDA architecture.
[2026-09-29 20:54:10 TP6 EP6] get env SGLANG_ENABLE_TORCH_COMPILE = 0
[2026-09-29 20:54:10 TP6 EP6] Cannot detect CUDA architecture.
[2026-09-29 20:54:10 TP5 EP5] get env SGLANG_ENABLE_TORCH_COMPILE = 0
[2026-09-29 20:54:10 TP5 EP5] Cannot detect CUDA architecture.
[2026-09-29 20:54:10 TP3 EP3] get env SGLANG_ENABLE_TORCH_COMPILE = 0
[2026-09-29 20:54:10 TP3 EP3] Cannot detect CUDA architecture.
/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/contrib/transfer_to_npu.py:385: ImportWarning: 
    *************************************************************************************************************
    The torch.Tensor.cuda and torch.nn.Module.cuda are replaced with torch.Tensor.npu and torch.nn.Module.npu now..
    The torch.cuda.DoubleTensor is replaced with torch.npu.FloatTensor cause the double type is not supported now..
    The backend in torch.distributed.init_process_group set to hccl now..
    The torch.cuda.* and torch.cuda.amp.* are replaced with torch.npu.* and torch.npu.amp.* now..
    The device parameters have been replaced with npu in the function below:
    torch.logspace, torch.randint, torch.hann_window, torch.rand, torch.full_like, torch.ones_like, torch.rand_like, torch.randperm, torch.arange, torch.frombuffer, torch.normal, torch._empty_per_channel_affine_quantized, torch.empty_strided, torch.empty_like, torch.scalar_tensor, torch.tril_indices, torch.bartlett_window, torch.ones, torch.sparse_coo_tensor, torch.randn, torch.kaiser_window, torch.tensor, torch.triu_indices, torch.as_tensor, torch.zeros, torch.randint_like, torch.full, torch.eye, torch._sparse_csr_tensor_unsafe, torch.empty, torch._sparse_coo_tensor_unsafe, torch.blackman_window, torch.zeros_like, torch.range, torch.sparse_csr_tensor, torch.randn_like, torch.from_file, torch._cudnn_init_dropout_state, torch._empty_affine_quantized, torch.linspace, torch.hamming_window, torch.empty_quantized, torch._pin_memory, torch.load, torch.set_default_device, torch.get_device_module, torch.sparse_compressed_tensor, torch.Tensor.new_empty, torch.Tensor.new_empty_strided, torch.Tensor.new_full, torch.Tensor.new_ones, torch.Tensor.new_tensor, torch.Tensor.new_zeros, torch.Tensor.to, torch.Tensor.pin_memory, torch.nn.Module.to, torch.nn.Module.to_empty
    *************************************************************************************************************
    
  warnings.warn(msg, ImportWarning)
/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/contrib/transfer_to_npu.py:311: RuntimeWarning: torch.jit.script and torch.jit.script_method will be disabled by transfer_to_npu, which currently does not support them, if you need to enable them, please do not use transfer_to_npu.
  warnings.warn(msg, RuntimeWarning)
/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/contrib/transfer_to_npu.py:311: RuntimeWarning: torch.jit.script and torch.jit.script_method will be disabled by transfer_to_npu, which currently does not support them, if you need to enable them, please do not use transfer_to_npu.
  warnings.warn(msg, RuntimeWarning)
/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/contrib/transfer_to_npu.py:311: RuntimeWarning: torch.jit.script and torch.jit.script_method will be disabled by transfer_to_npu, which currently does not support them, if you need to enable them, please do not use transfer_to_npu.
  warnings.warn(msg, RuntimeWarning)
/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/contrib/transfer_to_npu.py:311: RuntimeWarning: torch.jit.script and torch.jit.script_method will be disabled by transfer_to_npu, which currently does not support them, if you need to enable them, please do not use transfer_to_npu.
  warnings.warn(msg, RuntimeWarning)
/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/contrib/transfer_to_npu.py:311: RuntimeWarning: torch.jit.script and torch.jit.script_method will be disabled by transfer_to_npu, which currently does not support them, if you need to enable them, please do not use transfer_to_npu.
  warnings.warn(msg, RuntimeWarning)
/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/contrib/transfer_to_npu.py:311: RuntimeWarning: torch.jit.script and torch.jit.script_method will be disabled by transfer_to_npu, which currently does not support them, if you need to enable them, please do not use transfer_to_npu.
  warnings.warn(msg, RuntimeWarning)
/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/contrib/transfer_to_npu.py:311: RuntimeWarning: torch.jit.script and torch.jit.script_method will be disabled by transfer_to_npu, which currently does not support them, if you need to enable them, please do not use transfer_to_npu.
  warnings.warn(msg, RuntimeWarning)
/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/contrib/transfer_to_npu.py:311: RuntimeWarning: torch.jit.script and torch.jit.script_method will be disabled by transfer_to_npu, which currently does not support them, if you need to enable them, please do not use transfer_to_npu.
  warnings.warn(msg, RuntimeWarning)
[rank0]:[W929 20:54:11.134051500 OptionRegister.cpp:95] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
[rank4]:[W929 20:54:11.159877830 OptionRegister.cpp:95] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
[rank7]:[W929 20:54:11.177453030 OptionRegister.cpp:95] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
[rank1]:[W929 20:54:11.178478440 OptionRegister.cpp:95] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
[rank2]:[W929 20:54:11.178993250 OptionRegister.cpp:95] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
[rank6]:[W929 20:54:11.221655450 OptionRegister.cpp:95] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
[rank5]:[W929 20:54:11.232750220 OptionRegister.cpp:95] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
[rank3]:[W929 20:54:11.257322470 OptionRegister.cpp:95] Warning: Current device only support allow_internal_format=False, the requested value True is invalid and has been reverted to False. (function operator())
[2026-09-29 20:54:11 TP4 EP4] Ignore import error when loading sglang.srt.multimodal.processors.inkling: No module named 'cutlass'
[2026-09-29 20:54:11 TP7 EP7] Ignore import error when loading sglang.srt.multimodal.processors.inkling: No module named 'cutlass'
[2026-09-29 20:54:11 TP2 EP2] Ignore import error when loading sglang.srt.multimodal.processors.inkling: No module named 'cutlass'
[2026-09-29 20:54:11 TP1 EP1] Ignore import error when loading sglang.srt.multimodal.processors.inkling: No module named 'cutlass'
[2026-09-29 20:54:11 TP4 EP4] torchcodec is not installed; audio inputs will fail at request time
[2026-09-29 20:54:11 TP4 EP4] Ignore import error when loading sglang.srt.multimodal.processors.mimo_v2: No module named 'torchcodec'
[2026-09-29 20:54:11 TP5 EP5] Ignore import error when loading sglang.srt.multimodal.processors.inkling: No module named 'cutlass'
[2026-09-29 20:54:11 TP3 EP3] Ignore import error when loading sglang.srt.multimodal.processors.inkling: No module named 'cutlass'
[2026-09-29 20:54:11 TP7 EP7] torchcodec is not installed; audio inputs will fail at request time
[2026-09-29 20:54:11 TP7 EP7] Ignore import error when loading sglang.srt.multimodal.processors.mimo_v2: No module named 'torchcodec'
[2026-09-29 20:54:11 TP0 EP0] Ignore import error when loading sglang.srt.multimodal.processors.inkling: No module named 'cutlass'
[2026-09-29 20:54:11 TP2 EP2] torchcodec is not installed; audio inputs will fail at request time
[2026-09-29 20:54:11 TP4 EP4] get env TRITON_CACHE_DIR = /root/.cache/sglang/triton
[2026-09-29 20:54:11 TP2 EP2] Ignore import error when loading sglang.srt.multimodal.processors.mimo_v2: No module named 'torchcodec'
[2026-09-29 20:54:11 TP6 EP6] Ignore import error when loading sglang.srt.multimodal.processors.inkling: No module named 'cutlass'
[2026-09-29 20:54:11 TP1 EP1] torchcodec is not installed; audio inputs will fail at request time
[2026-09-29 20:54:11 TP1 EP1] Ignore import error when loading sglang.srt.multimodal.processors.mimo_v2: No module named 'torchcodec'
[2026-09-29 20:54:11 TP4 EP4] Multimodal preprocess cache enabled for KimiK3ImageProcessor: 256 MiB total (256 MiB per tokenizer worker), at most 8192 entries; caller content hashes are verified.
[2026-09-29 20:54:11 TP4 EP4] Multimodal data loading enabled with 16 worker threads (auto).
[2026-09-29 20:54:11 TP5 EP5] torchcodec is not installed; audio inputs will fail at request time
[2026-09-29 20:54:11 TP5 EP5] Ignore import error when loading sglang.srt.multimodal.processors.mimo_v2: No module named 'torchcodec'
[2026-09-29 20:54:11 TP3 EP3] torchcodec is not installed; audio inputs will fail at request time
[2026-09-29 20:54:11 TP3 EP3] Ignore import error when loading sglang.srt.multimodal.processors.mimo_v2: No module named 'torchcodec'
[2026-09-29 20:54:11 TP7 EP7] get env TRITON_CACHE_DIR = /root/.cache/sglang/triton
[2026-09-29 20:54:11 TP2 EP2] get env TRITON_CACHE_DIR = /root/.cache/sglang/triton
[2026-09-29 20:54:11 TP1 EP1] get env TRITON_CACHE_DIR = /root/.cache/sglang/triton
[2026-09-29 20:54:11 TP0 EP0] torchcodec is not installed; audio inputs will fail at request time
[2026-09-29 20:54:11 TP0 EP0] Ignore import error when loading sglang.srt.multimodal.processors.mimo_v2: No module named 'torchcodec'
[2026-09-29 20:54:11 TP6 EP6] torchcodec is not installed; audio inputs will fail at request time
[2026-09-29 20:54:11 TP6 EP6] Ignore import error when loading sglang.srt.multimodal.processors.mimo_v2: No module named 'torchcodec'
[2026-09-29 20:54:11 TP7 EP7] Multimodal preprocess cache enabled for KimiK3ImageProcessor: 256 MiB total (256 MiB per tokenizer worker), at most 8192 entries; caller content hashes are verified.
[2026-09-29 20:54:11 TP7 EP7] Multimodal data loading enabled with 16 worker threads (auto).
[2026-09-29 20:54:11 TP2 EP2] Multimodal preprocess cache enabled for KimiK3ImageProcessor: 256 MiB total (256 MiB per tokenizer worker), at most 8192 entries; caller content hashes are verified.
[2026-09-29 20:54:11 TP2 EP2] Multimodal data loading enabled with 16 worker threads (auto).
[2026-09-29 20:54:11 TP5 EP5] get env TRITON_CACHE_DIR = /root/.cache/sglang/triton
[2026-09-29 20:54:12 TP1 EP1] Multimodal preprocess cache enabled for KimiK3ImageProcessor: 256 MiB total (256 MiB per tokenizer worker), at most 8192 entries; caller content hashes are verified.
[2026-09-29 20:54:12 TP1 EP1] Multimodal data loading enabled with 16 worker threads (auto).
[2026-09-29 20:54:12 TP3 EP3] get env TRITON_CACHE_DIR = /root/.cache/sglang/triton
[2026-09-29 20:54:12 TP5 EP5] Multimodal preprocess cache enabled for KimiK3ImageProcessor: 256 MiB total (256 MiB per tokenizer worker), at most 8192 entries; caller content hashes are verified.
[2026-09-29 20:54:12 TP5 EP5] Multimodal data loading enabled with 16 worker threads (auto).
[2026-09-29 20:54:12 TP3 EP3] Multimodal preprocess cache enabled for KimiK3ImageProcessor: 256 MiB total (256 MiB per tokenizer worker), at most 8192 entries; caller content hashes are verified.
[2026-09-29 20:54:12 TP3 EP3] Multimodal data loading enabled with 16 worker threads (auto).
[2026-09-29 20:54:12 TP0 EP0] get env TRITON_CACHE_DIR = /root/.cache/sglang/triton
[2026-09-29 20:54:12 TP6 EP6] get env TRITON_CACHE_DIR = /root/.cache/sglang/triton
[2026-09-29 20:54:12 TP0 EP0] Multimodal preprocess cache enabled for KimiK3ImageProcessor: 256 MiB total (256 MiB per tokenizer worker), at most 8192 entries; caller content hashes are verified.
[2026-09-29 20:54:12 TP0 EP0] Multimodal data loading enabled with 16 worker threads (auto).
[2026-09-29 20:54:12 TP6 EP6] Multimodal preprocess cache enabled for KimiK3ImageProcessor: 256 MiB total (256 MiB per tokenizer worker), at most 8192 entries; caller content hashes are verified.
[2026-09-29 20:54:12 TP6 EP6] Multimodal data loading enabled with 16 worker threads (auto).
[2026-09-29 20:54:18 TP0 EP0] Memory baseline taken. mem usage=-0.00 GB
[2026-09-29 20:54:18 TP7 EP7] Memory baseline taken. mem usage=0.00 GB
[2026-09-29 20:54:18 TP6 EP6] Memory baseline taken. mem usage=-0.00 GB
[2026-09-29 20:54:18 TP4 EP4] Memory baseline taken. mem usage=0.00 GB
[2026-09-29 20:54:18 TP3 EP3] Memory baseline taken. mem usage=0.00 GB
[2026-09-29 20:54:18 TP5 EP5] Memory baseline taken. mem usage=0.00 GB
[2026-09-29 20:54:18 TP2 EP2] Memory baseline taken. mem usage=0.00 GB
[2026-09-29 20:54:18 TP1 EP1] Memory baseline taken. mem usage=0.00 GB
[2026-09-29 20:54:19 TP2 EP2] Ignore import error when loading sglang.srt.models.bailing_moe_linear: No module named 'vllm'
[2026-09-29 20:54:19 TP1 EP1] Ignore import error when loading sglang.srt.models.bailing_moe_linear: No module named 'vllm'
[2026-09-29 20:54:19 TP2 EP2] Ignore import error when loading sglang.srt.models.bailing_moe_nextn: No module named 'vllm'
[2026-09-29 20:54:19 TP3 EP3] Ignore import error when loading sglang.srt.models.bailing_moe_linear: No module named 'vllm'
[2026-09-29 20:54:19 TP1 EP1] Ignore import error when loading sglang.srt.models.bailing_moe_nextn: No module named 'vllm'
[2026-09-29 20:54:19 TP3 EP3] Ignore import error when loading sglang.srt.models.bailing_moe_nextn: No module named 'vllm'
[2026-09-29 20:54:19 TP0 EP0] Ignore import error when loading sglang.srt.models.bailing_moe_linear: No module named 'vllm'
[2026-09-29 20:54:19 TP0 EP0] Ignore import error when loading sglang.srt.models.bailing_moe_nextn: No module named 'vllm'
[2026-09-29 20:54:19 TP6 EP6] Ignore import error when loading sglang.srt.models.bailing_moe_linear: No module named 'vllm'
[2026-09-29 20:54:19 TP6 EP6] Ignore import error when loading sglang.srt.models.bailing_moe_nextn: No module named 'vllm'
[2026-09-29 20:54:19 TP4 EP4] Ignore import error when loading sglang.srt.models.bailing_moe_linear: No module named 'vllm'
[2026-09-29 20:54:19 TP4 EP4] Ignore import error when loading sglang.srt.models.bailing_moe_nextn: No module named 'vllm'
[2026-09-29 20:54:19 TP2 EP2] Ignore import error when loading sglang.srt.models.falcon_mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:54:19 TP3 EP3] Ignore import error when loading sglang.srt.models.falcon_mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:54:19 TP1 EP1] Ignore import error when loading sglang.srt.models.falcon_mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:54:19 TP0 EP0] Ignore import error when loading sglang.srt.models.falcon_mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:54:19 TP5 EP5] Ignore import error when loading sglang.srt.models.bailing_moe_linear: No module named 'vllm'
[2026-09-29 20:54:19 TP5 EP5] Ignore import error when loading sglang.srt.models.bailing_moe_nextn: No module named 'vllm'
[2026-09-29 20:54:19 TP6 EP6] Ignore import error when loading sglang.srt.models.falcon_mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:54:19 TP4 EP4] Ignore import error when loading sglang.srt.models.falcon_mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:54:19 TP5 EP5] Ignore import error when loading sglang.srt.models.falcon_mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:54:19 TP2 EP2] Ignore import error when loading sglang.srt.models.inkling: No module named 'cutlass'
[2026-09-29 20:54:19 TP1 EP1] Ignore import error when loading sglang.srt.models.inkling: No module named 'cutlass'
[2026-09-29 20:54:19 TP3 EP3] Ignore import error when loading sglang.srt.models.inkling: No module named 'cutlass'
[2026-09-29 20:54:19 TP0 EP0] Ignore import error when loading sglang.srt.models.inkling: No module named 'cutlass'
[2026-09-29 20:54:19 TP6 EP6] Ignore import error when loading sglang.srt.models.inkling: No module named 'cutlass'
[2026-09-29 20:54:19 TP7 EP7] Ignore import error when loading sglang.srt.models.bailing_moe_linear: No module named 'vllm'
[2026-09-29 20:54:19 TP7 EP7] Ignore import error when loading sglang.srt.models.bailing_moe_nextn: No module named 'vllm'
[2026-09-29 20:54:19 TP4 EP4] Ignore import error when loading sglang.srt.models.inkling: No module named 'cutlass'
[2026-09-29 20:54:19 TP5 EP5] Ignore import error when loading sglang.srt.models.inkling: No module named 'cutlass'
[2026-09-29 20:54:19 TP2 EP2] Ignore import error when loading sglang.srt.models.mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:54:19 TP7 EP7] Ignore import error when loading sglang.srt.models.falcon_mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:54:19 TP1 EP1] Ignore import error when loading sglang.srt.models.mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:54:19 TP2 EP2] Ignore import error when loading sglang.srt.models.mindspore: No module named 'mindspore'
[2026-09-29 20:54:19 TP3 EP3] Ignore import error when loading sglang.srt.models.mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:54:19 TP0 EP0] Ignore import error when loading sglang.srt.models.mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:54:19 TP6 EP6] Ignore import error when loading sglang.srt.models.mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:54:19 TP1 EP1] Ignore import error when loading sglang.srt.models.mindspore: No module named 'mindspore'
[2026-09-29 20:54:19 TP3 EP3] Ignore import error when loading sglang.srt.models.mindspore: No module named 'mindspore'
[2026-09-29 20:54:19 TP6 EP6] Ignore import error when loading sglang.srt.models.mindspore: No module named 'mindspore'
[2026-09-29 20:54:19 TP0 EP0] Ignore import error when loading sglang.srt.models.mindspore: No module named 'mindspore'
[2026-09-29 20:54:19 TP4 EP4] Ignore import error when loading sglang.srt.models.mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:54:19 TP4 EP4] Ignore import error when loading sglang.srt.models.mindspore: No module named 'mindspore'
[2026-09-29 20:54:19 TP5 EP5] Ignore import error when loading sglang.srt.models.mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:54:19 TP7 EP7] Ignore import error when loading sglang.srt.models.inkling: No module named 'cutlass'
[2026-09-29 20:54:19 TP5 EP5] Ignore import error when loading sglang.srt.models.mindspore: No module named 'mindspore'
[2026-09-29 20:54:19 TP2 EP2] Load weight begin. avail mem=90.98 GB
[2026-09-29 20:54:19 TP1 EP1] Load weight begin. avail mem=90.98 GB
[2026-09-29 20:54:19 TP3 EP3] Load weight begin. avail mem=90.98 GB
[2026-09-29 20:54:19 TP6 EP6] Load weight begin. avail mem=90.98 GB
[2026-09-29 20:54:19 TP0 EP0] Load weight begin. avail mem=90.71 GB
[2026-09-29 20:54:19 TP2 EP2] Kimi-K3 vision attention uses shape-aware auto selection on B300/GB300 (Triton for small workloads, FA4 otherwise).
[2026-09-29 20:54:19 TP1 EP1] Kimi-K3 vision attention uses shape-aware auto selection on B300/GB300 (Triton for small workloads, FA4 otherwise).
[2026-09-29 20:54:19 TP3 EP3] Kimi-K3 vision attention uses shape-aware auto selection on B300/GB300 (Triton for small workloads, FA4 otherwise).
[2026-09-29 20:54:19 TP6 EP6] Kimi-K3 vision attention uses shape-aware auto selection on B300/GB300 (Triton for small workloads, FA4 otherwise).
[2026-09-29 20:54:19 TP0 EP0] Kimi-K3 vision attention uses shape-aware auto selection on B300/GB300 (Triton for small workloads, FA4 otherwise).
[2026-09-29 20:54:19 TP4 EP4] Load weight begin. avail mem=90.99 GB
[2026-09-29 20:54:19 TP4 EP4] Kimi-K3 vision attention uses shape-aware auto selection on B300/GB300 (Triton for small workloads, FA4 otherwise).
[2026-09-29 20:54:19 TP7 EP7] Ignore import error when loading sglang.srt.models.mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-09-29 20:54:19 TP5 EP5] Load weight begin. avail mem=90.99 GB
[2026-09-29 20:54:19 TP7 EP7] Ignore import error when loading sglang.srt.models.mindspore: No module named 'mindspore'
[2026-09-29 20:54:19 TP5 EP5] Kimi-K3 vision attention uses shape-aware auto selection on B300/GB300 (Triton for small workloads, FA4 otherwise).
[2026-09-29 20:54:19 TP2 EP2] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-09-29 20:54:19 TP2 EP2] Using NPUCompressedTensorsW4A8mxfp4MoE
[2026-09-29 20:54:19 TP1 EP1] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-09-29 20:54:19 TP0 EP0] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-09-29 20:54:19 TP7 EP7] Load weight begin. avail mem=90.99 GB
[2026-09-29 20:54:19 TP6 EP6] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-09-29 20:54:19 TP0 EP0] Using NPUCompressedTensorsW4A8mxfp4MoE
[2026-09-29 20:54:19 TP1 EP1] Using NPUCompressedTensorsW4A8mxfp4MoE
[2026-09-29 20:54:19 TP4 EP4] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-09-29 20:54:19 TP7 EP7] Kimi-K3 vision attention uses shape-aware auto selection on B300/GB300 (Triton for small workloads, FA4 otherwise).
[2026-09-29 20:54:19 TP3 EP3] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-09-29 20:54:19 TP6 EP6] Using NPUCompressedTensorsW4A8mxfp4MoE
[2026-09-29 20:54:19 TP4 EP4] Using NPUCompressedTensorsW4A8mxfp4MoE
[2026-09-29 20:54:19 TP5 EP5] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-09-29 20:54:19 TP2 EP2] get env SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK = 128
[2026-09-29 20:54:19 TP3 EP3] Using NPUCompressedTensorsW4A8mxfp4MoE
[2026-09-29 20:54:19 TP0 EP0] get env SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK = 128
[2026-09-29 20:54:19 TP1 EP1] get env SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK = 128
[2026-09-29 20:54:19 TP5 EP5] Using NPUCompressedTensorsW4A8mxfp4MoE
[2026-09-29 20:54:19 TP4 EP4] get env SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK = 128
[2026-09-29 20:54:19 TP6 EP6] get env SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK = 128
[2026-09-29 20:54:19 TP3 EP3] get env SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK = 128
[2026-09-29 20:54:19 TP2 EP2] K3 SP collective requires SM103, TP4/TP8, MegaMoE/DeepEP, and CustomAllReduceV2 with multicast; using NCCL.
[2026-09-29 20:54:19 TP1 EP1] K3 SP collective requires SM103, TP4/TP8, MegaMoE/DeepEP, and CustomAllReduceV2 with multicast; using NCCL.
[2026-09-29 20:54:19 TP0 EP0] K3 SP collective requires SM103, TP4/TP8, MegaMoE/DeepEP, and CustomAllReduceV2 with multicast; using NCCL.
[2026-09-29 20:54:19 TP4 EP4] K3 SP collective requires SM103, TP4/TP8, MegaMoE/DeepEP, and CustomAllReduceV2 with multicast; using NCCL.
[2026-09-29 20:54:19 TP5 EP5] get env SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK = 128
[2026-09-29 20:54:19 TP3 EP3] K3 SP collective requires SM103, TP4/TP8, MegaMoE/DeepEP, and CustomAllReduceV2 with multicast; using NCCL.
[2026-09-29 20:54:19 TP6 EP6] K3 SP collective requires SM103, TP4/TP8, MegaMoE/DeepEP, and CustomAllReduceV2 with multicast; using NCCL.
[2026-09-29 20:54:19 TP5 EP5] K3 SP collective requires SM103, TP4/TP8, MegaMoE/DeepEP, and CustomAllReduceV2 with multicast; using NCCL.
[2026-09-29 20:54:19 TP7 EP7] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-09-29 20:54:19 TP7 EP7] Using NPUCompressedTensorsW4A8mxfp4MoE
[2026-09-29 20:54:19 TP7 EP7] get env SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK = 128
[2026-09-29 20:54:19 TP7 EP7] K3 SP collective requires SM103, TP4/TP8, MegaMoE/DeepEP, and CustomAllReduceV2 with multicast; using NCCL.
[2026-09-29 20:54:21 TP0 EP0] multimem all-gather disabled because the TP group spans across nodes.
[2026-09-29 20:54:21 TP1 EP1] multimem all-gather disabled because the TP group spans across nodes.
[2026-09-29 20:54:21 TP2 EP2] multimem all-gather disabled because the TP group spans across nodes.
[2026-09-29 20:54:21 TP3 EP3] multimem all-gather disabled because the TP group spans across nodes.
[2026-09-29 20:54:21 TP4 EP4] multimem all-gather disabled because the TP group spans across nodes.
[2026-09-29 20:54:21 TP5 EP5] multimem all-gather disabled because the TP group spans across nodes.
[2026-09-29 20:54:21 TP6 EP6] multimem all-gather disabled because the TP group spans across nodes.
[2026-09-29 20:54:21 TP7 EP7] multimem all-gather disabled because the TP group spans across nodes.
Multi-thread loading shards:  96% Completed | 92/96 [02:15<00:03,  1.24it/s][2026-09-29 20:56:38 TP5 EP5] Load weight end. elapsed=139.06 s, type=KimiK3ForConditionalGeneration, quant=compressed-tensors, avail mem=29.35 GB, mem usage=61.63 GB.
[2026-09-29 20:56:38 TP6 EP6] Load weight end. elapsed=139.08 s, type=KimiK3ForConditionalGeneration, quant=compressed-tensors, avail mem=29.35 GB, mem usage=61.63 GB.
[2026-09-29 20:56:38 TP7 EP7] Load weight end. elapsed=139.04 s, type=KimiK3ForConditionalGeneration, quant=compressed-tensors, avail mem=29.35 GB, mem usage=61.63 GB.
Multi-thread loading shards:  98% Completed | 94/96 [02:16<00:01,  1.73it/s][2026-09-29 20:56:39 TP4 EP4] Load weight end. elapsed=140.30 s, type=KimiK3ForConditionalGeneration, quant=compressed-tensors, avail mem=29.35 GB, mem usage=61.63 GB.
Multi-thread loading shards: 100% Completed | 96/96 [02:17<00:00,  1.43s/it]
[2026-09-29 20:56:39 TP0 EP0] Load weight end. elapsed=140.74 s, type=KimiK3ForConditionalGeneration, quant=compressed-tensors, avail mem=29.08 GB, mem usage=61.63 GB.
[2026-09-29 20:56:40 TP3 EP3] Load weight end. elapsed=141.52 s, type=KimiK3ForConditionalGeneration, quant=compressed-tensors, avail mem=29.35 GB, mem usage=61.63 GB.
[2026-09-29 20:56:44 TP1 EP1] Load weight end. elapsed=145.12 s, type=KimiK3ForConditionalGeneration, quant=compressed-tensors, avail mem=29.35 GB, mem usage=61.63 GB.
[2026-09-29 20:56:51 TP2 EP2] Load weight end. elapsed=152.18 s, type=KimiK3ForConditionalGeneration, quant=compressed-tensors, avail mem=29.35 GB, mem usage=61.63 GB.
[2026-09-29 21:02:51 TP4 EP4] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 21:02:51 TP4 EP4] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 21:02:51 TP1 EP1] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 21:02:51 TP1 EP1] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 21:02:51 TP3 EP3] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 21:02:51 TP3 EP3] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 21:02:51 TP5 EP5] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 21:02:51 TP5 EP5] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 21:02:51 TP0 EP0] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 21:02:51 TP0 EP0] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 21:02:51 TP2 EP2] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 21:02:51 TP2 EP2] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 21:02:51 TP7 EP7] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 21:02:51 TP7 EP7] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
[2026-09-29 21:02:51 TP6 EP6] Reloaded tiktoken model from /mnt/share/recipes/kimi/kimi_k3_27/tiktoken.model
[2026-09-29 21:02:51 TP6 EP6] #words: 163840 - BOS ID: 163584 - EOS ID: 163585
/sgl-workspace/sglang/python/sglang/srt/utils/common.py:2553: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /pytorch/torch/csrc/utils/tensor_numpy.cpp:213.)
  tensor_data = torch.ByteTensor(
[2026-09-29 21:02:52 TP4 EP4] Memory baseline taken. mem usage=0.00 GB
[2026-09-29 21:02:52 TP7 EP7] Memory baseline taken. mem usage=0.00 GB
[2026-09-29 21:02:52 TP3 EP3] Memory baseline taken. mem usage=0.00 GB
[2026-09-29 21:02:52 TP5 EP5] Memory baseline taken. mem usage=0.00 GB
[2026-09-29 21:02:52 TP1 EP1] Memory baseline taken. mem usage=0.00 GB
[2026-09-29 21:02:52 TP4 EP4] Load weight begin. avail mem=29.35 GB
[2026-09-29 21:02:52 TP7 EP7] Load weight begin. avail mem=29.35 GB
[2026-09-29 21:02:52 TP3 EP3] Load weight begin. avail mem=29.35 GB
[2026-09-29 21:02:52 TP5 EP5] Load weight begin. avail mem=29.35 GB
[2026-09-29 21:02:52 TP1 EP1] Load weight begin. avail mem=29.35 GB
[2026-09-29 21:02:52 TP0 EP0] Memory baseline taken. mem usage=0.00 GB
[2026-09-29 21:02:52 TP6 EP6] Memory baseline taken. mem usage=0.00 GB
[2026-09-29 21:02:52 TP2 EP2] Memory baseline taken. mem usage=0.00 GB
[2026-09-29 21:02:52 TP0 EP0] Load weight begin. avail mem=29.08 GB
[2026-09-29 21:02:52 TP6 EP6] Load weight begin. avail mem=29.35 GB
[2026-09-29 21:02:52 TP2 EP2] Load weight begin. avail mem=29.35 GB
[2026-09-29 21:02:52 TP4 EP4] get env SGLANG_RAGGED_VERIFY_MODE = static
[2026-09-29 21:02:52 TP7 EP7] get env SGLANG_RAGGED_VERIFY_MODE = static
[2026-09-29 21:02:52 TP3 EP3] get env SGLANG_RAGGED_VERIFY_MODE = static
[2026-09-29 21:02:52 TP1 EP1] get env SGLANG_RAGGED_VERIFY_MODE = static
[2026-09-29 21:02:52 TP0 EP0] get env SGLANG_RAGGED_VERIFY_MODE = static
Multi-thread loading shards:   0% Completed | 0/1 [00:00<?, ?it/s][2026-09-29 21:02:52 TP5 EP5] get env SGLANG_RAGGED_VERIFY_MODE = static
[2026-09-29 21:02:52 TP2 EP2] get env SGLANG_RAGGED_VERIFY_MODE = static
Multi-thread loading shards: 100% Completed | 1/1 [00:00<00:00, 908.84it/s]
[2026-09-29 21:02:52 TP6 EP6] get env SGLANG_RAGGED_VERIFY_MODE = static
[2026-09-29 21:02:53 TP7 EP7] Load weight end. elapsed=0.91 s, type=DSparkDraftModel, avail mem=28.51 GB, mem usage=0.84 GB.
[2026-09-29 21:02:53 TP6 EP6] Load weight end. elapsed=0.97 s, type=DSparkDraftModel, avail mem=28.51 GB, mem usage=0.84 GB.
[2026-09-29 21:02:53 TP3 EP3] Load weight end. elapsed=1.05 s, type=DSparkDraftModel, avail mem=28.51 GB, mem usage=0.84 GB.
[2026-09-29 21:02:53 TP5 EP5] Load weight end. elapsed=1.05 s, type=DSparkDraftModel, avail mem=28.51 GB, mem usage=0.84 GB.
[2026-09-29 21:02:53 TP4 EP4] Load weight end. elapsed=1.05 s, type=DSparkDraftModel, avail mem=28.51 GB, mem usage=0.84 GB.
[2026-09-29 21:02:53 TP2 EP2] Load weight end. elapsed=1.04 s, type=DSparkDraftModel, avail mem=28.51 GB, mem usage=0.84 GB.
[2026-09-29 21:02:53 TP1 EP1] Load weight end. elapsed=1.07 s, type=DSparkDraftModel, avail mem=28.51 GB, mem usage=0.84 GB.
[2026-09-29 21:02:53 TP0 EP0] Load weight end. elapsed=1.07 s, type=DSparkDraftModel, avail mem=28.24 GB, mem usage=0.84 GB.
[2026-09-29 21:03:01 TP4 EP4] GLM DSpark QuaRot runtime: requested=False enabled=False q_path=None draft_local_embedding=False draft_local_lm_head=False
[2026-09-29 21:03:01 TP3 EP3] GLM DSpark QuaRot runtime: requested=False enabled=False q_path=None draft_local_embedding=False draft_local_lm_head=False
[2026-09-29 21:03:01 TP5 EP5] GLM DSpark QuaRot runtime: requested=False enabled=False q_path=None draft_local_embedding=False draft_local_lm_head=False
[2026-09-29 21:03:01 TP2 EP2] GLM DSpark QuaRot runtime: requested=False enabled=False q_path=None draft_local_embedding=False draft_local_lm_head=False
[2026-09-29 21:03:01 TP7 EP7] GLM DSpark QuaRot runtime: requested=False enabled=False q_path=None draft_local_embedding=False draft_local_lm_head=False
[2026-09-29 21:03:01 TP1 EP1] GLM DSpark QuaRot runtime: requested=False enabled=False q_path=None draft_local_embedding=False draft_local_lm_head=False
[2026-09-29 21:03:01 TP6 EP6] GLM DSpark QuaRot runtime: requested=False enabled=False q_path=None draft_local_embedding=False draft_local_lm_head=False
[2026-09-29 21:03:01 TP0 EP0] GLM DSpark QuaRot runtime: requested=False enabled=False q_path=None draft_local_embedding=False draft_local_lm_head=False
[2026-09-29 21:03:01 TP0 EP0] Initialized DSpark draft runner. attention_backend=ascend, model=DSparkDraftModel, gamma=7, verify_num_draft_tokens=8, query_token_num=7, sample_from_anchor=True, mask_token_id=163824, markov_head=VanillaMarkov
[2026-09-29 21:03:02 TP0 EP0] Reserving 0.10 GB of the KV budget for post-sizing multimodal allocations (feature-transport pools + embedding cache).
[2026-09-29 21:03:02 TP7 EP7] Reserving 0.10 GB of the KV budget for post-sizing multimodal allocations (feature-transport pools + embedding cache).
[2026-09-29 21:03:02 TP5 EP5] Reserving 0.10 GB of the KV budget for post-sizing multimodal allocations (feature-transport pools + embedding cache).
[2026-09-29 21:03:02 TP6 EP6] Reserving 0.10 GB of the KV budget for post-sizing multimodal allocations (feature-transport pools + embedding cache).
[2026-09-29 21:03:02 TP4 EP4] Reserving 0.10 GB of the KV budget for post-sizing multimodal allocations (feature-transport pools + embedding cache).
[2026-09-29 21:03:02 TP3 EP3] Reserving 0.10 GB of the KV budget for post-sizing multimodal allocations (feature-transport pools + embedding cache).
[2026-09-29 21:03:02 TP2 EP2] Reserving 0.10 GB of the KV budget for post-sizing multimodal allocations (feature-transport pools + embedding cache).
[2026-09-29 21:03:02 TP1 EP1] Reserving 0.10 GB of the KV budget for post-sizing multimodal allocations (feature-transport pools + embedding cache).
[2026-09-29 21:03:02 TP4 EP4] Mamba Cache is allocated. max_mamba_cache_size: 32, conv_state size: 0.05GB, ssm_state size: 0.42GB intermediate_ssm_state_cache size: 3.34GB intermediate_conv_window_cache size: 0.12GB 
[2026-09-29 21:03:02 TP5 EP5] Mamba Cache is allocated. max_mamba_cache_size: 32, conv_state size: 0.05GB, ssm_state size: 0.42GB intermediate_ssm_state_cache size: 3.34GB intermediate_conv_window_cache size: 0.12GB 
[2026-09-29 21:03:02 TP1 EP1] Mamba Cache is allocated. max_mamba_cache_size: 32, conv_state size: 0.05GB, ssm_state size: 0.42GB intermediate_ssm_state_cache size: 3.34GB intermediate_conv_window_cache size: 0.12GB 
[2026-09-29 21:03:02 TP6 EP6] Mamba Cache is allocated. max_mamba_cache_size: 32, conv_state size: 0.05GB, ssm_state size: 0.42GB intermediate_ssm_state_cache size: 3.34GB intermediate_conv_window_cache size: 0.12GB 
[2026-09-29 21:03:02 TP3 EP3] Mamba Cache is allocated. max_mamba_cache_size: 32, conv_state size: 0.05GB, ssm_state size: 0.42GB intermediate_ssm_state_cache size: 3.34GB intermediate_conv_window_cache size: 0.12GB 
[2026-09-29 21:03:02 TP2 EP2] Mamba Cache is allocated. max_mamba_cache_size: 32, conv_state size: 0.05GB, ssm_state size: 0.42GB intermediate_ssm_state_cache size: 3.34GB intermediate_conv_window_cache size: 0.12GB 
[2026-09-29 21:03:02 TP0 EP0] Mamba Cache is allocated. max_mamba_cache_size: 32, conv_state size: 0.05GB, ssm_state size: 0.42GB intermediate_ssm_state_cache size: 3.34GB intermediate_conv_window_cache size: 0.12GB 
[2026-09-29 21:03:02 TP7 EP7] Mamba Cache is allocated. max_mamba_cache_size: 32, conv_state size: 0.05GB, ssm_state size: 0.42GB intermediate_ssm_state_cache size: 3.34GB intermediate_conv_window_cache size: 0.12GB 
[2026-09-29 21:03:02 TP5 EP5] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 516992, KV size: 13.32 GB
[2026-09-29 21:03:02 TP5 EP5] Memory pool end. avail mem=11.09 GB
[2026-09-29 21:03:02 TP2 EP2] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 516992, KV size: 13.32 GB
[2026-09-29 21:03:02 TP2 EP2] Memory pool end. avail mem=11.09 GB
[2026-09-29 21:03:02 TP1 EP1] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 516992, KV size: 13.32 GB
[2026-09-29 21:03:02 TP1 EP1] Memory pool end. avail mem=11.09 GB
[2026-09-29 21:03:02 TP0 EP0] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 516992, KV size: 13.32 GB
[2026-09-29 21:03:02 TP5 EP5] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 516992, K size: 0.31 GB, V size: 0.31 GB
[2026-09-29 21:03:02 TP2 EP2] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 516992, K size: 0.31 GB, V size: 0.31 GB
[2026-09-29 21:03:02 TP0 EP0] Memory pool end. avail mem=10.81 GB
[2026-09-29 21:03:02 TP5 EP5] Memory pool end. avail mem=10.47 GB
[2026-09-29 21:03:02 TP2 EP2] Memory pool end. avail mem=10.46 GB
[2026-09-29 21:03:02 TP3 EP3] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 516992, KV size: 13.32 GB
[2026-09-29 21:03:02 TP3 EP3] Memory pool end. avail mem=11.09 GB
[2026-09-29 21:03:02 TP1 EP1] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 516992, K size: 0.31 GB, V size: 0.31 GB
[2026-09-29 21:03:02 TP1 EP1] Memory pool end. avail mem=10.46 GB
[2026-09-29 21:03:02 TP4 EP4] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 516992, KV size: 13.32 GB
[2026-09-29 21:03:02 TP4 EP4] Memory pool end. avail mem=11.09 GB
[2026-09-29 21:03:02 TP3 EP3] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 516992, K size: 0.31 GB, V size: 0.31 GB
[2026-09-29 21:03:02 TP3 EP3] Memory pool end. avail mem=10.46 GB
[2026-09-29 21:03:02 TP6 EP6] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 516992, KV size: 13.32 GB
[2026-09-29 21:03:02 TP5 EP5] get env SGLANG_NPU_USE_FIAS_V2_BSND = True
[2026-09-29 21:03:02 TP2 EP2] get env SGLANG_NPU_USE_FIAS_V2_BSND = True
[2026-09-29 21:03:02 TP3 EP3] get env SGLANG_NPU_USE_FIAS_V2_BSND = True
[2026-09-29 21:03:02 TP6 EP6] Memory pool end. avail mem=11.09 GB
[2026-09-29 21:03:02 TP7 EP7] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 516992, KV size: 13.32 GB
[2026-09-29 21:03:02 TP7 EP7] Memory pool end. avail mem=11.09 GB
[2026-09-29 21:03:02 TP0 EP0] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 516992, K size: 0.31 GB, V size: 0.31 GB
[2026-09-29 21:03:02 TP1 EP1] get env SGLANG_NPU_USE_FIAS_V2_BSND = True
[2026-09-29 21:03:02 TP0 EP0] Memory pool end. avail mem=10.19 GB
[2026-09-29 21:03:02 TP4 EP4] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 516992, K size: 0.31 GB, V size: 0.31 GB
[2026-09-29 21:03:02 TP4 EP4] Memory pool end. avail mem=10.47 GB
[2026-09-29 21:03:02 TP6 EP6] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 516992, K size: 0.31 GB, V size: 0.31 GB
[2026-09-29 21:03:02 TP6 EP6] Memory pool end. avail mem=10.46 GB
[2026-09-29 21:03:02 TP0 EP0] get env SGLANG_NPU_USE_FIAS_V2_BSND = True
[2026-09-29 21:03:02 TP7 EP7] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 516992, K size: 0.31 GB, V size: 0.31 GB
[2026-09-29 21:03:02 TP7 EP7] Memory pool end. avail mem=10.47 GB
[2026-09-29 21:03:02 TP4 EP4] get env SGLANG_NPU_USE_FIAS_V2_BSND = True
[2026-09-29 21:03:02 TP6 EP6] get env SGLANG_NPU_USE_FIAS_V2_BSND = True
[2026-09-29 21:03:02 TP7 EP7] get env SGLANG_NPU_USE_FIAS_V2_BSND = True
[2026-09-29 21:03:02 TP0 EP0] Linear attention kernel backend: decode=triton, prefill=triton, verify=triton
[2026-09-29 21:03:02 TP5 EP5] Overriding draft attention backend to ascend.
[2026-09-29 21:03:02 TP3 EP3] Overriding draft attention backend to ascend.
[2026-09-29 21:03:02 TP0 EP0] KDA kernel dispatcher: decode=TritonKDAKernel, verify=TritonKDAKernel, extend=TritonKDAKernel packed_decode=False
[2026-09-29 21:03:02 TP7 EP7] Overriding draft attention backend to ascend.
[2026-09-29 21:03:02 TP0 EP0] Overriding draft attention backend to ascend.
[2026-09-29 21:03:02 TP1 EP1] Overriding draft attention backend to ascend.
[2026-09-29 21:03:02 TP6 EP6] Overriding draft attention backend to ascend.
[2026-09-29 21:03:02 TP5 EP5] Disable prefill CUDA graph because cuda_graph_config resolved prefill.backend='disabled' (e.g. via --cuda-graph-backend-prefill=disabled or auto-disable rules).
[2026-09-29 21:03:02 TP3 EP3] Disable prefill CUDA graph because cuda_graph_config resolved prefill.backend='disabled' (e.g. via --cuda-graph-backend-prefill=disabled or auto-disable rules).
[2026-09-29 21:03:02 TP7 EP7] Disable prefill CUDA graph because cuda_graph_config resolved prefill.backend='disabled' (e.g. via --cuda-graph-backend-prefill=disabled or auto-disable rules).
[2026-09-29 21:03:02 TP0 EP0] Disable prefill CUDA graph because cuda_graph_config resolved prefill.backend='disabled' (e.g. via --cuda-graph-backend-prefill=disabled or auto-disable rules).
[2026-09-29 21:03:02 TP1 EP1] Disable prefill CUDA graph because cuda_graph_config resolved prefill.backend='disabled' (e.g. via --cuda-graph-backend-prefill=disabled or auto-disable rules).
[2026-09-29 21:03:02 TP5 EP5] Capture target verify NPU graph begin. backend=full, num_tokens_per_req=8, bs=[32], avail mem=10.46 GB
[2026-09-29 21:03:02 TP3 EP3] Capture target verify NPU graph begin. backend=full, num_tokens_per_req=8, bs=[32], avail mem=10.46 GB
[2026-09-29 21:03:02 TP6 EP6] Disable prefill CUDA graph because cuda_graph_config resolved prefill.backend='disabled' (e.g. via --cuda-graph-backend-prefill=disabled or auto-disable rules).
[2026-09-29 21:03:02 TP7 EP7] Capture target verify NPU graph begin. backend=full, num_tokens_per_req=8, bs=[32], avail mem=10.46 GB
[2026-09-29 21:03:02 TP2 EP2] Overriding draft attention backend to ascend.
[2026-09-29 21:03:02 TP0 EP0] Capture target verify NPU graph begin. backend=full, num_tokens_per_req=8, bs=[32], avail mem=10.19 GB
[2026-09-29 21:03:02 TP1 EP1] Capture target verify NPU graph begin. backend=full, num_tokens_per_req=8, bs=[32], avail mem=10.46 GB
[2026-09-29 21:03:02 TP6 EP6] Capture target verify NPU graph begin. backend=full, num_tokens_per_req=8, bs=[32], avail mem=10.46 GB
[2026-09-29 21:03:02 TP2 EP2] Disable prefill CUDA graph because cuda_graph_config resolved prefill.backend='disabled' (e.g. via --cuda-graph-backend-prefill=disabled or auto-disable rules).
[2026-09-29 21:03:02 TP2 EP2] Capture target verify NPU graph begin. backend=full, num_tokens_per_req=8, bs=[32], avail mem=10.46 GB
[2026-09-29 21:03:02 TP4 EP4] Overriding draft attention backend to ascend.
[2026-09-29 21:03:02 TP4 EP4] Disable prefill CUDA graph because cuda_graph_config resolved prefill.backend='disabled' (e.g. via --cuda-graph-backend-prefill=disabled or auto-disable rules).
[2026-09-29 21:03:02 TP4 EP4] Capture target verify NPU graph begin. backend=full, num_tokens_per_req=8, bs=[32], avail mem=10.47 GB
Capturing batches (bs=32 avail_mem=10.01 GB):   0%|          | 0/1 [00:01<?, ?it/s]
[2026-09-29 21:03:05 TP7 EP7] Scheduler hit an exception: Traceback (most recent call last):
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py", line 483, in __init__
    self.capture()
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py", line 1064, in capture
    self._capture_one_stream()
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py", line 1124, in _capture_one_stream
    self.capture_one_shape(
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py", line 1247, in capture_one_shape
    self.backend.capture_one(
  File "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py", line 99, in capture_one
    forward_fn()
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py", line 1208, in run_once
    out = forward(
          ^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/models/kimi_k3.py", line 3883, in forward
    hidden_states = general_mm_embed_routine(
                    ^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/managers/mm_utils.py", line 783, in general_mm_embed_routine
    hidden_states = language_model(
                    ^^^^^^^^^^^^^^^
  File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/models/kimi_k3.py", line 3170, in forward
    hidden_states = self.model(
                    ^^^^^^^^^^^
  File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/models/kimi_k3.py", line 2984, in forward
    hidden_states, residual, sp_sharded = self.layers[i](
                                          ^^^^^^^^^^^^^^^
  File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1776, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.12.13/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/models/kimi_k3.py", line 2659, in forward
    return self._forward_attn_residual(
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/models/kimi_k3.py", line 2736, in _forward_attn_residual
    hidden_states, prefix_sum = attn_res.forward(
                                ^^^^^^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/layers/attn_residual.py", line 496, in forward
    self.write(hidden_states, rows)
  File "/sgl-workspace/sglang/python/sglang/srt/layers/attn_residual.py", line 474, in write
    bank[:, self.num_valid_blocks, :].copy_(prefix_sum)
RuntimeError: The Inner error is reported as above. The process exits for this inner error, and the current working operator name is HcclAllreduce.
Since the operator is called asynchronously, the stacktrace may be inaccurate. If you want to get the accurate stacktrace, please set the environment variable ASCEND_LAUNCH_BLOCKING=1.
Note: ASCEND_LAUNCH_BLOCKING=1 will force ops to run in synchronous mode, resulting in performance degradation. Please unset ASCEND_LAUNCH_BLOCKING in time after debugging.
[ERROR] 2026-09-29-21:03:05 (PID:7795, Device:7, RankID:-1) ERR00100 PTA call acl api failed.
```
