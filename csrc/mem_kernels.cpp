#include "mem_kernels.h"
#include "tiling/platform/platform_ascendc.h"
#include "utils.h"
#include <ATen/ATen.h>
#include <Python.h>
#include <pybind11/pybind11.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/npu/Module.h>
#include <cerrno>
#include <cstdlib>
#include <limits>

namespace py = pybind11;

namespace {

int64_t get_mla_load_aiv_limit() {
  static const int64_t limit = []() -> int64_t {
    const char *value = std::getenv("LMCACHE_ASCEND_MLA_LOAD_AIV_NUM");
    if (value == nullptr || *value == '\0') {
      return std::numeric_limits<int64_t>::max();
    }

    errno = 0;
    char *end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    TORCH_CHECK(errno != ERANGE && end != value && *end == '\0' && parsed > 0,
                "LMCACHE_ASCEND_MLA_LOAD_AIV_NUM must be a positive integer, "
                "got: ", value);
    return static_cast<int64_t>(parsed);
  }();
  return limit;
}

}  // namespace

/**
 * Quickly offload KV cache from vLLM paged memory to the offloading buffer
 * Processes all the layers at the same time
 *
 * Each layer in vLLM's KV buffer has a shape of
 * [2, PAGE_BUFFER_SIZE, num_heads*head_size]
 *
 * Each AIV Core processes the copy for a token
 *
 * Therefore:
 *  AIV Core - token
 *
 * The function does:
 * slot_id = slot_mapping[tokenId]
 * ptrs[mem_offset(kv, layer, tokenId, hiddenDims)] = key_value[mem_offset(kv,
 * layer, pages, pageSize, slot_id, hiddenDims)]
 *
 * Param:
 *  - direction: false  means LMCache to PagedBuffer, true  means PagedBuffer to
 * LMCache
 */
void multi_layer_kv_transfer(
    torch::Tensor &key_value,            // [kv, num_layer, num_tokens, hidden]
    const torch::Tensor &key_value_ptrs, // [num_layers]
    const torch::Tensor &slot_mapping,   // [num_tokens]
    const torch::Device &paged_memory_device, const int page_buffer_size,
    const bool direction, const bool use_mla, const int kvcache_format_raw,
    const int64_t k_hidden_dims, const int64_t v_hidden_dims,
    const int64_t dsa_hidden_dims) {
  uint8_t *key_value_ptr = get_kernel_ptr<uint8_t, torch::Tensor>(key_value);

  MultiLayerKVConfig config = prepare_multi_layer_kv_config(
      key_value, key_value_ptrs, slot_mapping, paged_memory_device,
      page_buffer_size, direction, use_mla, kvcache_format_raw, k_hidden_dims,
      v_hidden_dims, dsa_hidden_dims);

  // Calculate UB buffer parameters
  compute_multi_layer_ub_params(config, key_value, paged_memory_device,
                                key_value_ptrs);

  at_npu::native::OpCommand cmd;
  cmd.Name("multi_layer_kv_transfer_kernel_v2");
  cmd.SetCustomHandler([config, key_value_ptr]() -> int {
    auto slot_num = vllm_ascend::get_dtype_from_torch(config.slot_type);
    auto dtype_num = vllm_ascend::get_dtype_from_torch(config.scalar_type);

    kvcache_ops::multi_layer_kv_transfer_kernel_v2(
        dtype_num, slot_num, config.kvcache_format, config.aiv_num,
        config.stream, config.page_buffer_ptrs, key_value_ptr,
        config.slot_mapping_ptr, config.hidden_dims, config.kv_size,
        config.num_layers, config.page_buffer_size, config.num_tokens,
        config.singlePerLoopBuffer, config.maxTokensPerLoop, config.direction,
        config.k_hidden_dims, config.v_hidden_dims, config.dsa_hidden_dims);
    return 0;
  });
  cmd.Run();
  return;
};

void fused_multi_layer_kv_transfer(
    torch::Tensor &key_value,            // [kv, num_layer, num_tokens, hidden]
    torch::Tensor &staging_cache,        // staging buffer
    const torch::Tensor &key_value_ptrs, // [num_layers]
    const torch::Tensor &slot_mapping,   // [num_tokens]
    const torch::Device &paged_memory_device, const int page_buffer_size,
    const bool direction, // true: from_gpu, false: to_gpu
    const bool use_mla, const int kvcache_format_raw,
    const int64_t k_hidden_dims, const int64_t v_hidden_dims,
    const int64_t dsa_hidden_dims) {
  // get host cpu buffer pointer for aclrtMemcpyAsync
  uint8_t *key_value_ptr = static_cast<uint8_t *>(key_value.data_ptr());
  uint8_t *staging_cache_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(staging_cache);

  MultiLayerKVConfig config = prepare_multi_layer_kv_config(
      key_value, key_value_ptrs, slot_mapping, paged_memory_device,
      page_buffer_size, direction, use_mla, kvcache_format_raw, k_hidden_dims,
      v_hidden_dims, dsa_hidden_dims);

  compute_multi_layer_ub_params(config, key_value, paged_memory_device,
                                key_value_ptrs);

  // Calculate and verify the CPU buffer size
  // For MLA_KV and DSA_KV, K/V have different hidden_dims
  // Use staging_cache's actual size for verification
  size_t staging_cache_size =
      static_cast<size_t>(staging_cache.numel()) * staging_cache.element_size();

  size_t required_size = 0;
  switch (config.kvcache_format) {
  case kvcache_ops::KVCacheFormat::MLA_KV:
    required_size = static_cast<size_t>(config.num_layers) * config.num_tokens *
                    (config.k_hidden_dims + config.v_hidden_dims) *
                    key_value.element_size();
    break;
  case kvcache_ops::KVCacheFormat::DSA_KV:
    required_size =
        static_cast<size_t>(config.num_layers) * config.num_tokens *
        (config.k_hidden_dims + config.v_hidden_dims + config.dsa_hidden_dims) *
        key_value.element_size();
    break;
  default:
    required_size = static_cast<size_t>(config.kv_size) * config.num_layers *
                    config.num_tokens * config.hidden_dims *
                    key_value.element_size();
    break;
  }

  TORCH_CHECK(staging_cache_size >= required_size,
              "staging_cache size insufficient: need ", required_size,
              " bytes, got ", staging_cache_size);

  at_npu::native::OpCommand cmd;
  cmd.Name("fused_multi_layer_kv_transfer_kernel_v2");
  cmd.SetCustomHandler([config, staging_cache_ptr, key_value_ptr,
                        required_size]() -> int {
    auto slot_num = vllm_ascend::get_dtype_from_torch(config.slot_type);
    auto dtype_num = vllm_ascend::get_dtype_from_torch(config.scalar_type);

    aclError ret;
    // direction: false = to_gpu (H2D), true = from_gpu (D2H)
    bool isH2D = !config.direction;

    // Step 1: H2D memcpy (to_gpu) currently not used
    if (isH2D) {
      ret = aclrtMemcpyAsync(staging_cache_ptr, required_size, key_value_ptr,
                             required_size, ACL_MEMCPY_HOST_TO_DEVICE,
                             config.stream);
      TORCH_CHECK(ret == ACL_ERROR_NONE,
                  "H2D memcpy failed: cpu_buffer -> staging_cache, ret=", ret);
    }

    // Step 2: Kernel (Gather or Scatter)
    kvcache_ops::multi_layer_kv_transfer_kernel_v2(
        dtype_num, slot_num, config.kvcache_format, config.aiv_num,
        config.stream, config.page_buffer_ptrs, staging_cache_ptr,
        config.slot_mapping_ptr, config.hidden_dims, config.kv_size,
        config.num_layers, config.page_buffer_size, config.num_tokens,
        config.singlePerLoopBuffer, config.maxTokensPerLoop, config.direction,
        config.k_hidden_dims, config.v_hidden_dims, config.dsa_hidden_dims);

    // Step 3: D2H memcpy (from_gpu)
    if (!isH2D) {
      ret = aclrtMemcpyAsync(key_value_ptr, required_size, staging_cache_ptr,
                             required_size, ACL_MEMCPY_DEVICE_TO_HOST,
                             config.stream);
      TORCH_CHECK(ret == ACL_ERROR_NONE,
                  "D2H memcpy failed: staging_cache -> cpu_buffer, ret=", ret);
    }

    return 0;
  });
  cmd.Run();
  return;
}

void multi_layer_kv_transfer_310p(
    torch::Tensor &key_value,            // [kv, num_layer, num_tokens, hidden]
    const torch::Tensor &key_value_ptrs, // [num_layers]
    const torch::Tensor &slot_mapping,   // [num_tokens]
    const torch::Device &paged_memory_device, const int page_buffer_size,
    const bool direction, const bool use_mla, const int num_kv_head,
    const int head_size, const int blockSize, const int kvcache_format_raw) {
  uint8_t *key_value_ptr = get_kernel_ptr<uint8_t, torch::Tensor>(key_value);

  MultiLayerKVConfig config = prepare_multi_layer_kv_config(
      key_value, key_value_ptrs, slot_mapping, paged_memory_device,
      page_buffer_size, direction, use_mla, kvcache_format_raw);

  const c10::OptionalDeviceGuard device_guard(paged_memory_device);
  // we require the kv ptr list to be on the device too
  const c10::OptionalDeviceGuard kv_device_guard(device_of(key_value_ptrs));

  const aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

  at_npu::native::OpCommand cmd;
  cmd.Name("multi_layer_kv_transfer_kernel_310p");
  cmd.SetCustomHandler([config, stream, key_value_ptr, num_kv_head, head_size,
                        blockSize]() -> int {
    auto slot_num = vllm_ascend::get_dtype_from_torch(config.slot_type);
    auto dtype_num = vllm_ascend::get_dtype_from_torch(config.scalar_type);
    auto ascendcPlatform =
        platform_ascendc::PlatformAscendCManager::GetInstance(config.socName);
    uint32_t aiv_num = ascendcPlatform->GetCoreNumAiv();
    kvcache_ops::multi_layer_kv_transfer_kernel_310p(
        dtype_num, slot_num, config.kvcache_format, aiv_num, stream,
        config.page_buffer_ptrs, key_value_ptr, config.slot_mapping_ptr,
        config.hidden_dims, config.kv_size, config.num_layers,
        config.page_buffer_size, config.num_tokens, config.direction,
        num_kv_head, head_size, blockSize);
    return 0;
  });
  cmd.Run();
  return;
};

void multi_layer_kv_transfer_unilateral(
    torch::Tensor &key_value, const torch::Tensor &key_ptrs,
    const torch::Tensor &value_ptrs, const torch::Tensor &slot_mapping,
    const torch::Device &paged_memory_device, const int page_buffer_size,
    const bool direction) {
  // TODO:
  PyErr_SetString(PyExc_NotImplementedError, "Please contact LMCache Ascend.");
  throw py::error_already_set();
};

void single_layer_kv_transfer(
    torch::Tensor
        &lmc_key_value_cache, // [num_tokens, 2, num_heads*head_size]
                              // or [2, num_tokens, num_heads*head_size]
    std::vector<torch::Tensor> &vllm_kv_caches,
    // SEPARATE_KV: list[k_tensor, v_tensor]
    // k_tensor/v_tensor = [num_blocks, block_size, num_heads, head_size]
    // MERGED_KV:
    // vllm_two_major=true:  [2, num_blocks, block_size, num_heads, head_size]
    // vllm_two_major=false: [num_blocks, 2, block_size, num_heads, head_size]
    torch::Tensor &slot_mapping, // [num_tokens]
    const bool direction, // false: LMCache -> Paged, true: Paged -> LMCache
    const int kvcache_format_raw, // 1: MERGED_KV, 2: SEPARATE_KV
    const bool
        token_major, // true: [tokens, 2, hidden], false: [2, tokens, hidden]
    const bool vllm_two_major // true: [2, blocks, ...], false: [blocks, 2, ...]
                              // (only for MERGED_KV)
) {
  bool is_separate = validate_vllm_caches(vllm_kv_caches, kvcache_format_raw);

  const c10::OptionalDeviceGuard slot_device_guard(device_of(slot_mapping));

  SingleLayerKVConfig config = prepare_single_layer_kv_config(
      lmc_key_value_cache, vllm_kv_caches, slot_mapping, direction, token_major,
      vllm_two_major, is_separate);

  at_npu::native::OpCommand cmd;
  cmd.Name(is_separate ? "single_layer_kv_transfer_kernel_v2_separate"
                       : "single_layer_kv_transfer_kernel_v2");

  cmd.SetCustomHandler([config, is_separate]() -> int {
    if (!is_separate) {
      // Merged KV Kernel
      kvcache_ops::single_layer_kv_transfer_kernel_v2(
          config.ub_params.scalar_type_num, config.ub_params.slot_type_num,
          config.ub_params.aiv_num, config.ub_params.stream,
          config.ptrs.lmc_ptr, config.ptrs.vllm_k_ptr,
          config.ptrs.slot_mapping_ptr, config.strides.vllm_k_stride,
          config.strides.vllm_val_offset, config.strides.vllm_k_bytes,
          config.strides.lmc_token_stride, config.strides.lmc_val_offset,
          config.strides.lmc_bytes, config.ub_params.max_tokens_per_loop,
          config.dims.num_heads, config.dims.head_dims, config.dims.num_tokens,
          config.dims.block_size, config.direction, config.token_major);
    } else {
      // Separate KV Kernel
      kvcache_ops::single_layer_kv_transfer_kernel_v2_separate(
          config.ub_params.scalar_type_num, config.ub_params.slot_type_num,
          config.ub_params.aiv_num, config.ub_params.stream,
          config.ptrs.lmc_ptr, config.ptrs.vllm_k_ptr, config.ptrs.vllm_v_ptr,
          config.ptrs.slot_mapping_ptr, config.strides.vllm_k_stride,
          config.strides.vllm_v_stride, config.strides.vllm_k_bytes,
          config.strides.vllm_v_bytes, config.strides.lmc_token_stride,
          config.strides.lmc_val_offset, config.strides.lmc_bytes,
          config.ub_params.max_tokens_per_loop, config.dims.num_heads,
          config.dims.head_dims, config.dims.num_tokens, config.dims.block_size,
          config.direction, config.token_major);
    }
    return 0;
  });
  cmd.Run();
}

void batched_fused_single_layer_kv_transfer(
    std::vector<torch::Tensor>
        &lmc_tensors, // N CPU pinned memory tensors
                      // token_major=true:  [num_tokens, 2, num_heads*head_size]
                      // token_major=false: [2, num_tokens, num_heads*head_size]
    torch::Tensor &staging_cache, // NPU staging buffer
                                  // token_major=true:  [num_tokens, 2,
                                  // num_heads*head_size] token_major=false: [2,
                                  // num_tokens, num_heads*head_size]
    std::vector<torch::Tensor>    // separate format： list[k_tensor, v_tensor]
        &vllm_kv_caches, // k_tensor/v_tensor = [num_blocks，block_size,
                         // num_heads, head_size]
                         //  Mergeed format：
                         //  vllm_two_major=true:  [2, num_blocks, block_size,
                         //  num_heads, head_size] vllm_two_major=false:
                         //  [num_blocks, 2, block_size, num_heads, head_size]
    torch::Tensor &slot_mapping_full, // [num_tokens]
    std::vector<int64_t>
        &chunk_offsets,                // token offset in staging for each chunk
    std::vector<int64_t> &chunk_sizes, // token count for each chunk
    const bool direction, // false: CPU -> staging -> paged (to_gpu) true: paged
                          // -> staging -> CPU (from_gpu)
    const int kvcache_format_raw,
    const bool
        token_major, // true: [tokens, 2, hidden], false: [2, tokens, hidden]
    const bool vllm_two_major // true: [2, blocks, ...], false: [blocks, 2, ...]
) {

  bool is_separate = validate_vllm_caches(vllm_kv_caches, kvcache_format_raw);

  const c10::OptionalDeviceGuard slot_device_guard(
      device_of(slot_mapping_full));

  SingleLayerKVConfig config = prepare_single_layer_kv_config(
      staging_cache, vllm_kv_caches, slot_mapping_full, direction, token_major,
      vllm_two_major, is_separate);

  int64_t element_size = staging_cache.element_size();

  if (!is_separate) {
    auto launcher = [config](bool is_gather) {
      kvcache_ops::single_layer_kv_transfer_kernel_v2(
          config.ub_params.scalar_type_num, config.ub_params.slot_type_num,
          config.ub_params.aiv_num, config.ub_params.stream,
          config.ptrs.lmc_ptr, config.ptrs.vllm_k_ptr,
          config.ptrs.slot_mapping_ptr, config.strides.vllm_k_stride,
          config.strides.vllm_val_offset, config.strides.vllm_k_bytes,
          config.strides.lmc_token_stride, config.strides.lmc_val_offset,
          config.strides.lmc_bytes, config.ub_params.max_tokens_per_loop,
          config.dims.num_heads, config.dims.head_dims, config.dims.num_tokens,
          config.dims.block_size, is_gather, config.token_major);
    };
    run_batched_fused_transfer(config, lmc_tensors, chunk_offsets, chunk_sizes,
                               element_size, launcher);

  } else {
    auto launcher = [config](bool is_gather) {
      kvcache_ops::single_layer_kv_transfer_kernel_v2_separate(
          config.ub_params.scalar_type_num, config.ub_params.slot_type_num,
          config.ub_params.aiv_num, config.ub_params.stream,
          config.ptrs.lmc_ptr, config.ptrs.vllm_k_ptr, config.ptrs.vllm_v_ptr,
          config.ptrs.slot_mapping_ptr, config.strides.vllm_k_stride,
          config.strides.vllm_v_stride, config.strides.vllm_k_bytes,
          config.strides.vllm_v_bytes, config.strides.lmc_token_stride,
          config.strides.lmc_val_offset, config.strides.lmc_bytes,
          config.ub_params.max_tokens_per_loop, config.dims.num_heads,
          config.dims.head_dims, config.dims.num_tokens, config.dims.block_size,
          is_gather, config.token_major);
    };
    run_batched_fused_transfer(config, lmc_tensors, chunk_offsets, chunk_sizes,
                               element_size, launcher);
  }
}

void batched_fused_single_layer_mla_load(
    std::vector<torch::Tensor> &lmc_tensors, torch::Tensor &staging_cache,
    std::vector<torch::Tensor> &vllm_kv_caches,
    torch::Tensor &slot_mapping_full, std::vector<int64_t> &chunk_offsets,
    std::vector<int64_t> &chunk_sizes) {
  TORCH_CHECK(vllm_kv_caches.size() == 2,
              "MLA load expects separate compressed-K and RoPE caches");
  TORCH_CHECK(!lmc_tensors.empty(), "MLA load requires at least one chunk");
  TORCH_CHECK(lmc_tensors.size() == chunk_offsets.size() &&
                  lmc_tensors.size() == chunk_sizes.size(),
              "MLA chunk tensors, offsets and sizes must have equal lengths");
  TORCH_CHECK(staging_cache.is_contiguous(),
              "MLA staging cache must be contiguous");
  TORCH_CHECK(slot_mapping_full.is_contiguous(),
              "MLA slot mapping must be contiguous");

  torch::Tensor &key_cache = vllm_kv_caches[0];
  torch::Tensor &rope_cache = vllm_kv_caches[1];
  TORCH_CHECK(key_cache.is_contiguous() && rope_cache.is_contiguous(),
              "MLA paged caches must be contiguous");
  TORCH_CHECK(key_cache.scalar_type() == rope_cache.scalar_type() &&
                  key_cache.scalar_type() == staging_cache.scalar_type(),
              "MLA cache and staging dtypes must match");
  TORCH_CHECK(slot_mapping_full.scalar_type() == at::ScalarType::Int ||
                  slot_mapping_full.scalar_type() == at::ScalarType::Long,
              "MLA slot mapping must be int32 or int64");

  const int64_t num_tokens = slot_mapping_full.numel();
  const int64_t key_hidden_dims = key_cache.size(-1);
  const int64_t rope_hidden_dims = rope_cache.size(-1);
  const int64_t elements_per_token = key_hidden_dims + rope_hidden_dims;
  const int64_t chunk_size = chunk_sizes.front();
  TORCH_CHECK(num_tokens > 0 && chunk_size > 0,
              "MLA load requires non-empty tokens and chunks");
  TORCH_CHECK(key_hidden_dims > 0 && rope_hidden_dims > 0,
              "MLA hidden dimensions must be positive");
  TORCH_CHECK(staging_cache.numel() >= num_tokens * elements_per_token,
              "MLA staging cache is too small");

  int64_t expected_offset = 0;
  for (size_t i = 0; i < lmc_tensors.size(); ++i) {
    TORCH_CHECK(chunk_offsets[i] == expected_offset,
                "MLA chunks must describe a contiguous token sequence");
    if (i + 1 < lmc_tensors.size()) {
      TORCH_CHECK(chunk_sizes[i] == chunk_size,
                  "All MLA chunks except the last must have equal size");
    } else {
      TORCH_CHECK(chunk_sizes[i] > 0 && chunk_sizes[i] <= chunk_size,
                  "The final MLA chunk must be non-empty and no larger than "
                  "the standard chunk size");
    }
    TORCH_CHECK(lmc_tensors[i].device().is_cpu(),
                "MLA load chunks must reside on CPU");
    TORCH_CHECK(lmc_tensors[i].is_contiguous(),
                "MLA CPU chunk must be contiguous");
    TORCH_CHECK(lmc_tensors[i].scalar_type() == key_cache.scalar_type(),
                "MLA CPU chunk dtype must match paged cache dtype");
    TORCH_CHECK(lmc_tensors[i].numel() ==
                    chunk_sizes[i] * elements_per_token,
                "MLA CPU chunk has an unexpected number of elements");
    expected_offset += chunk_sizes[i];
  }
  TORCH_CHECK(expected_offset == num_tokens,
              "MLA chunk sizes must sum to the slot mapping length");

  const int64_t page_buffer_size = key_cache.numel() / key_hidden_dims;
  TORCH_CHECK(rope_cache.numel() / rope_hidden_dims == page_buffer_size,
              "MLA compressed-K and RoPE caches must have equal slot counts");

  const c10::OptionalDeviceGuard device_guard(device_of(key_cache));
  aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
  uint8_t *staging_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(staging_cache);
  uint8_t *key_ptr = get_kernel_ptr<uint8_t, torch::Tensor>(key_cache);
  uint8_t *rope_ptr = get_kernel_ptr<uint8_t, torch::Tensor>(rope_cache);
  uint8_t *slot_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(slot_mapping_full);
  std::vector<uint8_t *> host_ptrs;
  host_ptrs.reserve(lmc_tensors.size());
  for (auto &tensor : lmc_tensors) {
    host_ptrs.push_back(static_cast<uint8_t *>(tensor.data_ptr()));
  }

  const auto dtype_num =
      vllm_ascend::get_dtype_from_torch(key_cache.scalar_type());
  const auto slot_num =
      vllm_ascend::get_dtype_from_torch(slot_mapping_full.scalar_type());
  const char *soc_name = aclrtGetSocName();
  auto ascendc_platform =
      platform_ascendc::PlatformAscendCManager::GetInstance(soc_name);
  const int64_t available_aiv = ascendc_platform->GetCoreNumAiv();
  const int64_t aiv_limit = get_mla_load_aiv_limit();
  const uint32_t aiv_num = static_cast<uint32_t>(std::min<int64_t>(
      std::min<int64_t>(available_aiv, num_tokens), aiv_limit));
  const int64_t element_size = key_cache.element_size();
  const int64_t staging_elements = num_tokens * elements_per_token;

  at_npu::native::OpCommand cmd;
  cmd.Name("batched_fused_single_layer_mla_load");
  cmd.SetCustomHandler([
      dtype_num, slot_num, aiv_num, stream, staging_ptr, key_ptr, rope_ptr,
      slot_ptr, staging_elements, page_buffer_size, num_tokens, chunk_size,
      key_hidden_dims, rope_hidden_dims, element_size, host_ptrs, chunk_sizes
  ]() -> int {
    const int64_t elements_per_token = key_hidden_dims + rope_hidden_dims;
    size_t i = 0;
    while (i < host_ptrs.size()) {
      const size_t group_begin = i;
      int64_t copy_size = chunk_sizes[i] * elements_per_token * element_size;

      // First preserve the cheapest case: physically adjacent chunks can be
      // transferred as one ordinary contiguous DMA, including a short tail.
      while (i + 1 < host_ptrs.size() &&
             host_ptrs[i + 1] == host_ptrs[i] +
                                     chunk_sizes[i] * elements_per_token *
                                         element_size) {
        ++i;
        copy_size +=
            chunk_sizes[i] * elements_per_token * element_size;
      }
      const int64_t staging_offset = static_cast<int64_t>(group_begin) *
                                     chunk_size * elements_per_token *
                                     element_size;
      if (i > group_begin) {
        aclError ret = aclrtMemcpyAsync(
            staging_ptr + staging_offset, copy_size, host_ptrs[group_begin],
            copy_size, ACL_MEMCPY_HOST_TO_DEVICE, stream);
        TORCH_CHECK(ret == ACL_ERROR_NONE,
                    "MLA contiguous H2D failed for chunk group starting at ",
                    group_begin, ", ret=", ret);
        ++i;
        continue;
      }

      // LMCache layerwise storage allocates all layers of one chunk together.
      // Consequently, equal-sized chunks from one layer commonly form a
      // regular host stride. Gather that run directly into contiguous NPU
      // staging with one 2D DMA, avoiding both host packing and N small H2Ds.
      size_t run_end = group_begin + 1;
      size_t source_pitch = 0;
      if (run_end < host_ptrs.size() &&
          chunk_sizes[run_end] == chunk_sizes[group_begin]) {
        const uintptr_t first =
            reinterpret_cast<uintptr_t>(host_ptrs[group_begin]);
        const uintptr_t second = reinterpret_cast<uintptr_t>(host_ptrs[run_end]);
        if (second > first) {
          source_pitch = second - first;
        }
      }
      if (source_pitch >= static_cast<size_t>(copy_size)) {
        while (run_end < host_ptrs.size() &&
               chunk_sizes[run_end] == chunk_sizes[group_begin] &&
               reinterpret_cast<uintptr_t>(host_ptrs[run_end]) ==
                   reinterpret_cast<uintptr_t>(host_ptrs[group_begin]) +
                       (run_end - group_begin) * source_pitch) {
          ++run_end;
        }
      }

      const size_t run_height = run_end - group_begin;
      if (run_height >= 2) {
        aclError ret = aclrtMemcpy2dAsync(
            staging_ptr + staging_offset, copy_size, host_ptrs[group_begin],
            source_pitch, copy_size, run_height, ACL_MEMCPY_HOST_TO_DEVICE,
            stream);
        TORCH_CHECK(ret == ACL_ERROR_NONE,
                    "MLA strided 2D H2D failed for chunk run starting at ",
                    group_begin, ", height=", run_height, ", ret=", ret);
        i = run_end;
        continue;
      }

      aclError ret = aclrtMemcpyAsync(
          staging_ptr + staging_offset, copy_size, host_ptrs[group_begin],
          copy_size, ACL_MEMCPY_HOST_TO_DEVICE, stream);
      TORCH_CHECK(ret == ACL_ERROR_NONE,
                  "MLA chunk H2D failed at index ", group_begin,
                  ", ret=", ret);
      ++i;
    }

    kvcache_ops::single_layer_mla_load_kernel(
        dtype_num, slot_num, aiv_num, stream, staging_ptr, key_ptr, rope_ptr,
        slot_ptr, staging_elements, page_buffer_size,
        static_cast<int32_t>(num_tokens), static_cast<int32_t>(chunk_size),
        static_cast<int32_t>(key_hidden_dims),
        static_cast<int32_t>(rope_hidden_dims));
    return 0;
  });
  cmd.Run();
}

void batched_fused_single_layer_mla_store(
    std::vector<torch::Tensor> &lmc_tensors, torch::Tensor &staging_cache,
    std::vector<torch::Tensor> &vllm_kv_caches,
    torch::Tensor &slot_mapping_full, std::vector<int64_t> &chunk_offsets,
    std::vector<int64_t> &chunk_sizes) {
  TORCH_CHECK(vllm_kv_caches.size() == 2,
              "MLA store expects separate compressed-K and RoPE caches");
  TORCH_CHECK(!lmc_tensors.empty(), "MLA store requires at least one chunk");
  TORCH_CHECK(lmc_tensors.size() == chunk_offsets.size() &&
                  lmc_tensors.size() == chunk_sizes.size(),
              "MLA chunk tensors, offsets and sizes must have equal lengths");
  TORCH_CHECK(staging_cache.is_contiguous(),
              "MLA staging cache must be contiguous");
  TORCH_CHECK(slot_mapping_full.is_contiguous(),
              "MLA slot mapping must be contiguous");

  torch::Tensor &key_cache = vllm_kv_caches[0];
  torch::Tensor &rope_cache = vllm_kv_caches[1];
  TORCH_CHECK(key_cache.is_contiguous() && rope_cache.is_contiguous(),
              "MLA paged caches must be contiguous");
  TORCH_CHECK(key_cache.scalar_type() == rope_cache.scalar_type() &&
                  key_cache.scalar_type() == staging_cache.scalar_type(),
              "MLA cache and staging dtypes must match");
  TORCH_CHECK(slot_mapping_full.scalar_type() == at::ScalarType::Int ||
                  slot_mapping_full.scalar_type() == at::ScalarType::Long,
              "MLA slot mapping must be int32 or int64");

  const int64_t num_tokens = slot_mapping_full.numel();
  const int64_t key_hidden_dims = key_cache.size(-1);
  const int64_t rope_hidden_dims = rope_cache.size(-1);
  const int64_t elements_per_token = key_hidden_dims + rope_hidden_dims;
  const int64_t chunk_size = chunk_sizes.front();
  TORCH_CHECK(num_tokens > 0 && chunk_size > 0,
              "MLA store requires non-empty tokens and chunks");
  TORCH_CHECK(key_hidden_dims > 0 && rope_hidden_dims > 0,
              "MLA hidden dimensions must be positive");
  TORCH_CHECK(staging_cache.numel() >= num_tokens * elements_per_token,
              "MLA staging cache is too small");

  int64_t expected_offset = 0;
  for (size_t i = 0; i < lmc_tensors.size(); ++i) {
    TORCH_CHECK(chunk_offsets[i] == expected_offset,
                "MLA chunks must describe a contiguous token sequence");
    if (i + 1 < lmc_tensors.size()) {
      TORCH_CHECK(chunk_sizes[i] == chunk_size,
                  "All MLA chunks except the last must have equal size");
    } else {
      TORCH_CHECK(chunk_sizes[i] > 0 && chunk_sizes[i] <= chunk_size,
                  "The final MLA chunk must be non-empty and no larger than "
                  "the standard chunk size");
    }
    TORCH_CHECK(lmc_tensors[i].is_contiguous(),
                "MLA CPU chunk must be contiguous");
    TORCH_CHECK(lmc_tensors[i].scalar_type() == key_cache.scalar_type(),
                "MLA CPU chunk dtype must match paged cache dtype");
    TORCH_CHECK(lmc_tensors[i].numel() ==
                    chunk_sizes[i] * elements_per_token,
                "MLA CPU chunk has an unexpected number of elements");
    expected_offset += chunk_sizes[i];
  }
  TORCH_CHECK(expected_offset == num_tokens,
              "MLA chunk sizes must sum to the slot mapping length");

  const int64_t page_buffer_size =
      key_cache.numel() / key_hidden_dims;
  TORCH_CHECK(rope_cache.numel() / rope_hidden_dims == page_buffer_size,
              "MLA compressed-K and RoPE caches must have equal slot counts");

  const c10::OptionalDeviceGuard device_guard(device_of(key_cache));
  aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
  uint8_t *staging_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(staging_cache);
  uint8_t *key_ptr = get_kernel_ptr<uint8_t, torch::Tensor>(key_cache);
  uint8_t *rope_ptr = get_kernel_ptr<uint8_t, torch::Tensor>(rope_cache);
  uint8_t *slot_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(slot_mapping_full);
  std::vector<uint8_t *> host_ptrs;
  host_ptrs.reserve(lmc_tensors.size());
  for (auto &tensor : lmc_tensors) {
    host_ptrs.push_back(static_cast<uint8_t *>(tensor.data_ptr()));
  }

  const auto dtype_num =
      vllm_ascend::get_dtype_from_torch(key_cache.scalar_type());
  const auto slot_num =
      vllm_ascend::get_dtype_from_torch(slot_mapping_full.scalar_type());
  const uint32_t aiv_num =
      static_cast<uint32_t>(std::min<int64_t>(4, num_tokens));
  const int64_t element_size = key_cache.element_size();
  const int64_t staging_elements = num_tokens * elements_per_token;

  at_npu::native::OpCommand cmd;
  cmd.Name("batched_fused_single_layer_mla_store");
  cmd.SetCustomHandler([
      dtype_num, slot_num, aiv_num, stream, staging_ptr, key_ptr, rope_ptr,
      slot_ptr, staging_elements, page_buffer_size, num_tokens, chunk_size,
      key_hidden_dims, rope_hidden_dims, element_size, host_ptrs, chunk_sizes
  ]() -> int {
    kvcache_ops::single_layer_mla_store_kernel(
        dtype_num, slot_num, aiv_num, stream, staging_ptr, key_ptr, rope_ptr,
        slot_ptr, staging_elements, page_buffer_size,
        static_cast<int32_t>(num_tokens), static_cast<int32_t>(chunk_size),
        static_cast<int32_t>(key_hidden_dims),
        static_cast<int32_t>(rope_hidden_dims));

    const int64_t elements_per_token = key_hidden_dims + rope_hidden_dims;
    size_t i = 0;
    while (i < host_ptrs.size()) {
      const size_t group_begin = i;
      int64_t copy_size = chunk_sizes[i] * elements_per_token * element_size;

      // Preserve the cheapest case first: adjacent host chunks need one
      // ordinary contiguous D2H, including a short final chunk.
      while (i + 1 < host_ptrs.size() &&
             host_ptrs[i + 1] == host_ptrs[i] +
                                     chunk_sizes[i] * elements_per_token *
                                         element_size) {
        ++i;
        copy_size +=
            chunk_sizes[i] * elements_per_token * element_size;
      }
      const int64_t staging_offset =
          static_cast<int64_t>(group_begin) * chunk_size *
          elements_per_token * element_size;
      if (i > group_begin) {
        aclError ret = aclrtMemcpyAsync(
            host_ptrs[group_begin], copy_size, staging_ptr + staging_offset,
            copy_size, ACL_MEMCPY_DEVICE_TO_HOST, stream);
        TORCH_CHECK(ret == ACL_ERROR_NONE,
                    "MLA contiguous D2H failed for chunk group starting at ",
                    group_begin, ", ret=", ret);
        ++i;
        continue;
      }

      // Layerwise storage allocates all layers of a chunk together, making
      // same-layer output chunks a regular host stride. Scatter contiguous
      // staging directly into that layout with one 2D DMA.
      size_t run_end = group_begin + 1;
      size_t destination_pitch = 0;
      if (run_end < host_ptrs.size() &&
          chunk_sizes[run_end] == chunk_sizes[group_begin]) {
        const uintptr_t first =
            reinterpret_cast<uintptr_t>(host_ptrs[group_begin]);
        const uintptr_t second = reinterpret_cast<uintptr_t>(host_ptrs[run_end]);
        if (second > first) {
          destination_pitch = second - first;
        }
      }
      if (destination_pitch >= static_cast<size_t>(copy_size)) {
        while (run_end < host_ptrs.size() &&
               chunk_sizes[run_end] == chunk_sizes[group_begin] &&
               reinterpret_cast<uintptr_t>(host_ptrs[run_end]) ==
                   reinterpret_cast<uintptr_t>(host_ptrs[group_begin]) +
                       (run_end - group_begin) * destination_pitch) {
          ++run_end;
        }
      }

      const size_t run_height = run_end - group_begin;
      if (run_height >= 2) {
        aclError ret = aclrtMemcpy2dAsync(
            host_ptrs[group_begin], destination_pitch,
            staging_ptr + staging_offset, copy_size, copy_size, run_height,
            ACL_MEMCPY_DEVICE_TO_HOST, stream);
        TORCH_CHECK(ret == ACL_ERROR_NONE,
                    "MLA strided 2D D2H failed for chunk run starting at ",
                    group_begin, ", height=", run_height, ", ret=", ret);
        i = run_end;
        continue;
      }

      aclError ret = aclrtMemcpyAsync(
          host_ptrs[group_begin], copy_size, staging_ptr + staging_offset,
          copy_size, ACL_MEMCPY_DEVICE_TO_HOST, stream);
      TORCH_CHECK(ret == ACL_ERROR_NONE,
                  "MLA chunk-major D2H failed for chunk group starting at ",
                  group_begin, ", ret=", ret);
      ++i;
    }
    return 0;
  });
  cmd.Run();
}

void load_and_reshape_flash(
    torch::Tensor &key_value, // [2, num_layer, num_tokens, num_heads*head_size]
                              // must be one gpu / pinned cpu
    torch::Tensor &key_cache, // [num_blocks, block_size, num_heads, head_size]
    torch::Tensor
        &value_cache, // [num_blocks, block_size, num_heads, head_size]
    torch::Tensor &slot_mapping, // [num_tokens],
    const int layer_idx) {

  uint8_t *key_value_ptr = get_kernel_ptr<uint8_t, torch::Tensor>(key_value);
  uint8_t *key_cache_ptr = get_kernel_ptr<uint8_t, torch::Tensor>(key_cache);
  uint8_t *value_cache_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(value_cache);

  uint8_t *slot_mapping_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(slot_mapping);

  int num_tokens = slot_mapping.size(0);
  int num_layers = key_value.size(1);
  int block_size = key_cache.size(1);
  int num_blocks = key_cache.size(0);
  int hidden_dims = key_value.size(-1);
  const c10::OptionalDeviceGuard device_guard(device_of(key_cache));
  const aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

  at::ScalarType scalar_type = key_value.scalar_type();
  at::ScalarType slot_type = slot_mapping.scalar_type();
  const char *socName = aclrtGetSocName();

  at_npu::native::OpCommand cmd;
  cmd.Name("load_and_reshape_flash_kernel");
  cmd.SetCustomHandler([scalar_type, slot_type, socName, stream, key_value_ptr,
                        key_cache_ptr, value_cache_ptr, slot_mapping_ptr,
                        hidden_dims, num_blocks, block_size, num_tokens,
                        num_layers, layer_idx]() -> int {
    auto slot_num = vllm_ascend::get_dtype_from_torch(slot_type);
    auto dtype_num = vllm_ascend::get_dtype_from_torch(scalar_type);
    auto ascendcPlatform =
        platform_ascendc::PlatformAscendCManager::GetInstance(socName);
    uint32_t aiv_num = ascendcPlatform->GetCoreNumAiv();
    kvcache_ops::load_and_reshape_flash_kernel(
        dtype_num, slot_num, aiv_num, stream, key_value_ptr, key_cache_ptr,
        value_cache_ptr, slot_mapping_ptr, hidden_dims, num_blocks, block_size,
        num_tokens, num_layers, layer_idx, true);
    return 0;
  });
  cmd.Run();
  return;
};

void reshape_and_cache_back_flash(
    torch::Tensor &key_value, // [2, num_layer, num_tokens, num_heads*head_size]
                              // must be one gpu / pinned cpu
    torch::Tensor &key_cache, // [num_blocks, block_size, num_heads, head_size]
    torch::Tensor
        &value_cache, // [num_blocks, block_size, num_heads, head_size]
    torch::Tensor &slot_mapping, // [num_tokens],
    const int layer_idx) {

  uint8_t *key_value_ptr = get_kernel_ptr<uint8_t, torch::Tensor>(key_value);
  uint8_t *key_cache_ptr = get_kernel_ptr<uint8_t, torch::Tensor>(key_cache);
  uint8_t *value_cache_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(value_cache);

  uint8_t *slot_mapping_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(slot_mapping);

  int num_tokens = slot_mapping.size(0);
  int num_layers = key_value.size(1);
  int block_size = key_cache.size(1);
  int num_blocks = key_cache.size(0);
  int hidden_dims = key_value.size(-1);
  const c10::OptionalDeviceGuard device_guard(device_of(key_cache));
  const aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

  at::ScalarType scalar_type = key_value.scalar_type();
  at::ScalarType slot_type = slot_mapping.scalar_type();

  const char *socName = aclrtGetSocName();

  at_npu::native::OpCommand cmd;
  cmd.Name("reshape_and_cache_back_flash");
  cmd.SetCustomHandler([scalar_type, slot_type, socName, stream, key_value_ptr,
                        key_cache_ptr, value_cache_ptr, slot_mapping_ptr,
                        hidden_dims, num_blocks, block_size, num_tokens,
                        num_layers, layer_idx]() -> int {
    auto slot_num = vllm_ascend::get_dtype_from_torch(slot_type);
    auto dtype_num = vllm_ascend::get_dtype_from_torch(scalar_type);
    auto ascendcPlatform =
        platform_ascendc::PlatformAscendCManager::GetInstance(socName);
    uint32_t aiv_num = ascendcPlatform->GetCoreNumAiv();
    kvcache_ops::load_and_reshape_flash_kernel(
        dtype_num, slot_num, aiv_num, stream, key_value_ptr, key_cache_ptr,
        value_cache_ptr, slot_mapping_ptr, hidden_dims, num_blocks, block_size,
        num_tokens, num_layers, layer_idx, false);
    return 0;
  });
  cmd.Run();
  return;
};
