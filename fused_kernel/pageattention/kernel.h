#pragma once

// 布局见 bindings.cpp 顶部注释
void launch_paged_attention(float *out, const float *query,
                            const float *key_cache, const float *value_cache,
                            const int *block_tables, const int *seq_lens,
                            int num_seqs, int num_heads, int num_kv_heads, int head_size, int block_size,
                            int max_blocks_per_seq, int max_seq_len, float scale);
