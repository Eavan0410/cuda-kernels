#pragma once

constexpr int TOPK_NUM_VERSIONS = 3;

void launch_topk_select(const float* scores, int* indices, int rows, int cols, int k, int version);
