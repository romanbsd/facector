#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct TensorImage {
    std::vector<float> chw;
    int width = 0;
    int height = 0;
};

TensorImage decode_and_preprocess_jpeg(const std::string& jpeg_bytes, int target_width, int target_height);
