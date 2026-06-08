#pragma once

#include <cstdint>
#include <array>
#include <string>
#include <vector>

struct RgbImage {
    std::vector<std::uint8_t> pixels;
    int width = 0;
    int height = 0;
};

struct TensorImage {
    std::vector<float> chw;
    int width = 0;
    int height = 0;
};

using Landmark5 = std::array<std::array<float, 2>, 5>;

RgbImage decode_jpeg_rgb(const std::string& jpeg_bytes);
RgbImage resize_letterbox_rgb(const RgbImage& image, int target_width, int target_height, float* scale);
RgbImage align_face_arcface(const RgbImage& image, const Landmark5& landmarks, int target_width, int target_height);
TensorImage preprocess_rgb_nchw(const RgbImage& image, int target_width, int target_height, float mean, float stddev);
TensorImage decode_and_preprocess_jpeg(const std::string& jpeg_bytes, int target_width, int target_height);
