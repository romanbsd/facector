#pragma once

#include "image_preprocess.hpp"

#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

struct FaceDetection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    Landmark5 landmarks{};
};

class FaceDetector {
public:
    explicit FaceDetector(Ort::Env& env, const std::string& model_path);

    FaceDetection detect_best(const RgbImage& image);

private:
    int input_width_ = 640;
    int input_height_ = 640;
    int fmc_ = 3;
    int num_anchors_ = 2;
    bool use_keypoints_ = true;
    float detection_threshold_ = 0.5f;
    float nms_threshold_ = 0.4f;
    std::vector<int> strides_;
    std::vector<int64_t> input_shape_;
    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_;
    std::vector<std::string> input_name_storage_;
    std::vector<std::string> output_name_storage_;

    std::unique_ptr<Ort::Session> session_;
};
