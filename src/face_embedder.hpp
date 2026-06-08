#pragma once

#include <memory>
#include <string>
#include <vector>

#include "face_detector.hpp"

#include <onnxruntime_cxx_api.h>

class FaceEmbedder {
public:
    FaceEmbedder(const std::string& model_path, const std::string& detector_model_path);

    std::vector<float> embed_jpeg(const std::string& jpeg_bytes);

private:
    int input_width_ = 112;
    int input_height_ = 112;
    std::vector<int64_t> input_shape_;
    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_;
    std::vector<std::string> input_name_storage_;
    std::vector<std::string> output_name_storage_;

    Ort::Env env_;
    std::unique_ptr<FaceDetector> detector_;
    std::unique_ptr<Ort::Session> session_;
};
