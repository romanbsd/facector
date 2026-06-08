#include "face_detector.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

#ifdef FACECTOR_USE_COREML
#include <coreml_provider_factory.h>
#endif

namespace {

std::vector<std::string> read_names(const Ort::Session& session, bool inputs) {
    Ort::AllocatorWithDefaultOptions allocator;
    const size_t count = inputs ? session.GetInputCount() : session.GetOutputCount();
    std::vector<std::string> names;
    names.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        auto name = inputs ? session.GetInputNameAllocated(i, allocator)
                           : session.GetOutputNameAllocated(i, allocator);
        names.emplace_back(name.get());
    }
    return names;
}

std::vector<const char*> as_c_strs(const std::vector<std::string>& values) {
    std::vector<const char*> result;
    result.reserve(values.size());
    for (const auto& value : values) {
        result.push_back(value.c_str());
    }
    return result;
}

std::unique_ptr<Ort::Session> make_session(Ort::Env& env, const std::string& model_path, bool with_accelerator) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
    if (with_accelerator) {
#ifdef FACECTOR_USE_CUDA
        OrtCUDAProviderOptions cuda_options{};
        options.AppendExecutionProvider_CUDA(cuda_options);
#endif
#ifdef FACECTOR_USE_COREML
        Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_CoreML(options, COREML_FLAG_ENABLE_ON_SUBGRAPH));
#endif
    }
    return std::make_unique<Ort::Session>(env, model_path.c_str(), options);
}

struct TensorView {
    const float* data = nullptr;
    size_t rows = 0;
    size_t cols = 0;
};

TensorView tensor_view(const Ort::Value& value, const char* name) {
    if (!value.IsTensor()) {
        throw std::runtime_error(std::string(name) + " is not a tensor");
    }
    const auto info = value.GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error(std::string(name) + " must be float32");
    }
    const std::vector<int64_t> shape = info.GetShape();
    const size_t elements = info.GetElementCount();
    if (shape.empty() || elements == 0) {
        throw std::runtime_error(std::string(name) + " is empty");
    }

    size_t cols = 1;
    if (shape.size() >= 2 && shape.back() > 0) {
        cols = static_cast<size_t>(shape.back());
    }
    if (cols == 0 || elements % cols != 0) {
        throw std::runtime_error(std::string(name) + " has unsupported shape");
    }
    return {value.GetTensorData<float>(), elements / cols, cols};
}

float candidate_score(const TensorView& scores, size_t index) {
    if (scores.cols == 1) {
        return scores.data[index];
    }
    if (scores.cols >= 2) {
        return scores.data[index * scores.cols + 1];
    }
    return 0.0f;
}

float iou(const FaceDetection& a, const FaceDetection& b) {
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);
    const float w = std::max(0.0f, x2 - x1 + 1.0f);
    const float h = std::max(0.0f, y2 - y1 + 1.0f);
    const float inter = w * h;
    const float area_a = std::max(0.0f, a.x2 - a.x1 + 1.0f) * std::max(0.0f, a.y2 - a.y1 + 1.0f);
    const float area_b = std::max(0.0f, b.x2 - b.x1 + 1.0f) * std::max(0.0f, b.y2 - b.y1 + 1.0f);
    return inter / std::max(1e-6f, area_a + area_b - inter);
}

std::vector<FaceDetection> nms(std::vector<FaceDetection> detections, float threshold) {
    std::sort(detections.begin(), detections.end(), [](const FaceDetection& a, const FaceDetection& b) {
        return a.score > b.score;
    });

    std::vector<FaceDetection> keep;
    std::vector<bool> suppressed(detections.size(), false);
    for (size_t i = 0; i < detections.size(); ++i) {
        if (suppressed[i]) {
            continue;
        }
        keep.push_back(detections[i]);
        for (size_t j = i + 1; j < detections.size(); ++j) {
            if (!suppressed[j] && iou(detections[i], detections[j]) > threshold) {
                suppressed[j] = true;
            }
        }
    }
    return keep;
}

float selection_value(const FaceDetection& detection, int width, int height) {
    const float area = std::max(0.0f, detection.x2 - detection.x1) * std::max(0.0f, detection.y2 - detection.y1);
    const float cx = (detection.x1 + detection.x2) * 0.5f - static_cast<float>(width) * 0.5f;
    const float cy = (detection.y1 + detection.y2) * 0.5f - static_cast<float>(height) * 0.5f;
    return area - (cx * cx + cy * cy) * 2.0f;
}

}  // namespace

FaceDetector::FaceDetector(Ort::Env& env, const std::string& model_path) {
#if defined(FACECTOR_USE_CUDA) || defined(FACECTOR_USE_COREML)
    try {
        session_ = make_session(env, model_path, /*with_accelerator=*/true);
    } catch (const std::exception& error) {
        std::cerr << "warning: accelerated detector provider rejected this model (" << error.what()
                  << "); falling back to CPU\n";
        session_ = make_session(env, model_path, /*with_accelerator=*/false);
    }
#else
    session_ = make_session(env, model_path, /*with_accelerator=*/false);
#endif

    input_name_storage_ = read_names(*session_, true);
    output_name_storage_ = read_names(*session_, false);
    input_names_ = as_c_strs(input_name_storage_);
    output_names_ = as_c_strs(output_name_storage_);

    if (input_names_.empty()) {
        throw std::runtime_error("detector must have an input");
    }

    const Ort::TypeInfo input_type_info = session_->GetInputTypeInfo(0);
    input_shape_ = input_type_info.GetTensorTypeAndShapeInfo().GetShape();
    if (input_shape_.size() != 4) {
        throw std::runtime_error("expected detector input shape [1, 3, H, W]");
    }
    if (input_shape_[0] <= 0) {
        input_shape_[0] = 1;
    }
    if (input_shape_[1] <= 0) {
        input_shape_[1] = 3;
    }
    if (input_shape_[2] <= 0) {
        input_shape_[2] = 640;
    }
    if (input_shape_[3] <= 0) {
        input_shape_[3] = 640;
    }
    input_height_ = static_cast<int>(input_shape_[2]);
    input_width_ = static_cast<int>(input_shape_[3]);

    if (output_names_.size() == 6) {
        fmc_ = 3;
        strides_ = {8, 16, 32};
        num_anchors_ = 2;
        use_keypoints_ = false;
    } else if (output_names_.size() == 9) {
        fmc_ = 3;
        strides_ = {8, 16, 32};
        num_anchors_ = 2;
        use_keypoints_ = true;
    } else if (output_names_.size() == 10) {
        fmc_ = 5;
        strides_ = {8, 16, 32, 64, 128};
        num_anchors_ = 1;
        use_keypoints_ = false;
    } else if (output_names_.size() == 15) {
        fmc_ = 5;
        strides_ = {8, 16, 32, 64, 128};
        num_anchors_ = 1;
        use_keypoints_ = true;
    } else {
        throw std::runtime_error("unsupported SCRFD detector output count");
    }
    if (!use_keypoints_) {
        throw std::runtime_error("SCRFD detector must include 5-point keypoint outputs for alignment");
    }
}

FaceDetection FaceDetector::detect_best(const RgbImage& image) {
    float det_scale = 1.0f;
    RgbImage detector_image = resize_letterbox_rgb(image, input_width_, input_height_, &det_scale);
    TensorImage tensor_image = preprocess_rgb_nchw(detector_image, input_width_, input_height_, 127.5f, 128.0f);

    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        tensor_image.chw.data(),
        tensor_image.chw.size(),
        input_shape_.data(),
        input_shape_.size());

    std::vector<Ort::Value> outputs = session_->Run(
        Ort::RunOptions{nullptr},
        input_names_.data(),
        &input_tensor,
        1,
        output_names_.data(),
        output_names_.size());

    std::vector<FaceDetection> candidates;
    for (size_t stride_index = 0; stride_index < strides_.size(); ++stride_index) {
        const int stride = strides_[stride_index];
        const int feature_height = input_height_ / stride;
        const int feature_width = input_width_ / stride;
        const size_t expected_rows = static_cast<size_t>(feature_height) * feature_width * num_anchors_;

        const TensorView scores = tensor_view(outputs[stride_index], "detector scores");
        const TensorView boxes = tensor_view(outputs[stride_index + fmc_], "detector boxes");
        const TensorView keypoints = tensor_view(outputs[stride_index + fmc_ * 2], "detector keypoints");
        if (scores.rows < expected_rows || boxes.rows < expected_rows || boxes.cols < 4 ||
            keypoints.rows < expected_rows || keypoints.cols < 10) {
            throw std::runtime_error("detector output shape does not match SCRFD anchors");
        }

        for (size_t index = 0; index < expected_rows; ++index) {
            const float score = candidate_score(scores, index);
            if (score < detection_threshold_) {
                continue;
            }

            const size_t anchor = index / static_cast<size_t>(num_anchors_);
            const int grid_x = static_cast<int>(anchor % feature_width);
            const int grid_y = static_cast<int>(anchor / feature_width);
            const float center_x = static_cast<float>(grid_x * stride);
            const float center_y = static_cast<float>(grid_y * stride);
            const float* box = boxes.data + index * boxes.cols;
            const float* kps = keypoints.data + index * keypoints.cols;

            FaceDetection detection;
            detection.x1 = (center_x - box[0] * stride) / det_scale;
            detection.y1 = (center_y - box[1] * stride) / det_scale;
            detection.x2 = (center_x + box[2] * stride) / det_scale;
            detection.y2 = (center_y + box[3] * stride) / det_scale;
            detection.score = score;
            for (size_t point = 0; point < detection.landmarks.size(); ++point) {
                detection.landmarks[point][0] = (center_x + kps[point * 2] * stride) / det_scale;
                detection.landmarks[point][1] = (center_y + kps[point * 2 + 1] * stride) / det_scale;
            }
            candidates.push_back(detection);
        }
    }

    if (candidates.empty()) {
        throw std::runtime_error("no face detected");
    }

    std::vector<FaceDetection> kept = nms(std::move(candidates), nms_threshold_);
    return *std::max_element(kept.begin(), kept.end(), [&](const FaceDetection& a, const FaceDetection& b) {
        return selection_value(a, image.width, image.height) < selection_value(b, image.width, image.height);
    });
}
