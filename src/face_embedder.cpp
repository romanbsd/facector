#include "face_embedder.hpp"

#include "image_preprocess.hpp"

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

std::vector<int64_t> normalize_input_shape(std::vector<int64_t> shape) {
    if (shape.size() != 4) {
        throw std::runtime_error("expected a 4D NCHW model input");
    }
    if (shape[0] <= 0) {
        shape[0] = 1;
    }
    if (shape[1] <= 0) {
        shape[1] = 3;
    }
    if (shape[2] <= 0) {
        shape[2] = 112;
    }
    if (shape[3] <= 0) {
        shape[3] = 112;
    }
    if (shape[0] != 1 || shape[1] != 3) {
        throw std::runtime_error("expected model input shape [1, 3, H, W]");
    }
    return shape;
}

void l2_normalize(std::vector<float>& values) {
    const float squared_norm = std::inner_product(values.begin(), values.end(), values.begin(), 0.0f);
    if (squared_norm <= 0.0f) {
        return;
    }
    const float norm = std::sqrt(squared_norm);
    for (float& value : values) {
        value /= norm;
    }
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

}  // namespace

FaceEmbedder::FaceEmbedder(const std::string& model_path)
    : env_(ORT_LOGGING_LEVEL_WARNING, "facector") {
#if defined(FACECTOR_USE_CUDA) || defined(FACECTOR_USE_COREML)
    try {
        session_ = make_session(env_, model_path, /*with_accelerator=*/true);
    } catch (const std::exception& error) {
        std::cerr << "warning: accelerated execution provider rejected this model (" << error.what()
                  << "); falling back to CPU\n";
        session_ = make_session(env_, model_path, /*with_accelerator=*/false);
    }
#else
    session_ = make_session(env_, model_path, /*with_accelerator=*/false);
#endif

    input_name_storage_ = read_names(*session_, true);
    output_name_storage_ = read_names(*session_, false);
    input_names_ = as_c_strs(input_name_storage_);
    output_names_ = as_c_strs(output_name_storage_);

    if (input_names_.empty() || output_names_.empty()) {
        throw std::runtime_error("model must have at least one input and one output");
    }

    const Ort::TypeInfo input_type_info = session_->GetInputTypeInfo(0);
    const auto tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
    input_shape_ = normalize_input_shape(tensor_info.GetShape());
    input_height_ = static_cast<int>(input_shape_[2]);
    input_width_ = static_cast<int>(input_shape_[3]);
}

std::vector<float> FaceEmbedder::embed_jpeg(const std::string& jpeg_bytes) {
    TensorImage image = decode_and_preprocess_jpeg(jpeg_bytes, input_width_, input_height_);
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        image.chw.data(),
        image.chw.size(),
        input_shape_.data(),
        input_shape_.size());

    std::vector<Ort::Value> outputs = session_->Run(
        Ort::RunOptions{nullptr},
        input_names_.data(),
        &input_tensor,
        1,
        output_names_.data(),
        1);

    if (outputs.empty() || !outputs.front().IsTensor()) {
        throw std::runtime_error("model did not return a tensor");
    }

    auto output_info = outputs.front().GetTensorTypeAndShapeInfo();
    if (output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("model output tensor must be float32");
    }
    const size_t output_count = output_info.GetElementCount();
    const float* output_data = outputs.front().GetTensorData<float>();
    std::vector<float> embedding(output_data, output_data + output_count);
    l2_normalize(embedding);
    return embedding;
}
