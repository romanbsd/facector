#include "onnx_session.hpp"

#ifdef FACECTOR_USE_COREML
#include <coreml_provider_factory.h>
#endif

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
