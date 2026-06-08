#include "image_preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <turbojpeg.h>

namespace {

struct TurboJpegHandle {
    tjhandle handle = nullptr;

    explicit TurboJpegHandle(tjhandle h) : handle(h) {
        if (handle == nullptr) {
            throw std::runtime_error("failed to initialize libjpeg-turbo");
        }
    }

    ~TurboJpegHandle() {
        if (handle != nullptr) {
            tjDestroy(handle);
        }
    }

    TurboJpegHandle(const TurboJpegHandle&) = delete;
    TurboJpegHandle& operator=(const TurboJpegHandle&) = delete;
};

float sample_bilinear(const std::vector<unsigned char>& rgb, int src_width, int src_height, float x, float y, int channel) {
    x = std::clamp(x, 0.0f, static_cast<float>(src_width - 1));
    y = std::clamp(y, 0.0f, static_cast<float>(src_height - 1));

    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, src_width - 1);
    const int y1 = std::min(y0 + 1, src_height - 1);
    const float dx = x - static_cast<float>(x0);
    const float dy = y - static_cast<float>(y0);

    const auto at = [&](int px, int py) -> float {
        return static_cast<float>(rgb[(static_cast<size_t>(py) * src_width + px) * 3 + channel]);
    };

    const float top = at(x0, y0) * (1.0f - dx) + at(x1, y0) * dx;
    const float bottom = at(x0, y1) * (1.0f - dx) + at(x1, y1) * dx;
    return top * (1.0f - dy) + bottom * dy;
}

}  // namespace

TensorImage decode_and_preprocess_jpeg(const std::string& jpeg_bytes, int target_width, int target_height) {
    if (jpeg_bytes.empty()) {
        throw std::runtime_error("request body is empty");
    }
    if (target_width <= 0 || target_height <= 0) {
        throw std::runtime_error("invalid model input size");
    }

    TurboJpegHandle decompressor(tjInitDecompress());

    int src_width = 0;
    int src_height = 0;
    int jpeg_subsample = 0;
    int jpeg_colorspace = 0;
    const auto* compressed = reinterpret_cast<const unsigned char*>(jpeg_bytes.data());
    const auto compressed_size = static_cast<unsigned long>(jpeg_bytes.size());
    if (tjDecompressHeader3(decompressor.handle, compressed, compressed_size, &src_width, &src_height,
                            &jpeg_subsample, &jpeg_colorspace) != 0) {
        throw std::runtime_error(tjGetErrorStr2(decompressor.handle));
    }

    constexpr int kMaxSourceDimension = 8192;
    if (src_width <= 0 || src_height <= 0 || src_width > kMaxSourceDimension || src_height > kMaxSourceDimension) {
        throw std::runtime_error("unsupported JPEG dimensions");
    }

    std::vector<unsigned char> rgb(static_cast<size_t>(src_width) * src_height * 3);
    if (tjDecompress2(decompressor.handle, compressed, compressed_size, rgb.data(), src_width, 0, src_height,
                      TJPF_RGB, TJFLAG_FASTDCT) != 0) {
        throw std::runtime_error(tjGetErrorStr2(decompressor.handle));
    }

    TensorImage result;
    result.width = target_width;
    result.height = target_height;
    result.chw.resize(static_cast<size_t>(3) * target_width * target_height);

    const float src_aspect = static_cast<float>(src_width) / static_cast<float>(src_height);
    const float dst_aspect = static_cast<float>(target_width) / static_cast<float>(target_height);
    float crop_x = 0.0f;
    float crop_y = 0.0f;
    float crop_width = static_cast<float>(src_width);
    float crop_height = static_cast<float>(src_height);

    if (src_aspect > dst_aspect) {
        crop_width = crop_height * dst_aspect;
        crop_x = (static_cast<float>(src_width) - crop_width) * 0.5f;
    } else {
        crop_height = crop_width / dst_aspect;
        crop_y = (static_cast<float>(src_height) - crop_height) * 0.5f;
    }

    const size_t plane_size = static_cast<size_t>(target_width) * target_height;
    for (int y = 0; y < target_height; ++y) {
        const float src_y = crop_y + (static_cast<float>(y) + 0.5f) * crop_height / target_height - 0.5f;
        for (int x = 0; x < target_width; ++x) {
            const float src_x = crop_x + (static_cast<float>(x) + 0.5f) * crop_width / target_width - 0.5f;
            const size_t dst_index = static_cast<size_t>(y) * target_width + x;

            for (int channel = 0; channel < 3; ++channel) {
                const float pixel = sample_bilinear(rgb, src_width, src_height, src_x, src_y, channel);
                result.chw[static_cast<size_t>(channel) * plane_size + dst_index] = (pixel - 127.5f) / 127.5f;
            }
        }
    }

    return result;
}
