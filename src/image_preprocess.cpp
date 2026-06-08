#include "image_preprocess.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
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

float sample_bilinear_zero(const RgbImage& image, float x, float y, int channel) {
    if (x < 0.0f || y < 0.0f || x > static_cast<float>(image.width - 1) || y > static_cast<float>(image.height - 1)) {
        return 0.0f;
    }

    x = std::clamp(x, 0.0f, static_cast<float>(image.width - 1));
    y = std::clamp(y, 0.0f, static_cast<float>(image.height - 1));
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, image.width - 1);
    const int y1 = std::min(y0 + 1, image.height - 1);
    const float dx = x - static_cast<float>(x0);
    const float dy = y - static_cast<float>(y0);

    const auto at = [&](int px, int py) -> float {
        return static_cast<float>(image.pixels[(static_cast<size_t>(py) * image.width + px) * 3 + channel]);
    };

    const float top = at(x0, y0) * (1.0f - dx) + at(x1, y0) * dx;
    const float bottom = at(x0, y1) * (1.0f - dx) + at(x1, y1) * dx;
    return top * (1.0f - dy) + bottom * dy;
}

std::uint8_t sample_bilinear_u8_opencv_like(const RgbImage& image, float x, float y, int channel) {
    constexpr int kInterBits = 5;
    constexpr int kInterScale = 1 << kInterBits;
    constexpr int kInterScale2 = kInterScale * kInterScale;

    int x0 = static_cast<int>(std::floor(x));
    int y0 = static_cast<int>(std::floor(y));
    int fx = static_cast<int>(std::round((x - static_cast<float>(x0)) * kInterScale));
    int fy = static_cast<int>(std::round((y - static_cast<float>(y0)) * kInterScale));
    if (fx >= kInterScale) {
        fx = 0;
        ++x0;
    }
    if (fy >= kInterScale) {
        fy = 0;
        ++y0;
    }

    const int x1 = x0 + 1;
    const int y1 = y0 + 1;
    const int wx0 = kInterScale - fx;
    const int wy0 = kInterScale - fy;
    const int weights[4] = {
        wx0 * wy0,
        fx * wy0,
        wx0 * fy,
        fx * fy,
    };
    const int xs[4] = {x0, x1, x0, x1};
    const int ys[4] = {y0, y0, y1, y1};

    int value = 0;
    for (int i = 0; i < 4; ++i) {
        if (xs[i] < 0 || xs[i] >= image.width || ys[i] < 0 || ys[i] >= image.height) {
            continue;
        }
        const auto pixel = static_cast<int>(image.pixels[(static_cast<size_t>(ys[i]) * image.width + xs[i]) * 3 + channel]);
        value += pixel * weights[i];
    }

    return static_cast<std::uint8_t>((value + kInterScale2 / 2) / kInterScale2);
}

// Closed-form least-squares fit of a similarity transform (uniform scale + rotation +
// translation) mapping `src` onto the canonical ArcFace template scaled to the target size.
// Representing each 2D point as a complex number z = x + iy reduces the 4-unknown linear
// least-squares problem to s = sum(dst_c * conj(src_c)) / sum(|src_c|^2), t = mean(dst) - s * mean(src),
// where s = a + ib encodes the combined rotation and scale. This is equivalent to (but far
// simpler than) solving the corresponding 4x4 normal-equations system via Gaussian elimination.
std::array<float, 6> estimate_similarity_transform(const Landmark5& src, int target_size) {
    constexpr Landmark5 kArcFace112 = {{
        {{38.2946f, 51.6963f}},
        {{73.5318f, 51.5014f}},
        {{56.0252f, 71.7366f}},
        {{41.5493f, 92.3655f}},
        {{70.7299f, 92.2041f}},
    }};

    const float scale = static_cast<float>(target_size) / 112.0f;

    float src_mean[2] = {0.0f, 0.0f};
    float dst_mean[2] = {0.0f, 0.0f};
    for (size_t i = 0; i < src.size(); ++i) {
        src_mean[0] += src[i][0];
        src_mean[1] += src[i][1];
        dst_mean[0] += kArcFace112[i][0] * scale;
        dst_mean[1] += kArcFace112[i][1] * scale;
    }
    const float n = static_cast<float>(src.size());
    src_mean[0] /= n;
    src_mean[1] /= n;
    dst_mean[0] /= n;
    dst_mean[1] /= n;

    float numerator_a = 0.0f;
    float numerator_b = 0.0f;
    float denominator = 0.0f;
    for (size_t i = 0; i < src.size(); ++i) {
        const float sx = src[i][0] - src_mean[0];
        const float sy = src[i][1] - src_mean[1];
        const float dx = kArcFace112[i][0] * scale - dst_mean[0];
        const float dy = kArcFace112[i][1] * scale - dst_mean[1];
        numerator_a += dx * sx + dy * sy;
        numerator_b += dy * sx - dx * sy;
        denominator += sx * sx + sy * sy;
    }
    if (denominator < 1e-6f) {
        throw std::runtime_error("failed to estimate face alignment transform");
    }

    const float a = numerator_a / denominator;
    const float b = numerator_b / denominator;
    const float tx = dst_mean[0] - (a * src_mean[0] - b * src_mean[1]);
    const float ty = dst_mean[1] - (b * src_mean[0] + a * src_mean[1]);
    return {a, -b, tx, b, a, ty};
}

}  // namespace

RgbImage decode_jpeg_rgb(const std::string& jpeg_bytes) {
    if (jpeg_bytes.empty()) {
        throw std::runtime_error("request body is empty");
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

    RgbImage result;
    result.width = src_width;
    result.height = src_height;
    result.pixels.resize(static_cast<size_t>(src_width) * src_height * 3);
    if (tjDecompress2(decompressor.handle, compressed, compressed_size, result.pixels.data(), src_width, 0, src_height,
                      TJPF_RGB, TJFLAG_FASTDCT) != 0) {
        throw std::runtime_error(tjGetErrorStr2(decompressor.handle));
    }

    return result;
}

RgbImage resize_letterbox_rgb(const RgbImage& image, int target_width, int target_height, float* scale) {
    if (image.width <= 0 || image.height <= 0 || target_width <= 0 || target_height <= 0) {
        throw std::runtime_error("invalid resize dimensions");
    }

    const float im_ratio = static_cast<float>(image.height) / image.width;
    const float model_ratio = static_cast<float>(target_height) / target_width;
    int resized_width = 0;
    int resized_height = 0;
    if (im_ratio > model_ratio) {
        resized_height = target_height;
        resized_width = static_cast<int>(resized_height / im_ratio);
    } else {
        resized_width = target_width;
        resized_height = static_cast<int>(resized_width * im_ratio);
    }
    resized_width = std::max(1, std::min(resized_width, target_width));
    resized_height = std::max(1, std::min(resized_height, target_height));
    if (scale != nullptr) {
        *scale = static_cast<float>(resized_height) / image.height;
    }

    RgbImage result;
    result.width = target_width;
    result.height = target_height;
    result.pixels.assign(static_cast<size_t>(target_width) * target_height * 3, 0);

    for (int y = 0; y < resized_height; ++y) {
        const float src_y = (static_cast<float>(y) + 0.5f) * image.height / resized_height - 0.5f;
        for (int x = 0; x < resized_width; ++x) {
            const float src_x = (static_cast<float>(x) + 0.5f) * image.width / resized_width - 0.5f;
            const size_t dst_index = (static_cast<size_t>(y) * target_width + x) * 3;
            for (int channel = 0; channel < 3; ++channel) {
                result.pixels[dst_index + channel] = sample_bilinear_u8_opencv_like(image, src_x, src_y, channel);
            }
        }
    }

    return result;
}

RgbImage align_face_arcface(const RgbImage& image, const Landmark5& landmarks, int target_width, int target_height) {
    if (image.width <= 0 || image.height <= 0 || target_width <= 0 || target_height <= 0) {
        throw std::runtime_error("invalid alignment dimensions");
    }
    if (target_width != target_height) {
        // The ArcFace reference template is square; a similarity transform cannot map it onto
        // a non-square target without anisotropic distortion, so reject that configuration here
        // rather than silently producing a stretched alignment.
        throw std::runtime_error("face alignment requires a square output size");
    }

    const std::array<float, 6> m = estimate_similarity_transform(landmarks, target_width);
    const float det = m[0] * m[4] - m[1] * m[3];
    if (std::abs(det) < 1e-8f) {
        throw std::runtime_error("invalid face alignment transform");
    }
    const float inv00 = m[4] / det;
    const float inv01 = -m[1] / det;
    const float inv10 = -m[3] / det;
    const float inv11 = m[0] / det;
    const float inv02 = -(inv00 * m[2] + inv01 * m[5]);
    const float inv12 = -(inv10 * m[2] + inv11 * m[5]);

    RgbImage result;
    result.width = target_width;
    result.height = target_height;
    result.pixels.resize(static_cast<size_t>(target_width) * target_height * 3);
    for (int y = 0; y < target_height; ++y) {
        for (int x = 0; x < target_width; ++x) {
            const float src_x = inv00 * x + inv01 * y + inv02;
            const float src_y = inv10 * x + inv11 * y + inv12;
            const size_t dst_index = (static_cast<size_t>(y) * target_width + x) * 3;
            for (int channel = 0; channel < 3; ++channel) {
                result.pixels[dst_index + channel] = sample_bilinear_u8_opencv_like(image, src_x, src_y, channel);
            }
        }
    }
    return result;
}

TensorImage preprocess_rgb_nchw(const RgbImage& image, int target_width, int target_height, float mean, float stddev) {
    if (target_width <= 0 || target_height <= 0 || stddev == 0.0f) {
        throw std::runtime_error("invalid model input preprocessing parameters");
    }

    TensorImage result;
    result.width = target_width;
    result.height = target_height;
    result.chw.resize(static_cast<size_t>(3) * target_width * target_height);

    const size_t plane_size = static_cast<size_t>(target_width) * target_height;
    for (int y = 0; y < target_height; ++y) {
        const float src_y = (static_cast<float>(y) + 0.5f) * image.height / target_height - 0.5f;
        for (int x = 0; x < target_width; ++x) {
            const float src_x = (static_cast<float>(x) + 0.5f) * image.width / target_width - 0.5f;
            const size_t dst_index = static_cast<size_t>(y) * target_width + x;

            for (int channel = 0; channel < 3; ++channel) {
                const float pixel = sample_bilinear_zero(image, src_x, src_y, channel);
                result.chw[static_cast<size_t>(channel) * plane_size + dst_index] = (pixel - mean) / stddev;
            }
        }
    }

    return result;
}
