#include "face_embedder.hpp"
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <httplib.h>

namespace {

std::string getenv_or_default(const char* name, const char* fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    return value;
}

int getenv_int_or_default(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    try {
        return std::stoi(value);
    } catch (const std::exception&) {
        std::cerr << "warning: ignoring invalid " << name << "=\"" << value << "\"; using " << fallback << '\n';
        return fallback;
    }
}

std::string json_error(const std::string& message) {
    static const char kHexDigits[] = "0123456789abcdef";
    std::ostringstream out;
    out << "{\"error\":\"";
    for (const unsigned char c : message) {
        switch (c) {
            case '"':
                out << "\\\"";
                break;
            case '\\':
                out << "\\\\";
                break;
            case '\n':
                out << "\\n";
                break;
            case '\r':
                out << "\\r";
                break;
            case '\t':
                out << "\\t";
                break;
            default:
                if (c < 0x20) {
                    out << "\\u00" << kHexDigits[(c >> 4) & 0xF] << kHexDigits[c & 0xF];
                } else {
                    out << static_cast<char>(c);
                }
        }
    }
    out << "\"}";
    return out.str();
}

std::string json_vector(const std::vector<float>& values) {
    std::ostringstream out;
    out << std::setprecision(9) << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            out << ',';
        }
        out << values[i];
    }
    out << ']';
    return out.str();
}

}  // namespace

int main() {
    const std::string model_path = getenv_or_default("FACECTOR_MODEL", FACECTOR_DEFAULT_MODEL_PATH);
    const std::string detector_model_path = getenv_or_default("FACECTOR_DETECTOR_MODEL", FACECTOR_DEFAULT_DETECTOR_MODEL_PATH);
    const std::string host = getenv_or_default("FACECTOR_HOST", "0.0.0.0");
    const int port = getenv_int_or_default("FACECTOR_PORT", 8080);

    try {
        FaceEmbedder embedder(model_path, detector_model_path);

        httplib::Server server;

        server.Get("/health", [](const httplib::Request&, httplib::Response& response) {
            response.set_content("{\"ok\":true}", "application/json");
        });

        server.Post("/embed", [&](const httplib::Request& request, httplib::Response& response) {
            const auto content_type = request.get_header_value("Content-Type");
            if (!content_type.empty() && content_type.find("image/jpeg") == std::string::npos) {
                response.status = 415;
                response.set_content(json_error("Content-Type must be image/jpeg"), "application/json");
                return;
            }

            try {
                const std::vector<float> embedding = embedder.embed_jpeg(request.body);
                response.set_content(json_vector(embedding), "application/json");
            } catch (const std::exception& error) {
                response.status = 400;
                response.set_content(json_error(error.what()), "application/json");
            }
        });

        std::cerr << "facector listening on " << host << ':' << port << '\n';
        std::cerr << "model: " << model_path << '\n';
        std::cerr << "detector: " << detector_model_path << '\n';
        if (!server.listen(host, port)) {
            std::cerr << "failed to listen on " << host << ':' << port << '\n';
            return 1;
        }
    } catch (const std::exception& error) {
        std::cerr << "startup error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
