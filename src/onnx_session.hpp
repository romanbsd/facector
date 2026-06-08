#pragma once

#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

std::vector<std::string> read_names(const Ort::Session& session, bool inputs);
std::vector<const char*> as_c_strs(const std::vector<std::string>& values);
std::unique_ptr<Ort::Session> make_session(Ort::Env& env, const std::string& model_path, bool with_accelerator);
