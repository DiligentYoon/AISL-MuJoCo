// SHA-256 of a file (FIPS 180-4), used to refuse an ONNX file that is not the configured one.
#pragma once
#include <string>

namespace g1 {
std::string sha256_bytes(const std::string& data);   // lowercase hex
std::string sha256_file(const std::string& path);    // throws if unreadable
}  // namespace g1
