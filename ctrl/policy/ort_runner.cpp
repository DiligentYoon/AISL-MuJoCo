#include "ctrl/policy/ort_runner.h"

#include <fstream>
#include <iterator>
#include <stdexcept>

#include "ctrl/policy/sha256.h"

namespace g1 {
namespace {
void check_tensor(const Ort::TypeInfo& info, int64_t dim, const std::string& what) {
  if (info.GetONNXType() != ONNX_TYPE_TENSOR) throw std::runtime_error("onnx: " + what + " is not a tensor");
  const auto t = info.GetTensorTypeAndShapeInfo();
  const auto shape = t.GetShape();
  if (t.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) throw std::runtime_error("onnx: " + what + " is not float32");
  if (shape.size() != 2 || !(shape[0] == -1 || shape[0] == 1) || shape[1] != dim)
    throw std::runtime_error("onnx: " + what + " shape is not [batch, " + std::to_string(dim) + "]");
}
}  // namespace

OrtRunner::OrtRunner(const PolicySpec& spec)
    : input_(spec.input),
      output_(spec.output),
      obs_dim_(spec.obs_dim()),
      act_dim_(spec.act_dim()),
      env_(ORT_LOGGING_LEVEL_WARNING, "g1_policy"),
      memory_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
  // hash and load the same bytes, so the file cannot change in between
  std::ifstream in(spec.onnx, std::ios::binary);
  if (!in) throw std::runtime_error("onnx: cannot read " + spec.onnx);
  const std::string bytes(std::istreambuf_iterator<char>(in), {});
  const std::string hash = sha256_bytes(bytes);
  if (hash != spec.sha256) throw std::runtime_error("onnx: sha256 " + hash + " != configured " + spec.sha256);

  Ort::SessionOptions opt;
  opt.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);
  opt.SetIntraOpNumThreads(1);  // small MLP; no worker threads competing with the 500 Hz loop
  opt.SetInterOpNumThreads(1);
  session_ = Ort::Session(env_, bytes.data(), bytes.size(), opt);

  if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1)
    throw std::runtime_error("onnx: expected one input and one output");
  Ort::AllocatorWithDefaultOptions alloc;
  if (session_.GetInputNameAllocated(0, alloc).get() != input_) throw std::runtime_error("onnx: input name mismatch");
  if (session_.GetOutputNameAllocated(0, alloc).get() != output_) throw std::runtime_error("onnx: output name mismatch");
  check_tensor(session_.GetInputTypeInfo(0), obs_dim_, "input");
  check_tensor(session_.GetOutputTypeInfo(0), act_dim_, "output");
}

void OrtRunner::run(const std::vector<float>& obs, std::vector<float>& action) {
  if (static_cast<int64_t>(obs.size()) != obs_dim_) throw std::runtime_error("onnx: observation size mismatch");
  action.resize(static_cast<size_t>(act_dim_));
  const std::array<int64_t, 2> in_shape{1, obs_dim_}, out_shape{1, act_dim_};
  // ORT does not write to input tensors; the C++ API only lacks a const overload
  const Ort::Value in = Ort::Value::CreateTensor<float>(memory_, const_cast<float*>(obs.data()), obs.size(), in_shape.data(), 2);
  Ort::Value out = Ort::Value::CreateTensor<float>(memory_, action.data(), action.size(), out_shape.data(), 2);
  const char* in_name = input_.c_str();
  const char* out_name = output_.c_str();
  session_.Run(Ort::RunOptions{nullptr}, &in_name, &in, 1, &out_name, &out, 1);
}

}  // namespace g1
