// Python extension running VoxCPM2 on audio.cpp (C++/ggml), for voice_engine's AudioCppAdapter.
//
// It calls audio.cpp's VoxCPM2 runtimes directly instead of its session API, because the
// engine continues every text block from an anchor block's *latents*: a session only accepts
// prompt audio. Streaming decode follows VoxCPM2StreamingSession::run_streaming_request
// (left-context windows through StreamingAudioController), so the audio matches audio.cpp's
// own server.

#include "engine/framework/core/backend.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/runtime/session.h"
#include "engine/framework/runtime/streaming_audio.h"
#include "engine/models/voxcpm2/assets.h"
#include "engine/models/voxcpm2/audiovae.h"
#include "engine/models/voxcpm2/generator.h"
#include "engine/models/voxcpm2/types.h"

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace vox = engine::models::voxcpm2;
namespace core = engine::core;
namespace rt = engine::runtime;

namespace {

// Same defaults as audio.cpp's VoxCPM2 streaming session
constexpr size_t kStreamFramesPerEvent = 4;
constexpr int64_t kStreamLeftContext = 3;
constexpr size_t kPromptCacheSlots = 4;  // base voice + anchor continuation of a few styles

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

// Thrown from the chunk callback when Python asks to stop; ends generation early.
struct Cancelled {};

int64_t product(const std::vector<int64_t> &values) {
  return std::accumulate(values.begin(), values.end(), int64_t{1},
                         [](int64_t a, int64_t b) { return a * b; });
}

core::BackendType parse_backend(const std::string &name) {
  if (name == "cuda") return core::BackendType::Cuda;
  if (name == "metal") return core::BackendType::Metal;
  if (name == "vulkan") return core::BackendType::Vulkan;
  if (name == "cpu") return core::BackendType::Cpu;
  if (name == "auto") return core::BackendType::BestAvailable;
  throw std::invalid_argument("backend must be cuda, metal, vulkan, cpu or auto, not '" + name + "'");
}

std::vector<float> to_vector(const FloatArray &array) {
  return std::vector<float>(array.data(), array.data() + array.size());
}

core::ExecutionContext make_context(const std::string &backend, int device, int threads) {
  core::ensure_backends_loaded();
  core::BackendConfig config;
  config.type = parse_backend(backend);
  config.device = device;
  config.threads = threads;
  return core::ExecutionContext(config);
}

// An encoded voice prompt: reference latents and/or continuation latents with their text.
class Prompt {
 public:
  explicit Prompt(vox::VoxCPM2EncodedPrompt encoded, int64_t patch_elems)
      : encoded_(std::move(encoded)), patch_elems_(patch_elems) {}

  const vox::VoxCPM2EncodedPrompt &encoded() const { return encoded_; }
  bool has_reference() const { return encoded_.reference_patches > 0; }
  int64_t prompt_patches() const { return encoded_.prompt_patches; }
  int64_t reference_patches() const { return encoded_.reference_patches; }
  const std::string &prompt_text() const { return encoded_.prompt_text; }

  // Same reference voice, continuing from `features` (patches x patch values) spoken as `text`.
  Prompt continued(const std::string &text, const FloatArray &features) const {
    if (features.ndim() != 2 || features.shape(1) != patch_elems_ || features.shape(0) == 0) {
      throw std::invalid_argument("features must have shape (patches, " + std::to_string(patch_elems_) + ")");
    }
    if (text.empty()) {
      throw std::invalid_argument("a continuation prompt needs the text of its audio");
    }
    vox::VoxCPM2EncodedPrompt next;
    next.reference_features = encoded_.reference_features;
    next.reference_patches = encoded_.reference_patches;
    next.prompt_text = text;
    next.prompt_features = to_vector(features);
    next.prompt_patches = features.shape(0);
    return Prompt(std::move(next), patch_elems_);
  }

 private:
  vox::VoxCPM2EncodedPrompt encoded_;
  int64_t patch_elems_;
};

class Model {
 public:
  Model(const std::string &model_path, const std::string &backend, int device, int threads,
        double max_prompt_seconds)
      : assets_(vox::load_voxcpm2_assets(model_path)),
        context_(make_context(backend, device, threads)) {
    const auto &config = assets_->config;
    patch_elems_ = config.patch_size * config.feat_dim;
    samples_per_patch_ = config.patch_size * product(config.audio_vae.decoder_rates);
    const int64_t encoder_patch_samples = config.patch_size * product(config.audio_vae.encoder_rates);

    vox::VoxCPM2FeatureGeneratorConfig generator_config;
    generator_config.mem_saver = false;  // Keep compute graphs between requests
    generator_config.prompt_cache_slots = kPromptCacheSlots;
    generator_ = std::make_unique<vox::VoxCPM2FeatureGeneratorRuntime>(assets_, context_, generator_config);

    vox::VoxCPM2AudioVAEDecoderConfig decoder_config;
    const auto max_samples =
        static_cast<int64_t>(std::ceil(max_prompt_seconds * config.audio_vae.sample_rate));
    decoder_config.encoder_sample_capacity =
        (max_samples + encoder_patch_samples - 1) / encoder_patch_samples * encoder_patch_samples;
    decoder_ = std::make_unique<vox::VoxCPM2AudioVAEDecoderRuntime>(assets_, context_, decoder_config);

    const auto resolved = core::resolve_effective_backend_device(context_.config());
    device_name_ = resolved.info.description.empty() ? resolved.info.name : resolved.info.description;
    backend_name_ = resolved.info.backend;
  }

  int sample_rate() const { return assets_->config.audio_vae.output_sample_rate; }
  int encoder_sample_rate() const { return assets_->config.audio_vae.sample_rate; }
  int64_t patch_elems() const { return patch_elems_; }

  py::dict info() const {
    py::dict out;
    out["backend"] = backend_name_;
    out["gpu_name"] = device_name_;
    out["sample_rate"] = sample_rate();
    return out;
  }

  Prompt encode_prompt(const std::optional<FloatArray> &reference_audio,
                       const std::optional<FloatArray> &prompt_audio, const std::string &prompt_text) {
    if (!reference_audio && !prompt_audio) {
      throw std::invalid_argument("encode_prompt needs reference audio, prompt audio or both");
    }
    if (prompt_audio && prompt_text.empty()) {
      throw std::invalid_argument("prompt audio needs its transcript");
    }
    auto buffer = [this](const std::optional<FloatArray> &audio) -> std::optional<rt::AudioBuffer> {
      if (!audio) return std::nullopt;
      if (audio->ndim() != 1 || audio->shape(0) == 0) {
        throw std::invalid_argument("audio must be a non-empty mono float32 array");
      }
      rt::AudioBuffer out;
      out.sample_rate = encoder_sample_rate();
      out.channels = 1;
      out.samples = to_vector(*audio);
      return out;
    };
    auto reference = buffer(reference_audio);
    auto prompt = buffer(prompt_audio);
    vox::VoxCPM2EncodedPrompt encoded;
    {
      py::gil_scoped_release release;
      encoded = decoder_->encode_prompt_audio(prompt, prompt_text, reference);
    }
    return Prompt(std::move(encoded), patch_elems_);
  }

  // Streams decoded audio to `on_audio` (returns False to stop) and returns the generated
  // latents, one row per patch, for use as continuation context.
  FloatArray generate(const std::string &text, const Prompt *prompt, int64_t steps, float cfg,
                      uint32_t seed, int64_t min_tokens, int64_t max_tokens,
                      const std::function<bool(FloatArray)> &on_audio) {
    vox::VoxCPM2GenerationOptions options;
    options.min_tokens = min_tokens;
    options.max_tokens = max_tokens;
    options.num_inference_steps = steps;
    options.guidance_scale = cfg;
    options.retry_badcase = false;  // Required for streaming
    options.seed = seed;
    options.stream_left_context = kStreamLeftContext;

    rt::StreamingAudioConfig stream_config;
    stream_config.frames_per_chunk = kStreamFramesPerEvent;
    stream_config.policy = rt::StreamingAudioChunkPolicy::Grow;
    stream_config.frame_width = static_cast<size_t>(patch_elems_);
    stream_config.left_context_frames = static_cast<size_t>(kStreamLeftContext);

    const size_t samples_per_patch = static_cast<size_t>(samples_per_patch_);
    auto decode = [&](const rt::StreamingAudioWindow<float> &window) {
      auto audio = decoder_->decode_features(
          std::vector<float>(window.data, window.data + window.frames() * window.frame_width),
          static_cast<int64_t>(window.frames()));
      const size_t context_samples = window.left_frames * samples_per_patch;
      if (context_samples > audio.samples.size()) {
        throw std::runtime_error("VoxCPM2 streaming context trim exceeds chunk audio length");
      }
      audio.samples.erase(audio.samples.begin(), audio.samples.begin() + context_samples);
      return audio;
    };
    auto publish = [&](const rt::StreamEvent &event) {
      if (!event.audio_output || event.audio_output->samples.empty()) return;
      const auto &samples = event.audio_output->samples;
      py::gil_scoped_acquire acquire;
      FloatArray piece(static_cast<py::ssize_t>(samples.size()));
      std::copy(samples.begin(), samples.end(), piece.mutable_data());
      if (!on_audio(std::move(piece))) throw Cancelled{};
    };

    rt::StreamingAudioController<float> stream;
    std::vector<float> generated;
    bool started = false;
    auto on_chunk = [&](const vox::VoxCPM2StreamingChunk &chunk) {
      const auto new_begin = chunk.decode_features.begin() +
                             static_cast<std::ptrdiff_t>(chunk.context_patches * patch_elems_);
      // The newest patch is the one this step generated
      generated.insert(generated.end(), chunk.decode_features.end() - patch_elems_, chunk.decode_features.end());
      if (!started) {
        stream.begin(stream_config, decode, publish, std::vector<float>(chunk.decode_features.begin(), new_begin));
        started = true;
      }
      stream.push(std::vector<float>(new_begin, chunk.decode_features.end()));
    };

    std::exception_ptr error;
    {
      py::gil_scoped_release release;
      try {
        generator_->generate_streaming(text, prompt != nullptr ? &prompt->encoded() : nullptr, options, on_chunk);
        if (started) stream.finish();
      } catch (const Cancelled &) {
        stream.reset();
      } catch (...) {
        stream.reset();
        error = std::current_exception();
      }
    }
    if (error) std::rethrow_exception(error);

    const auto patches = static_cast<py::ssize_t>(generated.size() / static_cast<size_t>(patch_elems_));
    FloatArray out({patches, static_cast<py::ssize_t>(patch_elems_)});
    std::copy(generated.begin(), generated.end(), out.mutable_data());
    return out;
  }

 private:
  std::shared_ptr<const vox::VoxCPM2Assets> assets_;
  core::ExecutionContext context_;
  std::unique_ptr<vox::VoxCPM2FeatureGeneratorRuntime> generator_;
  std::unique_ptr<vox::VoxCPM2AudioVAEDecoderRuntime> decoder_;
  int64_t patch_elems_ = 0;
  int64_t samples_per_patch_ = 0;
  std::string device_name_;
  std::string backend_name_;
};

}  // namespace

PYBIND11_MODULE(voxcpm_audiocpp, m) {
  m.doc() = "VoxCPM2 on audio.cpp (C++/ggml) with latent-level continuation prompts";

  py::class_<Prompt>(m, "Prompt")
      .def_property_readonly("has_reference", &Prompt::has_reference)
      .def_property_readonly("prompt_patches", &Prompt::prompt_patches)
      .def_property_readonly("reference_patches", &Prompt::reference_patches)
      .def_property_readonly("prompt_text", &Prompt::prompt_text)
      .def("continued", &Prompt::continued, py::arg("prompt_text"), py::arg("features"));

  py::class_<Model>(m, "Model")
      .def(py::init<const std::string &, const std::string &, int, int, double>(), py::arg("model_path"),
           py::arg("backend") = "cuda", py::arg("device") = 0, py::arg("threads") = 4,
           py::arg("max_prompt_seconds") = 30.0)
      .def_property_readonly("sample_rate", &Model::sample_rate)
      .def_property_readonly("encoder_sample_rate", &Model::encoder_sample_rate)
      .def_property_readonly("patch_elems", &Model::patch_elems)
      .def_property_readonly("info", &Model::info)
      .def("encode_prompt", &Model::encode_prompt, py::arg("reference_audio"), py::arg("prompt_audio"),
           py::arg("prompt_text"))
      .def("generate", &Model::generate, py::arg("text"), py::arg("prompt"), py::arg("steps"), py::arg("cfg"),
           py::arg("seed"), py::arg("min_tokens"), py::arg("max_tokens"), py::arg("on_audio"));
}
