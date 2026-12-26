#pragma once
#include "strata/hy4flash_gguf/vision.hpp"

// Reuse the same projector and CPU fallback as the pack runtime.
namespace strata::hy41_flash {
using hy4_flash::ImageRope;
using hy4_flash::VisionMode;
using hy4_flash::VisionPrompt;
using hy4_flash::encode_pictures;
using hy4_flash::parse_vision_mode;
using hy4_flash::probe_vision;
}
