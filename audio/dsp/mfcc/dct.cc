/*
 * Copyright 2020 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */


#include "audio/dsp/mfcc/dct.h"

#include <math.h>

#if defined(__SSE2__) || defined(_M_X64) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define AUDIO_DSP_DCT_HAVE_SSE2 1
#else
#define AUDIO_DSP_DCT_HAVE_SSE2 0
#endif

#include "glog/logging.h"

#include "audio/dsp/porting.h"  // auto-added.


namespace audio_dsp {

Dct::Dct() : initialized_(false) {
}

bool Dct::Initialize(int input_length, int coefficient_count) {
  coefficient_count_ = coefficient_count;
  input_length_ = input_length;

  if (coefficient_count_ < 1) {
    LOG(ERROR) << "Coefficient count must be positive.";
    return false;
  }

  if (input_length < 1) {
    LOG(ERROR) << "Input length must be positive.";
    return false;
  }

  if (coefficient_count_ > input_length_) {
    LOG(ERROR) << "Coefficient count must be less than or equal to "
               << "input length.";
    return false;
  }

  const int num_blocks4 = coefficient_count_ / 4;
  const int packed_rows = num_blocks4 * 4;
  const int tail_rows = coefficient_count_ - packed_rows;
  cosines_packed_.resize(static_cast<size_t>(packed_rows) * input_length_);
  cosines_tail_.resize(static_cast<size_t>(tail_rows) * input_length_);

  double fnorm = sqrt(2.0 / input_length_);
  double arg = M_PI / input_length_;
  for (int b = 0; b < num_blocks4; ++b) {
    double* dst =
        cosines_packed_.data() + static_cast<size_t>(b) * 4 * input_length_;
    const int base_row = b * 4;
    for (int j = 0; j < input_length_; ++j) {
      const double jp = j + 0.5;
      dst[4 * j + 0] = fnorm * cos((base_row + 0) * arg * jp);
      dst[4 * j + 1] = fnorm * cos((base_row + 1) * arg * jp);
      dst[4 * j + 2] = fnorm * cos((base_row + 2) * arg * jp);
      dst[4 * j + 3] = fnorm * cos((base_row + 3) * arg * jp);
    }
  }
  for (int r = 0; r < tail_rows; ++r) {
    double* dst = cosines_tail_.data() + static_cast<size_t>(r) * input_length_;
    const int row = packed_rows + r;
    for (int j = 0; j < input_length_; ++j) {
      dst[j] = fnorm * cos(row * arg * (j + 0.5));
    }
  }
  initialized_ = true;
  return true;
}

void Dct::Compute(const std::vector<double> &input,
                  std::vector<double> *output) const {
  if (!initialized_) {
    LOG(ERROR) << "DCT not initialized.";
    return;
  }

  output->resize(coefficient_count_);
  int length = input.size();
  if (length > input_length_) {
    length = input_length_;
  }

  const double* in = input.data();
  double* out = output->data();
  const int num_blocks4 = coefficient_count_ / 4;
  const int packed_rows = num_blocks4 * 4;
  const int tail_rows = coefficient_count_ - packed_rows;

  for (int b = 0; b < num_blocks4; ++b) {
    const double* c =
        cosines_packed_.data() + static_cast<size_t>(b) * 4 * input_length_;
#if AUDIO_DSP_DCT_HAVE_SSE2
    __m128d s01 = _mm_setzero_pd();
    __m128d s23 = _mm_setzero_pd();
    for (int j = 0; j < length; ++j) {
      const __m128d x = _mm_set1_pd(in[j]);
      s01 = _mm_add_pd(s01, _mm_mul_pd(_mm_loadu_pd(c), x));
      s23 = _mm_add_pd(s23, _mm_mul_pd(_mm_loadu_pd(c + 2), x));
      c += 4;
    }
    _mm_storeu_pd(out + b * 4, s01);
    _mm_storeu_pd(out + b * 4 + 2, s23);
#else
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (int j = 0; j < length; ++j) {
      const double x = in[j];
      s0 += c[0] * x;
      s1 += c[1] * x;
      s2 += c[2] * x;
      s3 += c[3] * x;
      c += 4;
    }
    out[b * 4 + 0] = s0;
    out[b * 4 + 1] = s1;
    out[b * 4 + 2] = s2;
    out[b * 4 + 3] = s3;
#endif
  }

  for (int r = 0; r < tail_rows; ++r) {
    const double* c =
        cosines_tail_.data() + static_cast<size_t>(r) * input_length_;
    double sum = 0.0;
    for (int j = 0; j < length; ++j) {
      sum += c[j] * in[j];
    }
    out[packed_rows + r] = sum;
  }
}

}  // namespace audio_dsp
