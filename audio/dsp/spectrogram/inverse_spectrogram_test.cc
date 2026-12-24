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

#include "audio/dsp/spectrogram/inverse_spectrogram.h"

#include <cmath>
#include <complex>
#include <vector>

#include "audio/dsp/spectrogram/spectrogram.h"
#include "gtest/gtest.h"

namespace audio_dsp {
namespace {

TEST(InverseSpectrogramTest, FlushPreservesSynthesisWindowAndFrameSize) {
  constexpr int kWindowLength = 400;  // Non-power-of-two; fft_length = 512.
  constexpr int kStepLength = 160;
  constexpr int kNumSamples = 1600;

  Spectrogram spec;
  ASSERT_TRUE(spec.Initialize(kWindowLength, kStepLength));

  std::vector<double> input(kNumSamples);
  for (int i = 0; i < kNumSamples; ++i) {
    input[i] = std::sin(0.07 * i) + 0.35 * std::cos(0.19 * i);
  }

  std::vector<std::vector<std::complex<double>>> stft;
  ASSERT_TRUE(spec.ComputeComplexSpectrogram(input, &stft));
  ASSERT_GT(stft.size(), 2u);

  const std::vector<double> synth_window =
      InverseSpectrogram::GenerateSynthesisWindow(spec.GetWindow(), kStepLength);

  InverseSpectrogram inv;
  ASSERT_TRUE(inv.Initialize(synth_window, kStepLength));

  std::vector<double> out1, flush1;
  ASSERT_TRUE(inv.Process(stft, &out1));
  ASSERT_TRUE(inv.Flush(&flush1));

  // Second pass after Flush() must reconstruct the exact same waveform and
  // flush tail length (kWindowLength - kStepLength = 240, not 512 - 160 = 352).
  std::vector<double> out2, flush2;
  ASSERT_TRUE(inv.Process(stft, &out2));
  ASSERT_TRUE(inv.Flush(&flush2));

  ASSERT_EQ(out2.size(), out1.size());
  for (size_t i = 0; i < out1.size(); ++i) {
    EXPECT_NEAR(out2[i], out1[i], 1e-12) << "mismatch at sample " << i;
  }
  ASSERT_EQ(flush2.size(), flush1.size());
  for (size_t i = 0; i < flush1.size(); ++i) {
    EXPECT_NEAR(flush2[i], flush1[i], 1e-12) << "flush mismatch at " << i;
  }
}

TEST(InverseSpectrogramTest, FlushAllowsNullOutputPointer) {
  std::vector<double> window(16, 1.0);
  InverseSpectrogram inv;
  ASSERT_TRUE(inv.Initialize(window, 8));
  EXPECT_TRUE(inv.Flush<double>(nullptr));
}

}  // namespace
}  // namespace audio_dsp
