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


#include "audio/dsp/spectrogram/spectrogram.h"

#include <algorithm>
#include <cstring>
#include <math.h>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

#include "audio/dsp/number_util.h"
#include "audio/dsp/window_functions.h"

#include "audio/dsp/porting.h"  // auto-added.


namespace audio_dsp {

using std::complex;

namespace {

#if defined(__SSE2__)
inline void StoreTwoMagnitudes(double* out, __m128d sum) {
  _mm_storeu_pd(out, sum);
}

inline void StoreTwoMagnitudes(float* out, __m128d sum) {
  const __m128 f = _mm_cvtpd_ps(sum);
  double bits;
  _mm_storel_pd(&bits, _mm_castps_pd(f));
  std::memcpy(out, &bits, sizeof(bits));
}
#endif

}  // namespace

bool Spectrogram::ResetSampleBuffer() {
  input_queue_.clear();
  input_queue_.reserve(window_length_);
  samples_to_next_step_ = window_length_;
  return true;
}

bool Spectrogram::Initialize(int window_length, int step_length) {
  std::vector<double> window;
  HannWindow().GetPeriodicSamples(window_length, &window);
  return Initialize(window, step_length);
}

bool Spectrogram::Initialize(const std::vector<double>& window,
                             int step_length) {
  window_length_ = window.size();
  window_ = window;  // Copy window.
  if (window_length_ < 2) {
    LOG(ERROR) << "Window length too short.";
    initialized_ = false;
    return false;
  }

  step_length_ = step_length;
  if (step_length_ < 1) {
    LOG(ERROR) << "Step length must be positive.";
    initialized_ = false;
    return false;
  }

  fft_length_ = NextPowerOfTwo(window_length_);
  CHECK(fft_length_ >= window_length_);
  output_frequency_channels_ = 1 + fft_length_ / 2;

  // Allocate 2 more than what rdft needs, so we can rationalize the layout.
  fft_input_output_.assign(fft_length_ + 2, 0.0);

  int half_fft_length = fft_length_ / 2;
  fft_double_working_area_.assign(half_fft_length, 0.0);
  fft_integer_working_area_.assign(2 + static_cast<int>(sqrt(half_fft_length)),
                                   0);
  ResetSampleBuffer();
  initialized_ = true;
  return true;
}

template <class InputSample, class OutputSample>
bool Spectrogram::ComputeComplexSpectrogram(
    const std::vector<InputSample>& input,
    std::vector<std::vector<complex<OutputSample>>>* output) {
  if (!initialized_) {
    LOG(ERROR) << "ComputeComplexSpectrogram() called before successful call "
               << "to Initialize().";
    return false;
  }
  CHECK(output);
  const int input_size = static_cast<int>(input.size());
  if (input_size < samples_to_next_step_) {
    output->clear();
    UpdateInputQueue(input.data(), input_size);
    samples_to_next_step_ -= input_size;
    return true;
  }
  const int num_frames = 1 + (input_size - samples_to_next_step_) / step_length_;
  output->resize(num_frames);
  const InputSample* input_data = input.data();
  const double* fft_io = fft_input_output_.data();
  int end_pos = samples_to_next_step_;
  for (int f = 0; f < num_frames; ++f, end_pos += step_length_) {
    WindowAndProcessFFT(input_data, end_pos);
    auto& spectrogram_slice = (*output)[f];
    spectrogram_slice.resize(output_frequency_channels_);
    complex<OutputSample>* out_ptr = spectrogram_slice.data();
    for (int i = 0; i < output_frequency_channels_; ++i) {
      // This will convert double to float if it needs to.
      out_ptr[i] = complex<OutputSample>(fft_io[2 * i], fft_io[2 * i + 1]);
    }
  }
  const int tail = input_size - (end_pos - step_length_);
  samples_to_next_step_ = step_length_ - tail;
  UpdateInputQueue(input_data, input_size);
  return true;
}

// Instantiate the templated functions four ways.

// This is problematic because of the disconnect between the instantiation of
// template in the client code and here; it might be preferable to have this
// code somehow included in the header used by client code, but that would end
// up dragging in most of the code in this file. This setup works (for now?).

template
bool Spectrogram::ComputeComplexSpectrogram(
    const vector<float>& input, vector<vector<complex<float>>>*);
template
bool Spectrogram::ComputeComplexSpectrogram(
    const vector<double>& input, vector<vector<complex<float>>>*);
template
bool Spectrogram::ComputeComplexSpectrogram(
    const vector<float>& input, vector<vector<complex<double>>>*);
template
bool Spectrogram::ComputeComplexSpectrogram(
    const vector<double>& input, vector<vector<complex<double>>>*);

template <class InputSample, class OutputSample>
bool Spectrogram::ComputeSquaredMagnitudeSpectrogram(
    const std::vector<InputSample>& input,
    std::vector<std::vector<OutputSample>>* output) {
  if (!initialized_) {
    LOG(ERROR) << "ComputeSquaredMagnitudeSpectrogram() called before "
               << "successful call to Initialize().";
    return false;
  }
  CHECK(output);
  const int input_size = static_cast<int>(input.size());
  if (input_size < samples_to_next_step_) {
    output->clear();
    UpdateInputQueue(input.data(), input_size);
    samples_to_next_step_ -= input_size;
    return true;
  }
  const int num_frames = 1 + (input_size - samples_to_next_step_) / step_length_;
  output->resize(num_frames);
  const InputSample* input_data = input.data();
  const double* fft_io = fft_input_output_.data();
  int end_pos = samples_to_next_step_;
  for (int f = 0; f < num_frames; ++f, end_pos += step_length_) {
    WindowAndProcessFFT(input_data, end_pos);
    auto& spectrogram_slice = (*output)[f];
    spectrogram_slice.resize(output_frequency_channels_);
    OutputSample* out_ptr = spectrogram_slice.data();
    int i = 0;
#if defined(__SSE2__)
    for (; i + 1 < output_frequency_channels_; i += 2) {
      const __m128d c0 = _mm_loadu_pd(fft_io + 2 * i);
      const __m128d c1 = _mm_loadu_pd(fft_io + 2 * i + 2);
      const __m128d sq0 = _mm_mul_pd(c0, c0);
      const __m128d sq1 = _mm_mul_pd(c1, c1);
      const __m128d sum = _mm_add_pd(_mm_unpacklo_pd(sq0, sq1),
                                     _mm_unpackhi_pd(sq0, sq1));
      StoreTwoMagnitudes(out_ptr + i, sum);
    }
#endif
    for (; i < output_frequency_channels_; ++i) {
      const double re = fft_io[2 * i];
      const double im = fft_io[2 * i + 1];
      out_ptr[i] = re * re + im * im;
    }
  }
  const int tail = input_size - (end_pos - step_length_);
  samples_to_next_step_ = step_length_ - tail;
  UpdateInputQueue(input_data, input_size);
  return true;
}

template
bool Spectrogram::ComputeSquaredMagnitudeSpectrogram(
    const vector<float>& input, vector<vector<float>>*);
template
bool Spectrogram::ComputeSquaredMagnitudeSpectrogram(
    const vector<double>& input, vector<vector<float>>*);
template
bool Spectrogram::ComputeSquaredMagnitudeSpectrogram(
    const vector<float>& input, vector<vector<double>>*);
template
bool Spectrogram::ComputeSquaredMagnitudeSpectrogram(
    const vector<double>& input, vector<vector<double>>*);

// Add wrappers to provide a single ComputeSpectrogram function that selects
// the Complex or SquaredMagnitude versions based on the output pointer type.
template <class InputSample, class OutputSample>
bool Spectrogram::ComputeSpectrogram(
    const std::vector<InputSample>& input,
    std::vector<std::vector<std::complex<OutputSample>>>* output) {
  return Spectrogram::ComputeComplexSpectrogram(input, output);
}

template <class InputSample, class OutputSample>
bool Spectrogram::ComputeSpectrogram(
    const std::vector<InputSample>& input,
    std::vector<std::vector<OutputSample>>* output) {
  return Spectrogram::ComputeSquaredMagnitudeSpectrogram(input, output);
}

template
bool Spectrogram::ComputeSpectrogram(
    const vector<float>& input, vector<vector<complex<float>>>*);
template
bool Spectrogram::ComputeSpectrogram(
    const vector<double>& input, vector<vector<complex<float>>>*);
template
bool Spectrogram::ComputeSpectrogram(
    const vector<float>& input, vector<vector<complex<double>>>*);
template
bool Spectrogram::ComputeSpectrogram(
    const vector<double>& input, vector<vector<complex<double>>>*);

template
bool Spectrogram::ComputeSpectrogram(
    const vector<float>& input, vector<vector<float>>*);
template
bool Spectrogram::ComputeSpectrogram(
    const vector<double>& input, vector<vector<float>>*);
template
bool Spectrogram::ComputeSpectrogram(
    const vector<float>& input, vector<vector<double>>*);
template
bool Spectrogram::ComputeSpectrogram(
    const vector<double>& input, vector<vector<double>>*);

// Window samples ending at input[end_pos] directly into fft_input_output_ and
// execute the real FFT. Interior frames read straight from `input` without
// copying through input_queue_.
template <class InputSample>
void Spectrogram::WindowAndProcessFFT(const InputSample* input, int end_pos) {
  double* fft_io = fft_input_output_.data();
  const double* win = window_.data();
  if (end_pos >= window_length_) {
    const InputSample* src = input + (end_pos - window_length_);
    for (int j = 0; j < window_length_; ++j) {
      fft_io[j] = static_cast<double>(src[j]) * win[j];
    }
  } else {
    const int from_queue = window_length_ - end_pos;
    DCHECK_GE(static_cast<int>(input_queue_.size()), from_queue);
    const double* q_src =
        input_queue_.data() + (input_queue_.size() - from_queue);
    for (int j = 0; j < from_queue; ++j) {
      fft_io[j] = q_src[j] * win[j];
    }
    for (int j = 0; j < end_pos; ++j) {
      fft_io[from_queue + j] = static_cast<double>(input[j]) * win[from_queue + j];
    }
  }
  ProcessCoreFFT();
}

template <class InputSample>
void Spectrogram::UpdateInputQueue(const InputSample* input, int count) {
  if (count <= 0) return;
  if (count >= window_length_) {
    input_queue_.resize(window_length_);
    const InputSample* src = input + (count - window_length_);
    double* dst = input_queue_.data();
    for (int i = 0; i < window_length_; ++i) {
      dst[i] = static_cast<double>(src[i]);
    }
    return;
  }
  const int old_size = static_cast<int>(input_queue_.size());
  const int new_total = old_size + count;
  if (new_total <= window_length_) {
    input_queue_.resize(new_total);
    double* dst = input_queue_.data() + old_size;
    for (int i = 0; i < count; ++i) {
      dst[i] = static_cast<double>(input[i]);
    }
  } else {
    const int keep = window_length_ - count;
    double* dst = input_queue_.data();
    if (keep > 0) {
      std::memmove(dst, dst + (old_size - keep),
                   static_cast<size_t>(keep) * sizeof(double));
    }
    input_queue_.resize(window_length_);
    dst = input_queue_.data() + keep;
    for (int i = 0; i < count; ++i) {
      dst[i] = static_cast<double>(input[i]);
    }
  }
}

void Spectrogram::ProcessCoreFFT() {
  double* fft_io = fft_input_output_.data();
  // Zero-pad the rest of the input buffer.
  std::fill_n(fft_io + window_length_, fft_length_ - window_length_, 0.0);
  const int kForwardFFT = 1;  // 1 means forward; -1 reverse.
  // This real FFT is a fair amount faster than using cdft here.
  rdft(fft_length_,
       kForwardFFT,
       fft_io,
       fft_integer_working_area_.data(),
       fft_double_working_area_.data());
  // Make rdft result look like cdft result;
  // unpack the last real value from the first position's imag slot.
  fft_io[fft_length_] = fft_io[1];
  fft_io[fft_length_ + 1] = 0;
  fft_io[1] = 0;
}

}  // namespace audio_dsp
