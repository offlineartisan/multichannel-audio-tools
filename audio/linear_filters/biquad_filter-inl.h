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

#ifndef AUDIO_LINEAR_FILTERS_BIQUAD_FILTER_INL_H_
#define AUDIO_LINEAR_FILTERS_BIQUAD_FILTER_INL_H_

#include "audio/linear_filters/biquad_filter.h"

#if defined(__SSE2__) || defined(_M_X64) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define AUDIO_LINEAR_FILTERS_BIQUAD_HAVE_SSE2 1
#else
#define AUDIO_LINEAR_FILTERS_BIQUAD_HAVE_SSE2 0
#endif

namespace linear_filters {

namespace biquad_internal {

template <typename InputScalar, typename OutputScalar, typename CoeffType,
          typename AccumType>
inline void ProcessBlockChannels(
    const InputScalar* in_data, Eigen::Index in_col_stride,
    OutputScalar* out_data, Eigen::Index out_col_stride,
    int num_channels, int num_samples,
    CoeffType b0, CoeffType b1, CoeffType b2, CoeffType a1, CoeffType a2,
    AccumType* s0, AccumType* s1) {
  if (num_channels == 1) {
    AccumType st0 = s0[0];
    AccumType st1 = s1[0];
    for (int n = 0; n < num_samples; ++n) {
      const AccumType next_state =
          static_cast<AccumType>(in_data[n * in_col_stride]) -
          (st0 * a1 + st1 * a2);
      out_data[n * out_col_stride] =
          static_cast<OutputScalar>(next_state * b0 + (st0 * b1 + st1 * b2));
      st1 = st0;
      st0 = next_state;
    }
    s0[0] = st0;
    s1[0] = st1;
    return;
  }
  for (int n = 0; n < num_samples; ++n) {
    const InputScalar* in_col = in_data + n * in_col_stride;
    OutputScalar* out_col = out_data + n * out_col_stride;
    for (int c = 0; c < num_channels; ++c) {
      const AccumType st0 = s0[c];
      const AccumType st1 = s1[c];
      const AccumType next_state =
          static_cast<AccumType>(in_col[c]) - (st0 * a1 + st1 * a2);
      out_col[c] =
          static_cast<OutputScalar>(next_state * b0 + (st0 * b1 + st1 * b2));
      s1[c] = st0;
      s0[c] = next_state;
    }
  }
}

#if AUDIO_LINEAR_FILTERS_BIQUAD_HAVE_SSE2
inline void ProcessBlockChannels(
    const float* in_data, Eigen::Index in_col_stride,
    float* out_data, Eigen::Index out_col_stride,
    int num_channels, int num_samples,
    float b0, float b1, float b2, float a1, float a2,
    float* s0, float* s1) {
  if (num_channels == 1) {
    float st0 = s0[0];
    float st1 = s1[0];
    for (int n = 0; n < num_samples; ++n) {
      const float next_state =
          in_data[n * in_col_stride] - (st0 * a1 + st1 * a2);
      out_data[n * out_col_stride] = next_state * b0 + (st0 * b1 + st1 * b2);
      st1 = st0;
      st0 = next_state;
    }
    s0[0] = st0;
    s1[0] = st1;
    return;
  }
  if (num_channels == 2) {
    float st0_0 = s0[0], st0_1 = s0[1];
    float st1_0 = s1[0], st1_1 = s1[1];
    for (int n = 0; n < num_samples; ++n) {
      const float* in_col = in_data + n * in_col_stride;
      float* out_col = out_data + n * out_col_stride;
      const float ns0 = in_col[0] - (st0_0 * a1 + st1_0 * a2);
      const float ns1 = in_col[1] - (st0_1 * a1 + st1_1 * a2);
      out_col[0] = ns0 * b0 + (st0_0 * b1 + st1_0 * b2);
      out_col[1] = ns1 * b0 + (st0_1 * b1 + st1_1 * b2);
      st1_0 = st0_0; st0_0 = ns0;
      st1_1 = st0_1; st0_1 = ns1;
    }
    s0[0] = st0_0; s0[1] = st0_1;
    s1[0] = st1_0; s1[1] = st1_1;
    return;
  }
  if (num_channels == 3) {
    float st0_0 = s0[0], st0_1 = s0[1], st0_2 = s0[2];
    float st1_0 = s1[0], st1_1 = s1[1], st1_2 = s1[2];
    for (int n = 0; n < num_samples; ++n) {
      const float* in_col = in_data + n * in_col_stride;
      float* out_col = out_data + n * out_col_stride;
      const float ns0 = in_col[0] - (st0_0 * a1 + st1_0 * a2);
      const float ns1 = in_col[1] - (st0_1 * a1 + st1_1 * a2);
      const float ns2 = in_col[2] - (st0_2 * a1 + st1_2 * a2);
      out_col[0] = ns0 * b0 + (st0_0 * b1 + st1_0 * b2);
      out_col[1] = ns1 * b0 + (st0_1 * b1 + st1_1 * b2);
      out_col[2] = ns2 * b0 + (st0_2 * b1 + st1_2 * b2);
      st1_0 = st0_0; st0_0 = ns0;
      st1_1 = st0_1; st0_1 = ns1;
      st1_2 = st0_2; st0_2 = ns2;
    }
    s0[0] = st0_0; s0[1] = st0_1; s0[2] = st0_2;
    s1[0] = st1_0; s1[1] = st1_1; s1[2] = st1_2;
    return;
  }
  const __m128 vb0 = _mm_set1_ps(b0);
  const __m128 vb1 = _mm_set1_ps(b1);
  const __m128 vb2 = _mm_set1_ps(b2);
  const __m128 va1 = _mm_set1_ps(a1);
  const __m128 va2 = _mm_set1_ps(a2);
  if (num_channels == 4) {
    __m128 vst0 = _mm_loadu_ps(s0);
    __m128 vst1 = _mm_loadu_ps(s1);
    for (int n = 0; n < num_samples; ++n) {
      const __m128 vx = _mm_loadu_ps(in_data + n * in_col_stride);
      const __m128 fb =
          _mm_add_ps(_mm_mul_ps(vst0, va1), _mm_mul_ps(vst1, va2));
      const __m128 vns = _mm_sub_ps(vx, fb);
      const __m128 ff =
          _mm_add_ps(_mm_mul_ps(vst0, vb1), _mm_mul_ps(vst1, vb2));
      const __m128 vy = _mm_add_ps(_mm_mul_ps(vns, vb0), ff);
      _mm_storeu_ps(out_data + n * out_col_stride, vy);
      vst1 = vst0;
      vst0 = vns;
    }
    _mm_storeu_ps(s0, vst0);
    _mm_storeu_ps(s1, vst1);
    return;
  }
  if (num_channels == 8) {
    __m128 vst0_a = _mm_loadu_ps(s0);
    __m128 vst1_a = _mm_loadu_ps(s1);
    __m128 vst0_b = _mm_loadu_ps(s0 + 4);
    __m128 vst1_b = _mm_loadu_ps(s1 + 4);
    for (int n = 0; n < num_samples; ++n) {
      const float* in_col = in_data + n * in_col_stride;
      float* out_col = out_data + n * out_col_stride;
      const __m128 vxa = _mm_loadu_ps(in_col);
      const __m128 vxb = _mm_loadu_ps(in_col + 4);
      const __m128 vnsa = _mm_sub_ps(
          vxa, _mm_add_ps(_mm_mul_ps(vst0_a, va1), _mm_mul_ps(vst1_a, va2)));
      const __m128 vnsb = _mm_sub_ps(
          vxb, _mm_add_ps(_mm_mul_ps(vst0_b, va1), _mm_mul_ps(vst1_b, va2)));
      const __m128 vya = _mm_add_ps(
          _mm_mul_ps(vnsa, vb0),
          _mm_add_ps(_mm_mul_ps(vst0_a, vb1), _mm_mul_ps(vst1_a, vb2)));
      const __m128 vyb = _mm_add_ps(
          _mm_mul_ps(vnsb, vb0),
          _mm_add_ps(_mm_mul_ps(vst0_b, vb1), _mm_mul_ps(vst1_b, vb2)));
      _mm_storeu_ps(out_col, vya);
      _mm_storeu_ps(out_col + 4, vyb);
      vst1_a = vst0_a; vst0_a = vnsa;
      vst1_b = vst0_b; vst0_b = vnsb;
    }
    _mm_storeu_ps(s0, vst0_a);
    _mm_storeu_ps(s1, vst1_a);
    _mm_storeu_ps(s0 + 4, vst0_b);
    _mm_storeu_ps(s1 + 4, vst1_b);
    return;
  }
  for (int n = 0; n < num_samples; ++n) {
    const float* in_col = in_data + n * in_col_stride;
    float* out_col = out_data + n * out_col_stride;
    int c = 0;
    for (; c + 3 < num_channels; c += 4) {
      const __m128 vst0 = _mm_loadu_ps(s0 + c);
      const __m128 vst1 = _mm_loadu_ps(s1 + c);
      const __m128 vx = _mm_loadu_ps(in_col + c);
      const __m128 vns = _mm_sub_ps(
          vx, _mm_add_ps(_mm_mul_ps(vst0, va1), _mm_mul_ps(vst1, va2)));
      const __m128 vy = _mm_add_ps(
          _mm_mul_ps(vns, vb0),
          _mm_add_ps(_mm_mul_ps(vst0, vb1), _mm_mul_ps(vst1, vb2)));
      _mm_storeu_ps(out_col + c, vy);
      _mm_storeu_ps(s1 + c, vst0);
      _mm_storeu_ps(s0 + c, vns);
    }
    for (; c < num_channels; ++c) {
      const float st0 = s0[c];
      const float st1 = s1[c];
      const float next_state = in_col[c] - (st0 * a1 + st1 * a2);
      out_col[c] = next_state * b0 + (st0 * b1 + st1 * b2);
      s1[c] = st0;
      s0[c] = next_state;
    }
  }
}

inline void ProcessBlockChannels(
    const double* in_data, Eigen::Index in_col_stride,
    double* out_data, Eigen::Index out_col_stride,
    int num_channels, int num_samples,
    double b0, double b1, double b2, double a1, double a2,
    double* s0, double* s1) {
  if (num_channels == 1) {
    double st0 = s0[0];
    double st1 = s1[0];
    for (int n = 0; n < num_samples; ++n) {
      const double next_state =
          in_data[n * in_col_stride] - (st0 * a1 + st1 * a2);
      out_data[n * out_col_stride] = next_state * b0 + (st0 * b1 + st1 * b2);
      st1 = st0;
      st0 = next_state;
    }
    s0[0] = st0;
    s1[0] = st1;
    return;
  }
  const __m128d vb0 = _mm_set1_pd(b0);
  const __m128d vb1 = _mm_set1_pd(b1);
  const __m128d vb2 = _mm_set1_pd(b2);
  const __m128d va1 = _mm_set1_pd(a1);
  const __m128d va2 = _mm_set1_pd(a2);
  if (num_channels == 2) {
    __m128d vst0 = _mm_loadu_pd(s0);
    __m128d vst1 = _mm_loadu_pd(s1);
    for (int n = 0; n < num_samples; ++n) {
      const __m128d vx = _mm_loadu_pd(in_data + n * in_col_stride);
      const __m128d vns = _mm_sub_pd(
          vx, _mm_add_pd(_mm_mul_pd(vst0, va1), _mm_mul_pd(vst1, va2)));
      const __m128d vy = _mm_add_pd(
          _mm_mul_pd(vns, vb0),
          _mm_add_pd(_mm_mul_pd(vst0, vb1), _mm_mul_pd(vst1, vb2)));
      _mm_storeu_pd(out_data + n * out_col_stride, vy);
      vst1 = vst0;
      vst0 = vns;
    }
    _mm_storeu_pd(s0, vst0);
    _mm_storeu_pd(s1, vst1);
    return;
  }
  if (num_channels == 4) {
    __m128d vst0_a = _mm_loadu_pd(s0);
    __m128d vst1_a = _mm_loadu_pd(s1);
    __m128d vst0_b = _mm_loadu_pd(s0 + 2);
    __m128d vst1_b = _mm_loadu_pd(s1 + 2);
    for (int n = 0; n < num_samples; ++n) {
      const double* in_col = in_data + n * in_col_stride;
      double* out_col = out_data + n * out_col_stride;
      const __m128d vxa = _mm_loadu_pd(in_col);
      const __m128d vxb = _mm_loadu_pd(in_col + 2);
      const __m128d vnsa = _mm_sub_pd(
          vxa, _mm_add_pd(_mm_mul_pd(vst0_a, va1), _mm_mul_pd(vst1_a, va2)));
      const __m128d vnsb = _mm_sub_pd(
          vxb, _mm_add_pd(_mm_mul_pd(vst0_b, va1), _mm_mul_pd(vst1_b, va2)));
      const __m128d vya = _mm_add_pd(
          _mm_mul_pd(vnsa, vb0),
          _mm_add_pd(_mm_mul_pd(vst0_a, vb1), _mm_mul_pd(vst1_a, vb2)));
      const __m128d vyb = _mm_add_pd(
          _mm_mul_pd(vnsb, vb0),
          _mm_add_pd(_mm_mul_pd(vst0_b, vb1), _mm_mul_pd(vst1_b, vb2)));
      _mm_storeu_pd(out_col, vya);
      _mm_storeu_pd(out_col + 2, vyb);
      vst1_a = vst0_a; vst0_a = vnsa;
      vst1_b = vst0_b; vst0_b = vnsb;
    }
    _mm_storeu_pd(s0, vst0_a);
    _mm_storeu_pd(s1, vst1_a);
    _mm_storeu_pd(s0 + 2, vst0_b);
    _mm_storeu_pd(s1 + 2, vst1_b);
    return;
  }
  for (int n = 0; n < num_samples; ++n) {
    const double* in_col = in_data + n * in_col_stride;
    double* out_col = out_data + n * out_col_stride;
    int c = 0;
    for (; c + 1 < num_channels; c += 2) {
      const __m128d vst0 = _mm_loadu_pd(s0 + c);
      const __m128d vst1 = _mm_loadu_pd(s1 + c);
      const __m128d vx = _mm_loadu_pd(in_col + c);
      const __m128d vns = _mm_sub_pd(
          vx, _mm_add_pd(_mm_mul_pd(vst0, va1), _mm_mul_pd(vst1, va2)));
      const __m128d vy = _mm_add_pd(
          _mm_mul_pd(vns, vb0),
          _mm_add_pd(_mm_mul_pd(vst0, vb1), _mm_mul_pd(vst1, vb2)));
      _mm_storeu_pd(out_col + c, vy);
      _mm_storeu_pd(s1 + c, vst0);
      _mm_storeu_pd(s0 + c, vns);
    }
    for (; c < num_channels; ++c) {
      const double st0 = s0[c];
      const double st1 = s1[c];
      const double next_state = in_col[c] - (st0 * a1 + st1 * a2);
      out_col[c] = next_state * b0 + (st0 * b1 + st1 * b2);
      s1[c] = st0;
      s0[c] = next_state;
    }
  }
}
#endif  // AUDIO_LINEAR_FILTERS_BIQUAD_HAVE_SSE2

}  // namespace biquad_internal

template <typename _SampleType>
void BiquadFilter<_SampleType>::Init(
    int num_channels, const BiquadFilterCoefficients& coeffs) {
  if (kNumChannelsAtCompileTime == Eigen::Dynamic) {
    CHECK_GE(num_channels, 1);
  } else {
    CHECK_EQ(num_channels, kNumChannelsAtCompileTime);
  }
  CHECK_NE(coeffs.a[0], 0.0) << "Filter coefficient a0 cannot be zero.";
  num_channels_ = num_channels;
  // Scale the coefficients by 1 / filter_coeff_a[0].
  double scale = 1.0 / coeffs.a[0];
  feedforward0_ = scale * coeffs.b[0];
  feedforward12_ << scale * coeffs.b[1], scale * coeffs.b[2];
  feedback12_ << scale * coeffs.a[1], scale * coeffs.a[2];
  // state_ is a 2-sample sliding buffer holding the last two time steps of
  // filter state s[n - 1] and s[n - 2].
  Reset();
}

template <typename _SampleType>
template <typename InputType>
void BiquadFilter<_SampleType>::SetSteadyStateCondition(
    const InputType& initial_value) {
  // To get the correct state, we use the formulae for the sample updates
  //   s[n] = x[n] - a1 * s[n - 1] - a2 * s[n - 2] and
  //   y[n] = b0 * s[n] + b1 * s[n - 1] + b2 * s[n - 2]
  // and note that at steady state for a DC input, s[n - 1] = s[n - 2] := s.
  // Noting that the feedforward update does not change the state, this gives us
  //   s = x[n] - a1 * s - a2 * s
  // which is equivalent to
  //   s = x[n] / (1 + a1 + a2).
  Eigen::Matrix<AccumType, Eigen::Dynamic, 1> initial =
      Traits::AsEigenArray(initial_value / (feedback12_.sum() + 1))
      .template cast<AccumType>();
  state_.col(0) = initial;
  state_.col(1) = initial;
}

template <typename _SampleType>
void BiquadFilter<_SampleType>::Reset() {
  CHECK_GE(num_channels_, 1) << "Reset() called before Init().";
  state_ = Traits::BiquadStateType::Zero(num_channels_, 2);
}

template <typename _SampleType>
template <typename InputType, typename OutputType>
void BiquadFilter<_SampleType>::ProcessBlockImpl(
    const InputType& input, OutputType* output, std::false_type) {
  DCHECK(output != nullptr);
  DCHECK_EQ(num_channels_, 1);
  const int num_samples = static_cast<int>(input.size());
  output->resize(num_samples);
  const CoefficientType b0 = feedforward0_;
  const CoefficientType b1 = feedforward12_[0];
  const CoefficientType b2 = feedforward12_[1];
  const CoefficientType a1 = feedback12_[0];
  const CoefficientType a2 = feedback12_[1];
  AccumType st0 = state_(0, 0);
  AccumType st1 = state_(0, 1);
  for (int n = 0; n < num_samples; ++n) {
    const AccumType next_state =
        static_cast<AccumType>(input[n]) - (st0 * a1 + st1 * a2);
    (*output)[n] = next_state * b0 + (st0 * b1 + st1 * b2);
    st1 = st0;
    st0 = next_state;
  }
  state_(0, 0) = st0;
  state_(0, 1) = st1;
}

template <typename _SampleType>
template <typename InputType, typename OutputType>
void BiquadFilter<_SampleType>::ProcessBlockImpl(
    const InputType& input, OutputType* output, std::true_type) {
  CHECK_EQ(num_channels_, input.rows());
  DCHECK(output != nullptr);
  const int num_samples = static_cast<int>(input.cols());
  output->resize(input.rows(), num_samples);
  if (num_channels_ > 1) {
    CHECK_EQ(input.innerStride(), 1)
        << "Cannot operate on map with inner stride.";
    CHECK_EQ(output->innerStride(), 1)
        << "Cannot operate on map with inner stride.";
  }
  if (num_samples == 0) {
    return;
  }
  biquad_internal::ProcessBlockChannels(
      input.data(), input.colStride(), output->data(), output->colStride(),
      num_channels_, num_samples, feedforward0_, feedforward12_[0],
      feedforward12_[1], feedback12_[0], feedback12_[1],
      state_.data(), state_.data() + num_channels_);
}

template <typename _SampleType>
template <typename InputType, typename OutputType>
void BiquadFilter<_SampleType>::ProcessSample(const InputType& input,
                                              OutputType* output) {
  // Let x[n] denote the input, y[n] the output, and s[n] the filter state.
  // The biquad filter is updated according to direct form 2 structure as
  //   s[n] = x[n] - a1 * s[n - 1] - a2 * s[n - 2],
  //   y[n] = b0 * s[n] + b1 * s[n - 1] + b2 * s[n - 2].
  // [The above formulas assume that the filter coefficients have been
  // normalized such that a0 = 1, which is done in Init().] The state_ array
  // is a 2-sample sliding buffer to record the previous states s[n - 1] and
  // s[n - 2].

  using InputScalarType = typename Traits::template
      GetScalarType<InputType>::Type;
  using OutputScalarType = typename Traits::template
      GetScalarType<OutputType>::Type;
  constexpr int kFixedNumChannels =
      Traits::template GetFixedNumChannels<InputType, OutputType>();
  DCHECK_GE(num_channels_, 1) << "ProcessSample() called before Init().";
  DCHECK(output != nullptr);

  // state_.col(0) is s[n - 1] and state_.col(1) is s[n - 2].
  // Correspondingly, feedforward12_ is the column vector (b1, b2); the
  // matrix-vector product state_ * feedforward12_ computes
  // s[n - 1] * b1 + s[n - 2] * b2.
  // Similarly, feedback12_ is the column vector (a1, a2).

  // The compiler should optimize away this if statement at compile time.
  if (kFixedNumChannels == Eigen::Dynamic) {
    // When the number of channels is determined dynamically at run time, loop
    // over the channels. This tends to be faster than vectorizing over the
    // channels with Eigen.
    DCHECK_EQ(Traits::AsEigenArray(input).rows(), num_channels_);
    Traits::AsMutableEigenArray(output)->resize(num_channels_);
    DCHECK_EQ(Traits::AsEigenArray(input).innerStride(), 1)
        << "Cannot operate on map with inner stride.";
    DCHECK_EQ(Traits::AsMutableEigenArray(output)->innerStride(), 1)
        << "Cannot operate on map with inner stride.";

    const InputScalarType* input_data = Traits::GetData(input);
    OutputScalarType* output_data = Traits::GetMutableData(output);
    for (int channel = 0; channel < num_channels_; ++channel) {
      // Compute the next state s[n] = x[n] - a1 * s[n - 1] - a2 * s[n - 2].
      const AccumType next_state = input_data[channel] -
          (state_.row(channel) * feedback12_)[0];
      // Compute the output y[n] = b0 * s[n] + b1 * s[n - 1] + b2 * s[n - 2].
      output_data[channel] = next_state * feedforward0_ +
          (state_.row(channel) * feedforward12_)[0];
      // Update state by sliding.
      state_(channel, 1) = state_(channel, 0);
      state_(channel, 0) = next_state;
    }
  } else if (kFixedNumChannels == 1) {
    // Optimize the known-single-channel case; 0 index optimization, no loop.
    DCHECK_EQ(Traits::AsEigenArray(input).rows(), 1);
    Traits::AsMutableEigenArray(output)->resize(1);
    const InputScalarType* input_data = Traits::GetData(input);
    OutputScalarType* output_data = Traits::GetMutableData(output);
    constexpr int channel = 0;
    // Compute the next state s[n] = x[n] - a1 * s[n - 1] - a2 * s[n - 2].
    const AccumType next_state = input_data[channel] -
        (state_.row(channel) * feedback12_)[0];
    // Compute the output y[n] = b0 * s[n] + b1 * s[n - 1] + b2 * s[n - 2].
    output_data[channel] = next_state * feedforward0_ +
        (state_.row(channel) * feedforward12_)[0];
    // Update state by sliding.
    state_(channel, 1) = state_(channel, 0);
    state_(channel, 0) = next_state;
  } else {
    // When the number of channels is fixed at compile time, it is advantageous
    // to vectorize over channels with Eigen. Particularly, we leverage Eigen's
    // fast matrix-vector multiplication for parts of this computation.
    DCHECK_EQ(num_channels_, kFixedNumChannels);
    DCHECK_EQ(Traits::AsEigenArray(input).rows(), kFixedNumChannels);
    // Map state_ with fixed rows. Mapping is Aligned only if state_ is
    // "fixed-sized vectorizable," meaning its size is a multiple of 16 bytes.
    DCHECK_EQ(Traits::AsEigenArray(input).innerStride(), 1)
        << "Cannot operate on map with inner stride.";
    DCHECK_EQ(Traits::AsMutableEigenArray(output)->innerStride(), 1)
        << "Cannot operate on map with inner stride.";

    Eigen::Map<Eigen::Matrix<AccumType, kFixedNumChannels, 2>,
        ((sizeof(AccumType) * kFixedNumChannels * 2) % 16 == 0)
        ? Eigen::Aligned : Eigen::Unaligned> state_map(
            state_.data(), kFixedNumChannels, 2);
    Eigen::Matrix<AccumType, kFixedNumChannels, 1> next_state(
        kFixedNumChannels);

    // Compute the next state s[n] = x[n] - a1 * s[n - 1] - a2 * s[n - 2].
    next_state.noalias() =
        Traits::AsEigenArray(input).matrix().template cast<AccumType>() -
        state_map * feedback12_;
    // Compute the output y[n] = b0 * s[n] + b1 * s[n - 1] + b2 * s[n - 2].
    Traits::AsMutableEigenArray(output)->matrix().noalias() =
        (next_state * feedforward0_ +
        state_map * feedforward12_).template cast<OutputScalarType>();
    // Update state by sliding.
    state_map.col(1) = state_map.col(0);
    state_map.col(0) = next_state;
  }
}


template <typename _SampleType>
void BiquadFilterCascade<_SampleType>::Init(
    int num_channels, const BiquadFilterCascadeCoefficients& all_coefficients) {
  DCHECK_GE(num_channels, 1);
  DCHECK_GE(all_coefficients.coeffs.size(), 1);
  num_channels_ = num_channels;
  filters_.resize(all_coefficients.coeffs.size());
  for (int i = 0; i < filters_.size(); ++i) {
    filters_[i].Init(num_channels_, all_coefficients.coeffs[i]);
  }
}

template <typename _SampleType>
void BiquadFilterCascade<_SampleType>::Reset() {
  for (auto& filter : filters_) {
    filter.Reset();
  }
}

template <typename _SampleType>
template <typename InputType, typename OutputType>
void BiquadFilterCascade<_SampleType>::ProcessBlock(const InputType& input,
                                             OutputType* output) {
  DCHECK_GE(num_channels_, 1);
  filters_[0].ProcessBlock(input, output);
  const int filters_size = filters_.size();
  for (int i = 1; i < filters_size; ++i) {
    filters_[i].ProcessBlock(*output, output);
  }
}

template <typename _SampleType>
template <typename InputType, typename OutputType>
void BiquadFilterCascade<_SampleType>::ProcessSample(const InputType& input,
                                              OutputType* output) {
  DCHECK_GE(num_channels_, 1);
  filters_[0].ProcessSample(input, output);
  const int filters_size = filters_.size();
  for (int i = 1; i < filters_size; ++i) {
    filters_[i].ProcessSample(*output, output);
  }
}

}  // namespace linear_filters

#endif  // AUDIO_LINEAR_FILTERS_BIQUAD_FILTER_INL_H_
