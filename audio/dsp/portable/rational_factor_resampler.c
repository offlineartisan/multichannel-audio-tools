/*
 * Copyright 2020-2021 Google LLC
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

#include "audio/dsp/portable/rational_factor_resampler.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define RATIONAL_RESAMPLER_HAVE_SSE2 1
#else
#define RATIONAL_RESAMPLER_HAVE_SSE2 0
#endif

#include "audio/dsp/portable/rational_factor_resampler_kernel.h"

const RationalFactorResamplerOptions kRationalFactorResamplerDefaultOptions = {
  /*max_denominator=*/1000,
  /*rational_approximation_options=*/NULL,
  /*filter_radius_factor=*/5.0f,
  /*cutoff_proportion=*/0.9f,
  /*kaiser_beta=*/5.658f,
};

struct RationalFactorResampler {
  /* Buffer of delayed input samples with capacity for num_taps samples. When
   * calling to ProcessSamples(), unconsumed input samples are stored in this
   * buffer so that they are available in the next call to ProcessSamples().
   */
  float* delayed_input;
  /* Polyphase filters in tap-major cycle-step order so 4 or 8 consecutive
   * output samples read contiguous filter coefficients per tap:
   * `filters[k * filter_stride + s]` is tap `k` (stored backward for dot
   * product) for cycle step `s` (where phase = (s * phase_step) % D).
   * Columns `D .. D + 6` replicate columns `0 .. 6` for wrap-free 8-wide loads.
   */
  float* filters;
  int filter_stride;
  /* Output buffer. Its capacity is large enough to hold the output from
   * resampling an input with size up to max(max_input_size, FlushSize).
   */
  float* output;
  /* Number of samples currently in the `delayed_input` buffer. */
  int delayed_input_size;
  /* Number of taps in each filter phase. */
  int num_taps;
  /* Radius of the filters in units of input samples. */
  int radius;
  /* Max supported input size in calls to ProcessSamples(). */
  int max_input_size;
  /* The rational approximating the requested resampling factor,
   *
   *   factor_numerator / factor_denominator
   *   ~= input_sample_rate_hz / output_sample_rate_hz,
   *
   * where factor_denominator is also the number of filter phases.
   */
  int factor_numerator;
  int factor_denominator;
  /* Equal to floor(factor_numerator / factor_denominator). */
  int factor_floor;
  /* Phase step between successive output samples, equal to
   * factor_numerator % factor_denominator.
   */
  int phase_step;
  int phase;
  /* Cycle step index in [0, factor_denominator) satisfying
   * `phase == (cycle_step * phase_step) % factor_denominator`.
   */
  int cycle_step;
};

RationalFactorResampler* RationalFactorResamplerMake(
    float input_sample_rate_hz,
    float output_sample_rate_hz,
    int max_input_size,
    const RationalFactorResamplerOptions* options) {
  if (!options) { options = &kRationalFactorResamplerDefaultOptions; }
  RationalFactorResamplerKernel kernel;
  if (!RationalFactorResamplerKernelInit(
          &kernel, input_sample_rate_hz, output_sample_rate_hz,
          /*filter_radius_factor=*/options->filter_radius_factor,
          /*cutoff_proportion=*/options->cutoff_proportion,
          /*kaiser_beta=*/options->kaiser_beta) ||
      max_input_size <= 0 ||
      options->max_denominator <= 0) {
    return NULL;
  }

  const int radius = (int) ceil(kernel.radius);
  /* We create the polyphase filters h_p by sampling the kernel h(x) as
   *
   *   h_p[k] := h(p/b + k),  p = 0, 1, ..., b - 1,
   *
   * as described in the .h file. Since h(x) is nonzero for |x| <= radius,
   * h_p[k] is nonzero when |p/b + k| <= radius, or
   *
   *   -radius - p/b <= k <= radius - p/b.
   *
   * Independently of p, the nonzero support of h_p[k] is within
   *
   *   -radius - (b - 1)/b <= k <= radius.
   *
   * Since k and radius are integers, we can round the lower bound up to
   * conclude the nonzero support is within |k| <= radius. Therefore, we sample
   * h(p/b + k) for |k| <= radius, and the number of taps is 2 * radius + 1.
   */
  const int num_taps = 2 * radius + 1;
  /* Approximate resampling factor as a rational number, > 1 if downsampling. */
  int factor_numerator;
  int factor_denominator;
  RationalApproximation(kernel.factor,
                        options->max_denominator,
                        options->rational_approximation_options,
                        &factor_numerator,
                        &factor_denominator);
  /* For flushing, max_input_size must be at least num_taps - 1. */
  if (num_taps - 1 > max_input_size) {
    max_input_size = num_taps - 1;
  }
  /* Get the max possible output size for the given max input size. */
  const int max_output = (int) ((((int64_t) max_input_size) * factor_denominator
                                 + factor_numerator - 1) / factor_numerator);

  RationalFactorResampler* resampler = (RationalFactorResampler*) malloc(
      sizeof(RationalFactorResampler));
  if (resampler == NULL) {
    return NULL;
  }

  resampler->filters = NULL;
  resampler->delayed_input = NULL;
  resampler->output = NULL;

  const int filter_stride = factor_denominator + 7;
  /* Allocate internal buffers. */
  if (!(resampler->filters = (float*) malloc(
          sizeof(float) * filter_stride * num_taps)) ||
      !(resampler->delayed_input = (float*) malloc(sizeof(float) * num_taps)) ||
      !(resampler->output = (float*) malloc(sizeof(float) * max_output))) {
    RationalFactorResamplerFree(resampler);
    return NULL;
  }

  resampler->filter_stride = filter_stride;
  resampler->num_taps = num_taps;
  resampler->radius = radius;
  resampler->max_input_size = max_input_size;
  resampler->factor_numerator = factor_numerator;
  resampler->factor_denominator = factor_denominator;
  resampler->factor_floor =
      factor_numerator / factor_denominator; /* Integer divide. */
  resampler->phase_step = factor_numerator % factor_denominator;

  /* Compute polyphase resampling filter coefficients in cycle-step order. */
  {
    int step;
    int phase = 0;
    for (step = 0; step < factor_denominator; ++step) {
      const double offset = ((double) phase) / factor_denominator;
      int k;
      for (k = -radius; k <= radius; ++k) {
        /* Store filter backwards so that convolution becomes a dot product. */
        resampler->filters[(radius - k) * filter_stride + step] =
            (float) RationalFactorResamplerKernelEval(&kernel, offset + k);
      }
      phase += resampler->phase_step;
      if (phase >= factor_denominator) {
        phase -= factor_denominator;
      }
    }
    /* Replicate the first 7 steps at the end of each tap row for wrap-free
     * 8-wide loads across the cycle boundary.
     */
    {
      int tap;
      for (tap = 0; tap < num_taps; ++tap) {
        float* row = resampler->filters + tap * filter_stride;
        int pad;
        for (pad = 0; pad < 7; ++pad) {
          row[factor_denominator + pad] = row[pad % factor_denominator];
        }
      }
    }
  }

  RationalFactorResamplerReset(resampler);
  return resampler;
}

void RationalFactorResamplerFree(RationalFactorResampler* resampler) {
  if (resampler) {
    free(resampler->output);
    free(resampler->delayed_input);
    free(resampler->filters);
    free(resampler);
  }
}

void RationalFactorResamplerReset(RationalFactorResampler* resampler) {
  assert(resampler != NULL);
  int i;
  for (i = 0; i < resampler->radius; ++i) {
    resampler->delayed_input[i] = 0.0f;
  }

  resampler->phase = 0;
  resampler->cycle_step = 0;
  resampler->delayed_input_size = resampler->radius;
}

void RationalFactorResamplerGetRationalFactor(
    const RationalFactorResampler* resampler,
    int* factor_numerator, int* factor_denominator) {
  assert(resampler != NULL);
  assert(factor_numerator != NULL);
  assert(factor_denominator != NULL);
  *factor_numerator = resampler->factor_numerator;
  *factor_denominator = resampler->factor_denominator;
}

float* RationalFactorResamplerOutput(const RationalFactorResampler* resampler) {
  return resampler->output;
}

int RationalFactorResamplerMaxInputSize(
    const RationalFactorResampler* resampler) {
  return resampler->max_input_size;
}

int RationalFactorResamplerFlushSize(const RationalFactorResampler* resampler) {
  assert(resampler != NULL);
  /* ProcessSamples() continues until there are less than num_taps input
   * samples. By appending (num_taps - 1) zeros to the input, we gaurantee that
   * after the call to ProcessSamples(), delayed_input is only zeros.
   *
   * NOTE: For API simplicity, this flush size is intentionally constant for a
   * resampler instance. It may be larger than necessary for the current state.
   * The flushed output has up to `num_taps / factor` more zeros than necessary.
   * For common parameters and sample rates, this is 10 to 30 samples and under
   * 2 ms, short enough that simplicity outweighs this minor inefficiency.
   */
  return resampler->num_taps - 1;
}

int RationalFactorResamplerNextOutputSize(
    const RationalFactorResampler* resampler, int input_size) {
  assert(resampler != NULL);
  const int min_consumed_input =
      1 + input_size + resampler->delayed_input_size - resampler->num_taps;
  if (min_consumed_input <= 0) { return 0; }

  return (int) ((((int64_t) min_consumed_input) * resampler->factor_denominator
                 - resampler->phase + resampler->factor_numerator - 1)
                / resampler->factor_numerator);
}

int RationalFactorResamplerProcessSamples(
    RationalFactorResampler* resampler, const float* input, int input_size) {
  assert(resampler != NULL);
  assert(input != NULL);
  assert(input_size >= 0);
  assert(resampler->delayed_input_size < resampler->num_taps);
  assert(resampler->phase < resampler->factor_denominator);

  /* If input_size is too big, drop some samples from the beginning. Drops are
   * of course always bad, no matter how they are handled. The user should set
   * `max_input_size` large enough at construction to avoid drops.
   */
  const int excess_input = input_size - resampler->max_input_size;
  if (excess_input > 0) {
    /* Reset the resampler so that state before the drop does not influence
     * output produced after the drop.
     */
    RationalFactorResamplerReset(resampler);
    input += excess_input;
    input_size -= excess_input;
  }

  float* delayed_input = resampler->delayed_input;
  const int num_taps = resampler->num_taps;

  if (resampler->delayed_input_size + input_size < num_taps) {
    if (input_size > 0) {
      /* Append input to delayed_input. */
      memcpy(delayed_input + resampler->delayed_input_size,
             input, sizeof(float) * input_size);
      resampler->delayed_input_size += input_size;
    }
    return 0; /* Not enough samples available to produce any output yet. */
  }

  float* output = resampler->output;
  const int output_size =
      RationalFactorResamplerNextOutputSize(resampler, input_size);

  const float* filters = resampler->filters;
  const int filter_stride = resampler->filter_stride;
  const int factor_denominator = resampler->factor_denominator;
  const int factor_floor = resampler->factor_floor;
  const int phase_step = resampler->phase_step;
  int phase = resampler->phase;
  int step = resampler->cycle_step;

  /* Below, the position in the input is (i + phase / factor_denominator) in
   * units of input samples, with `phase` tracking the fractional part.
   */
  int i = 0;
  /* `i` is the start index for applying the filters. To stay within the
   * available `delayed_input_size + input_size` input samples, we need
   *
   *   i + num_taps - 1 < delayed_input_size + input_size,
   *
   * or equivalently i < i_end = delayed_input_size + input_size - num_taps + 1.
   */
  int i_end = resampler->delayed_input_size + input_size - num_taps + 1;
  int output_samples = 0;

  /* Process samples where the filter straddles delayed_input and input. */
  while (i < resampler->delayed_input_size && i < i_end) {
    assert(output_samples < output_size);
    const int num_state = resampler->delayed_input_size - i;
    const int num_input = num_taps - num_state;
    const float* fcol = filters + step;
    float sum = 0.0f;
    int k;
    /* Compute the dot product between `filter` and the concatenation of
     * `delayed_input[i:]` and `input[:num_input]`.
     */
    for (k = 0; k < num_state; ++k) {
      sum += fcol[k * filter_stride] * delayed_input[i + k];
    }
    for (k = 0; k < num_input; ++k) {
      sum += fcol[(num_state + k) * filter_stride] * input[k];
    }

    output[output_samples] = sum;
    ++output_samples;
    i += factor_floor;
    phase += phase_step;
    if (phase >= factor_denominator) {
      phase -= factor_denominator;
      ++i;
    }
    ++step;
    if (step == factor_denominator) {
      step = 0;
    }
  }

  if (i < resampler->delayed_input_size) {
    /* Ran out of input samples before consuming everything in
     * delayed_input_. Discard the samples of delayed_input_ that have been
     * consumed and append the input.
     */
    assert(output_samples == output_size);
    int remaining = resampler->delayed_input_size - i;
    memmove(delayed_input, delayed_input + i, sizeof(float) * remaining);
    memcpy(delayed_input + remaining, input, sizeof(float) * input_size);
    resampler->delayed_input_size += input_size - i;
    assert(resampler->delayed_input_size < resampler->num_taps);
    resampler->phase = phase;
    resampler->cycle_step = step;
    return output_size;
  }

  /* Consumed everything in delayed_input_. Now process output samples that
   * depend on only the input. Batch 8 outputs at a time (each lane keeping the
   * exact left-to-right binary32 summation order) to hide add latency and
   * exploit contiguous filter loads in tap-major cycle-step order.
   */
  i -= resampler->delayed_input_size;
  i_end -= resampler->delayed_input_size;

  while (output_samples + 8 <= output_size) {
    const int s0 = step;
    int idx[8];
    int b;
    for (b = 0; b < 8; ++b) {
      int wrap;
      idx[b] = i;
      i += factor_floor;
      phase += phase_step;
      wrap = (phase >= factor_denominator);
      phase -= wrap ? factor_denominator : 0;
      i += wrap;
    }
    step += 8;
    while (step >= factor_denominator) {
      step -= factor_denominator;
    }

    {
      const float* frow = filters + s0;
      const float* in0 = input + idx[0];
      const float* in4 = input + idx[4];
      int k;
#if RATIONAL_RESAMPLER_HAVE_SSE2
      __m128 vsum0 = _mm_setzero_ps();
      __m128 vsum1 = _mm_setzero_ps();
      if (idx[3] == idx[0] && idx[7] == idx[4]) {
        /* Upsampling fast path: 4 outputs share one input window. */
        if (idx[4] == idx[0]) {
          for (k = 0; k < num_taps; ++k) {
            const __m128 vx = _mm_set1_ps(in0[k]);
            vsum0 = _mm_add_ps(vsum0, _mm_mul_ps(_mm_loadu_ps(frow), vx));
            vsum1 = _mm_add_ps(vsum1, _mm_mul_ps(_mm_loadu_ps(frow + 4), vx));
            frow += filter_stride;
          }
        } else {
          for (k = 0; k < num_taps; ++k) {
            const __m128 vx0 = _mm_set1_ps(in0[k]);
            const __m128 vx1 = _mm_set1_ps(in4[k]);
            vsum0 = _mm_add_ps(vsum0, _mm_mul_ps(_mm_loadu_ps(frow), vx0));
            vsum1 = _mm_add_ps(vsum1, _mm_mul_ps(_mm_loadu_ps(frow + 4), vx1));
            frow += filter_stride;
          }
        }
      } else if (idx[1] == idx[0] + 1 && idx[2] == idx[0] + 2 &&
                 idx[3] == idx[0] + 3 && idx[5] == idx[4] + 1 &&
                 idx[6] == idx[4] + 2 && idx[7] == idx[4] + 3) {
        /* Near-unity stride-1 fast path (e.g. 48k <-> 44.1k): contiguous loads. */
        for (k = 0; k < num_taps; ++k) {
          vsum0 = _mm_add_ps(
              vsum0, _mm_mul_ps(_mm_loadu_ps(frow), _mm_loadu_ps(in0 + k)));
          vsum1 = _mm_add_ps(
              vsum1, _mm_mul_ps(_mm_loadu_ps(frow + 4), _mm_loadu_ps(in4 + k)));
          frow += filter_stride;
        }
      } else {
        const float* in1 = input + idx[1];
        const float* in2 = input + idx[2];
        const float* in3 = input + idx[3];
        const float* in5 = input + idx[5];
        const float* in6 = input + idx[6];
        const float* in7 = input + idx[7];
        for (k = 0; k < num_taps; ++k) {
          const __m128 vx0 = _mm_set_ps(in3[k], in2[k], in1[k], in0[k]);
          const __m128 vx1 = _mm_set_ps(in7[k], in6[k], in5[k], in4[k]);
          vsum0 = _mm_add_ps(vsum0, _mm_mul_ps(_mm_loadu_ps(frow), vx0));
          vsum1 = _mm_add_ps(vsum1, _mm_mul_ps(_mm_loadu_ps(frow + 4), vx1));
          frow += filter_stride;
        }
      }
      _mm_storeu_ps(output + output_samples, vsum0);
      _mm_storeu_ps(output + output_samples + 4, vsum1);
#else
      const float* in1 = input + idx[1];
      const float* in2 = input + idx[2];
      const float* in3 = input + idx[3];
      const float* in5 = input + idx[5];
      const float* in6 = input + idx[6];
      const float* in7 = input + idx[7];
      float s_0 = 0.0f, s_1 = 0.0f, s_2 = 0.0f, s_3 = 0.0f;
      float s_4 = 0.0f, s_5 = 0.0f, s_6 = 0.0f, s_7 = 0.0f;
      for (k = 0; k < num_taps; ++k) {
        s_0 += frow[0] * in0[k];
        s_1 += frow[1] * in1[k];
        s_2 += frow[2] * in2[k];
        s_3 += frow[3] * in3[k];
        s_4 += frow[4] * in4[k];
        s_5 += frow[5] * in5[k];
        s_6 += frow[6] * in6[k];
        s_7 += frow[7] * in7[k];
        frow += filter_stride;
      }
      output[output_samples + 0] = s_0;
      output[output_samples + 1] = s_1;
      output[output_samples + 2] = s_2;
      output[output_samples + 3] = s_3;
      output[output_samples + 4] = s_4;
      output[output_samples + 5] = s_5;
      output[output_samples + 6] = s_6;
      output[output_samples + 7] = s_7;
#endif
    }
    output_samples += 8;
  }

  while (i < i_end) {
    assert(output_samples < output_size);
    const float* fcol = filters + step;
    float sum = 0.0f;
    int k;
    for (k = 0; k < num_taps; ++k) {
      sum += fcol[k * filter_stride] * input[i + k];
    }
    output[output_samples] = sum;
    ++output_samples;
    i += factor_floor;
    phase += phase_step;
    if (phase >= factor_denominator) {
      phase -= factor_denominator;
      ++i;
    }
    ++step;
    if (step == factor_denominator) {
      step = 0;
    }
  }

  assert(output_samples == output_size);
  assert(i <= input_size);
  resampler->delayed_input_size = input_size - i;
  memcpy(delayed_input, input + i,
      sizeof(float) * resampler->delayed_input_size);
  resampler->phase = phase;
  resampler->cycle_step = step;
  return output_size;
}
