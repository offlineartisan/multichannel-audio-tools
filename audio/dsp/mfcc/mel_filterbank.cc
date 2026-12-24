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

// This code resamples the FFT bins, and smooths then with triangle-shaped
// weights to create a mel-frequency filter bank. For filter i centered at f_i,
// there is a triangular weighting of the FFT bins that extends from
// filter f_i-1 (with a value of zero at the left edge of the triangle) to f_i
// (where the filter value is 1) to f_i+1 (where the filter values returns to
// zero).

// Note: this code fails if you ask for too many channels.  The algorithm used
// here assumes that each FFT bin contributes to at most two channels: the
// right side of a triangle for channel i, and the left side of the triangle
// for channel i+1.  If you ask for so many channels that some of the
// resulting mel triangle filters are smaller than a single FFT bin, these
// channels may end up with no contributing FFT bins.  The resulting mel
// spectrum output will have some channels that are always zero.

#include "audio/dsp/mfcc/mel_filterbank.h"

#include <math.h>

#if defined(__SSE2__) || defined(_M_X64) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define AUDIO_DSP_MEL_HAVE_SSE2 1
#else
#define AUDIO_DSP_MEL_HAVE_SSE2 0
#endif

#include "glog/logging.h"

#include "audio/dsp/porting.h"  // auto-added.


namespace audio_dsp {

MelFilterbank::MelFilterbank() : initialized_(false) {}

bool MelFilterbank::Initialize(int fft_length, double sample_rate,
                               int mel_channel_count,
                               double lower_frequency_limit,
                               double upper_frequency_limit) {
  num_mel_channels_ = mel_channel_count;
  sample_rate_ = sample_rate;
  fft_length_ = fft_length;

  if (num_mel_channels_ < 1) {
    LOG(ERROR) << "Number of mel filterbank channels must be positive.";
    return false;
  }

  if (sample_rate_ <= 0) {
    LOG(ERROR) << "Sample rate must be positive.";
    return false;
  }

  if (fft_length_ < 2) {
    LOG(ERROR) << " FFT length must greater than 1.";
    return false;
  }

  if (lower_frequency_limit < 0) {
    LOG(ERROR) << "Lower frequency limit must be nonnegative.";
    return false;
  }

  if (upper_frequency_limit <= lower_frequency_limit) {
    LOG(ERROR) << "Upper frequency limit must be greater than "
               << "lower frequency limit.";
    return false;
  }

  const double mel_low = FreqToMel(lower_frequency_limit);
  const double mel_hi = FreqToMel(upper_frequency_limit);
  const double mel_spacing = (mel_hi - mel_low) / (num_mel_channels_ + 1);

  // Always exclude DC; emulate HTK.
  const double hz_per_sbin = sample_rate_ / (2.0 * (fft_length_ - 1));
  start_index_ = static_cast<int>(1.5 + lower_frequency_limit / hz_per_sbin);
  end_index_ = static_cast<int>(upper_frequency_limit / hz_per_sbin);

  // Maps the FFT bin indices to filter bank channels/indices and creates the
  // weighting functions to taper the band edges. For each FFT bin, band_mapper
  // tells us which channel this bin contributes to on the right side of the
  // triangle. Thus this bin also contributes to the left side of the next
  // channel's triangle response. The contribution of any one FFT bin is
  // complementary to the distance to the center of mel channel it is
  // contributing to. This means it contributes weights_[i] to the channel above
  // and 1-weights_[i] to the next below.
  channel_weights_sum_.assign(num_mel_channels_, 0.0);
  band_mapper_.resize(fft_length_);
  weights_.resize(fft_length_);
  for (int i = 0; i < fft_length_; ++i) {
    if (i < start_index_ || i > end_index_) {
      band_mapper_[i] = -2;  // Indicate an unused Fourier coefficient.
      weights_[i] = 0.0;
    } else {
      const double mel_position =
          (FreqToMel(i * hz_per_sbin) - mel_low) / mel_spacing - 1;
      const int channel = static_cast<int>(std::ceil(mel_position)) - 1;
      band_mapper_[i] = channel;
      DCHECK_GT(channel, -2);
      DCHECK_LT(channel, num_mel_channels_);
      weights_[i] = 1.0 - (mel_position - channel);

      // Accumulate the sum of all the weights pertaining to a channel.
      if (channel + 1 < num_mel_channels_) {
        // Left side of triangle.
        channel_weights_sum_[channel + 1] += (1.0 - weights_[i]);
      }
      if (channel >= 0) {
        // Right side of the triangle.
        channel_weights_sum_[channel] += weights_[i];
      }
    }
  }

  // Check the sum of FFT bin weights for every mel channel to identify
  // situations where the mel channels are so narrow that they don't get
  // significant weight on enough (or any) FFT bins -- i.e., too many
  // mel channels have been requested for the given FFT size.
  std::vector<int> bad_channels;
  for (int c = 0; c < num_mel_channels_; ++c) {
    // The lowest mel channels have the fewest FFT bins and the lowest
    // weights sum.  But given that the target gain at the center frequency
    // is 1.0, if the total sum of weights is 0.5, we're in bad shape.
    if (channel_weights_sum_[c] < 0.5) {
      bad_channels.push_back(c);
    }
  }
  if (!bad_channels.empty()) {
    LOG(ERROR) << "Missing " << bad_channels.size() << " bands "
               << " starting at " << bad_channels[0]
               << " in mel-frequency design. "
               << "Perhaps too many channels or "
               << "not enough frequency resolution in spectrum. ("
               << "fft_length: " << fft_length
               << " sample_rate: " << sample_rate
               << " mel_channel_count: " << mel_channel_count
               << " lower_frequency_limit: " << lower_frequency_limit
               << " upper_frequency_limit: " << upper_frequency_limit;
  }

  // Build contiguous runs of bins that share the same band_mapper_ value so
  // Compute() and EstimateInverse() keep accumulators in registers without
  // per-bin branching or store-to-load forwarding stalls.
  band_runs_.clear();
  for (int i = start_index_; i <= end_index_ && i < fft_length_;) {
    const int ch = band_mapper_[i];
    int run_end = i + 1;
    while (run_end <= end_index_ && run_end < fft_length_ &&
           band_mapper_[run_end] == ch) {
      ++run_end;
    }
    band_runs_.push_back({ch, i, run_end});
    i = run_end;
  }

  initialized_ = true;
  return true;
}

// Compute the mel spectrum from the squared-magnitude FFT input by taking the
// square root, then summing FFT magnitudes under triangular integration windows
// whose widths increase with frequency.
void MelFilterbank::Compute(const std::vector<double> &squared_magnitude_fft,
                            std::vector<double> *mel) const {
  if (!initialized_) {
    LOG(ERROR) << "Mel Filterbank not initialized.";
    return;
  }

  if (squared_magnitude_fft.size() <= end_index_) {
    LOG(ERROR) << "FFT too short to compute filterbank";
    return;
  }

  // Ensure mel is right length and reset all values.
  mel->assign(num_mel_channels_, 0.0);

  double *mel_data = mel->data();
  const double *fft_data = squared_magnitude_fft.data();
  const double *w_data = weights_.data();

  for (const BandRun &run : band_runs_) {
    const int ch = run.channel;
    const int end_bin = run.end_bin;
    int i = run.start_bin;
    if (ch >= 0 && ch + 1 < num_mel_channels_) {
      double acc_r = mel_data[ch];
      double acc_l = mel_data[ch + 1];
#if AUDIO_DSP_MEL_HAVE_SSE2
      for (; i + 1 < end_bin; i += 2) {
        const __m128d sv = _mm_sqrt_pd(_mm_loadu_pd(fft_data + i));
        const __m128d wv = _mm_loadu_pd(w_data + i);
        const __m128d prod = _mm_mul_pd(sv, wv);
        const __m128d diff = _mm_sub_pd(sv, prod);
        acc_r += _mm_cvtsd_f64(prod);
        acc_l += _mm_cvtsd_f64(diff);
        acc_r += _mm_cvtsd_f64(_mm_unpackhi_pd(prod, prod));
        acc_l += _mm_cvtsd_f64(_mm_unpackhi_pd(diff, diff));
      }
#endif
      for (; i < end_bin; ++i) {
        const double spec_val = sqrt(fft_data[i]);
        const double weighted = spec_val * w_data[i];
        acc_r += weighted;
        acc_l += spec_val - weighted;
      }
      mel_data[ch] = acc_r;
      mel_data[ch + 1] = acc_l;
    } else if (ch >= 0) {
      double acc_r = mel_data[ch];
#if AUDIO_DSP_MEL_HAVE_SSE2
      for (; i + 1 < end_bin; i += 2) {
        const __m128d sv = _mm_sqrt_pd(_mm_loadu_pd(fft_data + i));
        const __m128d prod = _mm_mul_pd(sv, _mm_loadu_pd(w_data + i));
        acc_r += _mm_cvtsd_f64(prod);
        acc_r += _mm_cvtsd_f64(_mm_unpackhi_pd(prod, prod));
      }
#endif
      for (; i < end_bin; ++i) {
        acc_r += sqrt(fft_data[i]) * w_data[i];
      }
      mel_data[ch] = acc_r;
    } else if (ch + 1 < num_mel_channels_) {
      double acc_l = mel_data[ch + 1];
#if AUDIO_DSP_MEL_HAVE_SSE2
      for (; i + 1 < end_bin; i += 2) {
        const __m128d sv = _mm_sqrt_pd(_mm_loadu_pd(fft_data + i));
        const __m128d prod = _mm_mul_pd(sv, _mm_loadu_pd(w_data + i));
        const __m128d diff = _mm_sub_pd(sv, prod);
        acc_l += _mm_cvtsd_f64(diff);
        acc_l += _mm_cvtsd_f64(_mm_unpackhi_pd(diff, diff));
      }
#endif
      for (; i < end_bin; ++i) {
        const double spec_val = sqrt(fft_data[i]);
        acc_l += spec_val - spec_val * w_data[i];
      }
      mel_data[ch + 1] = acc_l;
    }
  }
}

void MelFilterbank::EstimateInverse(
    const std::vector<double> &mel,
    std::vector<double> *squared_magnitude_fft) const {
  if (!initialized_) {
    LOG(ERROR) << "Mel Filterbank not initialized.";
    return;
  }

  if (mel.size() != num_mel_channels_) {
    LOG(ERROR) << "Mel size does not match number of mel channels.";
    return;
  }

  // Ensure squared-magnitude FFT is right length and reset all values.
  squared_magnitude_fft->assign(fft_length_, 0.0);

  double *fft_data = squared_magnitude_fft->data();
  const double *w_data = weights_.data();
  const double *mel_data = mel.data();
  const double *sum_data = channel_weights_sum_.data();

  // Estimates the squared-magnitude FFT bin value in the following way:
  //
  // fft[i] ~ (weights_[i] * mel[c] / channel_weights_sum_[c] +
  //          (1 - weights_[i]) * mel[c + 1] / channel_weights_sum_[c + 1]) ^ 2
  //
  // where i represents the squared-magnitude FFT bin and c represents the mel
  // channel.
  for (const BandRun &run : band_runs_) {
    const int ch = run.channel;
    const int end_bin = run.end_bin;
    int i = run.start_bin;
    if (ch >= 0 && ch + 1 < num_mel_channels_) {
      const double mel_l = mel_data[ch + 1];
      const double sum_l = sum_data[ch + 1];
      const double mel_r = mel_data[ch];
      const double sum_r = sum_data[ch];
#if AUDIO_DSP_MEL_HAVE_SSE2
      const __m128d v_one = _mm_set1_pd(1.0);
      const __m128d v_mel_l = _mm_set1_pd(mel_l);
      const __m128d v_sum_l = _mm_set1_pd(sum_l);
      const __m128d v_mel_r = _mm_set1_pd(mel_r);
      const __m128d v_sum_r = _mm_set1_pd(sum_r);
      for (; i + 1 < end_bin; i += 2) {
        const __m128d wv = _mm_loadu_pd(w_data + i);
        const __m128d left =
            _mm_div_pd(_mm_mul_pd(_mm_sub_pd(v_one, wv), v_mel_l), v_sum_l);
        const __m128d right = _mm_div_pd(_mm_mul_pd(wv, v_mel_r), v_sum_r);
        const __m128d val = _mm_add_pd(left, right);
        _mm_storeu_pd(fft_data + i, _mm_mul_pd(val, val));
      }
#endif
      for (; i < end_bin; ++i) {
        const double w = w_data[i];
        const double val =
            (1.0 - w) * mel_l / sum_l + w * mel_r / sum_r;
        fft_data[i] = val * val;
      }
    } else if (ch + 1 < num_mel_channels_) {
      const double mel_l = mel_data[ch + 1];
      const double sum_l = sum_data[ch + 1];
#if AUDIO_DSP_MEL_HAVE_SSE2
      const __m128d v_one = _mm_set1_pd(1.0);
      const __m128d v_mel_l = _mm_set1_pd(mel_l);
      const __m128d v_sum_l = _mm_set1_pd(sum_l);
      for (; i + 1 < end_bin; i += 2) {
        const __m128d wv = _mm_loadu_pd(w_data + i);
        const __m128d val =
            _mm_div_pd(_mm_mul_pd(_mm_sub_pd(v_one, wv), v_mel_l), v_sum_l);
        _mm_storeu_pd(fft_data + i, _mm_mul_pd(val, val));
      }
#endif
      for (; i < end_bin; ++i) {
        const double val = (1.0 - w_data[i]) * mel_l / sum_l;
        fft_data[i] = val * val;
      }
    } else if (ch >= 0) {
      const double mel_r = mel_data[ch];
      const double sum_r = sum_data[ch];
#if AUDIO_DSP_MEL_HAVE_SSE2
      const __m128d v_mel_r = _mm_set1_pd(mel_r);
      const __m128d v_sum_r = _mm_set1_pd(sum_r);
      for (; i + 1 < end_bin; i += 2) {
        const __m128d wv = _mm_loadu_pd(w_data + i);
        const __m128d val = _mm_div_pd(_mm_mul_pd(wv, v_mel_r), v_sum_r);
        _mm_storeu_pd(fft_data + i, _mm_mul_pd(val, val));
      }
#endif
      for (; i < end_bin; ++i) {
        const double val = w_data[i] * mel_r / sum_r;
        fft_data[i] = val * val;
      }
    }
  }
}

double MelFilterbank::FreqToMel(double freq) const {
  return 1127.0 * log(1.0 + (freq / 700.0));
}

}  // namespace audio_dsp
