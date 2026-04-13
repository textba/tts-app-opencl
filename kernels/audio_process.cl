// audio_process.cl - Audio signal processing kernels for TTS pipeline
// Demonstrates OpenCL parallel audio processing concepts

__kernel void apply_gain(
    __global float* samples,
    const float gain,
    const unsigned int num_samples)
{
    int gid = get_global_id(0);
    if (gid < num_samples) {
        samples[gid] = clamp(samples[gid] * gain, -1.0f, 1.0f);
    }
}

__kernel void mix_channels(
    __global const float* left,
    __global const float* right,
    __global float* mono,
    const unsigned int num_samples)
{
    int gid = get_global_id(0);
    if (gid < num_samples) {
        mono[gid] = (left[gid] + right[gid]) * 0.5f;
    }
}

__kernel void normalize_audio(
    __global float* samples,
    __global const float* max_val,
    const unsigned int num_samples)
{
    int gid = get_global_id(0);
    if (gid < num_samples) {
        float peak = max_val[0];
        if (peak > 0.0f) {
            samples[gid] = samples[gid] / peak;
        }
    }
}

__kernel void fade_in_out(
    __global float* samples,
    const unsigned int fade_len,
    const unsigned int total_samples)
{
    int gid = get_global_id(0);
    if (gid < total_samples) {
        float envelope = 1.0f;
        if (gid < fade_len) {
            envelope = (float)gid / (float)fade_len;
        } else if (gid >= total_samples - fade_len) {
            envelope = (float)(total_samples - 1 - gid) / (float)fade_len;
        }
        samples[gid] *= envelope;
    }
}
