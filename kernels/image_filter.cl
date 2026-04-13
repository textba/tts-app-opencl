// image_filter.cl - Image processing kernels for video frame generation
// Used in the TTS video pipeline for frame effects

__kernel void grayscale(
    __global const uchar4* input,
    __global uchar* output,
    const unsigned int width,
    const unsigned int height)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x < width && y < height) {
        int idx = y * width + x;
        uchar4 pixel = input[idx];
        // ITU-R BT.601 luma coefficients
        output[idx] = (uchar)(0.299f * pixel.x + 0.587f * pixel.y + 0.114f * pixel.z);
    }
}

__kernel void gaussian_blur_horizontal(
    __global const float* input,
    __global float* output,
    const unsigned int width,
    const unsigned int height,
    __global const float* kernel_weights,
    const int radius)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x < width && y < height) {
        float sum = 0.0f;
        for (int k = -radius; k <= radius; k++) {
            int sx = clamp(x + k, 0, (int)width - 1);
            sum += input[y * width + sx] * kernel_weights[k + radius];
        }
        output[y * width + x] = sum;
    }
}

__kernel void overlay_text_highlight(
    __global uchar4* frame,
    const unsigned int frame_width,
    const unsigned int frame_height,
    const unsigned int highlight_y,
    const unsigned int highlight_h,
    const uchar4 highlight_color)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x < frame_width && y < frame_height) {
        if (y >= highlight_y && y < highlight_y + highlight_h) {
            int idx = y * frame_width + x;
            uchar4 pixel = frame[idx];
            float alpha = highlight_color.w / 255.0f;
            pixel.x = (uchar)(pixel.x * (1.0f - alpha) + highlight_color.x * alpha);
            pixel.y = (uchar)(pixel.y * (1.0f - alpha) + highlight_color.y * alpha);
            pixel.z = (uchar)(pixel.z * (1.0f - alpha) + highlight_color.z * alpha);
            frame[idx] = pixel;
        }
    }
}
