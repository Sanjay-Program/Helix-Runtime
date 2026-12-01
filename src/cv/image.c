/*
 * BDNA Computer Vision - OpenCV replacement
 * Image I/O, color space, transforms, filters, features
 */
#include "bdna.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

/* stb_image single-file loader - embedded simplified version */
/* For production, link against libpng/libjpeg or use stb_image.h */

/* RGB to Grayscale: Y = 0.299R + 0.587G + 0.114B */
void bdna_cv_rgb_to_gray(const bdna_tensor_t* src, bdna_tensor_t* dst) {
    if (!src || !dst || src->ndim != 3) return;
    int h = (int)src->shape[0], w = (int)src->shape[1];
    if (src->shape[2] != 3) return;
    const float* s = (const float*)src->data;
    float* d = (float*)dst->data;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int idx = (y * w + x) * 3;
            d[y * w + x] = 0.299f * s[idx] + 0.587f * s[idx+1] + 0.114f * s[idx+2];
        }
    }
}

/* Resize with bilinear interpolation */
void bdna_cv_resize(const bdna_tensor_t* src, bdna_tensor_t* dst, int out_h, int out_w, int interp) {
    (void)interp;
    if (!src || !dst || src->ndim < 2) return;
    int in_h = (int)src->shape[0], in_w = (int)src->shape[1];
    int channels = (src->ndim == 3) ? (int)src->shape[2] : 1;
    const float* s = (const float*)src->data;
    float* d = (float*)dst->data;

    float scale_y = (float)in_h / out_h;
    float scale_x = (float)in_w / out_w;

    for (int y = 0; y < out_h; y++) {
        for (int x = 0; x < out_w; x++) {
            float fy = (y + 0.5f) * scale_y - 0.5f;
            float fx = (x + 0.5f) * scale_x - 0.5f;
            int sy = (int)floorf(fy); int sx = (int)floorf(fx);
            float dy = fy - sy; float dx = fx - sx;
            sy = (sy < 0) ? 0 : (sy >= in_h - 1 ? in_h - 2 : sy);
            sx = (sx < 0) ? 0 : (sx >= in_w - 1 ? in_w - 2 : sx);

            for (int c = 0; c < channels; c++) {
                float v00 = s[(sy * in_w + sx) * channels + c];
                float v01 = s[(sy * in_w + sx + 1) * channels + c];
                float v10 = s[((sy + 1) * in_w + sx) * channels + c];
                float v11 = s[((sy + 1) * in_w + sx + 1) * channels + c];
                float v0 = v00 + dx * (v01 - v00);
                float v1 = v10 + dx * (v11 - v10);
                d[(y * out_w + x) * channels + c] = v0 + dy * (v1 - v0);
            }
        }
    }
}

/* Gaussian blur with separable kernel */
void bdna_cv_gaussian_blur(const bdna_tensor_t* src, bdna_tensor_t* dst, int ksize, float sigma) {
    if (!src || !dst || ksize < 1 || sigma <= 0.0f) return;
    int h = (int)src->shape[0], w = (int)src->shape[1];
    int channels = (src->ndim == 3) ? (int)src->shape[2] : 1;
    if (h <= 0 || w <= 0 || channels <= 0) return;

    /* Generate 1D Gaussian kernel */
    int r = ksize / 2;
    if ((size_t)ksize > SIZE_MAX / sizeof(float)) return;
    float* kernel = (float*)malloc((size_t)ksize * sizeof(float));
    if (!kernel) return;
    if ((size_t)h > SIZE_MAX / (size_t)w ||
        (size_t)h * (size_t)w > SIZE_MAX / (size_t)channels) {
        free(kernel);
        return;
    }
    size_t pixel_count = (size_t)h * (size_t)w * (size_t)channels;
    float* tmp = (float*)malloc(pixel_count * sizeof(float));
    if (!tmp) {
        free(kernel);
        return;
    }
    float sum = 0.0f;
    for (int i = 0; i < ksize; i++) {
        float x = (float)(i - r);
        kernel[i] = expf(-(x * x) / (2.0f * sigma * sigma));
        sum += kernel[i];
    }
    for (int i = 0; i < ksize; i++) kernel[i] /= sum;

    const float* s = (const float*)src->data;
    float* d = (float*)dst->data;

    /* Horizontal pass */
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            for (int c = 0; c < channels; c++) {
                float v = 0.0f;
                for (int k = 0; k < ksize; k++) {
                    int px = x + k - r;
                    px = (px < 0) ? 0 : (px >= w ? w - 1 : px);
                    v += kernel[k] * s[(y * w + px) * channels + c];
                }
                tmp[(y * w + x) * channels + c] = v;
            }
        }
    }
    /* Vertical pass */
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            for (int c = 0; c < channels; c++) {
                float v = 0.0f;
                for (int k = 0; k < ksize; k++) {
                    int py = y + k - r;
                    py = (py < 0) ? 0 : (py >= h ? h - 1 : py);
                    v += kernel[k] * tmp[(py * w + x) * channels + c];
                }
                d[(y * w + x) * channels + c] = v;
            }
        }
    }
    free(tmp);
    free(kernel);
}

/* Sobel edge detection */
void bdna_cv_sobel(const bdna_tensor_t* src, bdna_tensor_t* dst_dx, bdna_tensor_t* dst_dy) {
    if (!src || src->ndim != 2) return;
    int h = (int)src->shape[0], w = (int)src->shape[1];
    const float* s = (const float*)src->data;

    /* Sobel kernels */
    const int kx[3][3] = {{-1,0,1},{-2,0,2},{-1,0,1}};
    const int ky[3][3] = {{-1,-2,-1},{0,0,0},{1,2,1}};

    for (int y = 1; y < h - 1; y++) {
        for (int x = 1; x < w - 1; x++) {
            float gx = 0.0f, gy = 0.0f;
            for (int ky_ = 0; ky_ < 3; ky_++) {
                for (int kx_ = 0; kx_ < 3; kx_++) {
                    float v = s[(y + ky_ - 1) * w + (x + kx_ - 1)];
                    gx += kx[ky_][kx_] * v;
                    gy += ky[ky_][kx_] * v;
                }
            }
            if (dst_dx) ((float*)dst_dx->data)[y * w + x] = gx;
            if (dst_dy) ((float*)dst_dy->data)[y * w + x] = gy;
        }
    }
}

/* Normalize: (x - mean) / std */
void bdna_cv_normalize(const bdna_tensor_t* src, bdna_tensor_t* dst, float mean, float std) {
    if (!src || !dst) return;
    size_t n = bdna_tensor_nelements(src);
    const float* s = (const float*)src->data;
    float* d = (float*)dst->data;
    float inv_std = 1.0f / std;
    for (size_t i = 0; i < n; i++) d[i] = (s[i] - mean) * inv_std;
}

/* Image normalization for neural networks: scale to [0,1] or [-1,1] */
void bdna_cv_normalize_image(const bdna_tensor_t* src, bdna_tensor_t* dst, int mode) {
    if (!src || !dst) return;
    int h = (int)src->shape[0], w = (int)src->shape[1];
    int c = (src->ndim == 3) ? (int)src->shape[2] : 1;
    const float* s = (const float*)src->data;
    float* d = (float*)dst->data;

    if (mode == 0) { /* [0, 255] -> [0, 1] */
        for (int i = 0; i < h * w * c; i++) d[i] = s[i] / 255.0f;
    } else if (mode == 1) { /* [0, 255] -> [-1, 1] */
        for (int i = 0; i < h * w * c; i++) d[i] = s[i] / 127.5f - 1.0f;
    } else if (mode == 2) { /* ImageNet normalization */
        const float mean[3] = {0.485f, 0.456f, 0.406f};
        const float stdv[3] = {0.229f, 0.224f, 0.225f};
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                for (int ch = 0; ch < c && ch < 3; ch++) {
                    int idx = (y * w + x) * c + ch;
                    d[idx] = (s[idx] - mean[ch]) / stdv[ch];
                }
            }
        }
    }
}

/* ==========================================================================
 * PHASE 67: EXTREME COMPUTER VISION ENGINE (CACHE-OBLIVIOUS PROCESSING)
 * ========================================================================== */

/* Cache-Oblivious Tiled Bilinear Resize */
void bdna_cv_resize_tiled_bilinear(const bdna_tensor_t* src, bdna_tensor_t* dst, int out_h, int out_w, int tile_size) {
    if (!src || !dst || src->ndim < 2) return;
    int in_h = (int)src->shape[0], in_w = (int)src->shape[1];
    int channels = (src->ndim == 3) ? (int)src->shape[2] : 1;
    const float* s = (const float*)src->data;
    float* d = (float*)dst->data;

    float scale_y = (float)in_h / out_h;
    float scale_x = (float)in_w / out_w;
    
    int tiles_y = (out_h + tile_size - 1) / tile_size;
    int tiles_x = (out_w + tile_size - 1) / tile_size;

    for (int ty = 0; ty < tiles_y; ty++) {
        for (int tx = 0; tx < tiles_x; tx++) {
            
            int y_start = ty * tile_size;
            int y_end = (ty + 1) * tile_size;
            if (y_end > out_h) y_end = out_h;

            int x_start = tx * tile_size;
            int x_end = (tx + 1) * tile_size;
            if (x_end > out_w) x_end = out_w;

            for (int y = y_start; y < y_end; y++) {
                for (int x = x_start; x < x_end; x++) {
                    float fy = (y + 0.5f) * scale_y - 0.5f;
                    float fx = (x + 0.5f) * scale_x - 0.5f;
                    int sy = (int)floorf(fy); int sx = (int)floorf(fx);
                    float dy = fy - sy; float dx = fx - sx;
                    sy = (sy < 0) ? 0 : (sy >= in_h - 1 ? in_h - 2 : sy);
                    sx = (sx < 0) ? 0 : (sx >= in_w - 1 ? in_w - 2 : sx);

                    for (int c = 0; c < channels; c++) {
                        float v00 = s[(sy * in_w + sx) * channels + c];
                        float v01 = s[(sy * in_w + sx + 1) * channels + c];
                        float v10 = s[((sy + 1) * in_w + sx) * channels + c];
                        float v11 = s[((sy + 1) * in_w + sx + 1) * channels + c];
                        float v0 = v00 + dx * (v01 - v00);
                        float v1 = v10 + dx * (v11 - v10);
                        d[(y * out_w + x) * channels + c] = v0 + dy * (v1 - v0);
                    }
                }
            }
        }
    }
}

/* Zero-Allocation Integral Image (Summed Area Table) */
void bdna_cv_integral_image_f32(const bdna_tensor_t* src, bdna_tensor_t* dst) {
    if (!src || !dst || src->ndim < 2) return;
    int h = (int)src->shape[0], w = (int)src->shape[1];
    const float* s = (const float*)src->data;
    float* d = (float*)dst->data;

    // First row
    d[0] = s[0];
    for (int x = 1; x < w; x++) {
        d[x] = d[x - 1] + s[x];
    }

    // Remaining rows
    for (int y = 1; y < h; y++) {
        float row_sum = 0.0f;
        for (int x = 0; x < w; x++) {
            row_sum += s[y * w + x];
            d[y * w + x] = d[(y - 1) * w + x] + row_sum;
        }
    }
}

/* Otsu's Dynamic Thresholding */
float bdna_cv_otsu_threshold_f32(const bdna_tensor_t* src, bdna_tensor_t* dst) {
    if (!src) return 0.0f;
    int h = (int)src->shape[0], w = (int)src->shape[1];
    const float* s = (const float*)src->data;
    
    int hist[256] = {0};
    int total_pixels = h * w;
    
    for(int i = 0; i < total_pixels; i++) {
        int val = (int)(s[i] * 255.0f);
        if (val < 0) val = 0;
        if (val > 255) val = 255;
        hist[val]++;
    }
    
    float sum = 0;
    for(int i = 0; i < 256; i++) sum += i * hist[i];
    
    float sumB = 0;
    int wB = 0;
    int wF = 0;
    float varMax = 0;
    int threshold = 0;
    
    for(int i = 0; i < 256; i++) {
        wB += hist[i];
        if (wB == 0) continue;
        wF = total_pixels - wB;
        if (wF == 0) break;
        
        sumB += (float)(i * hist[i]);
        float mB = sumB / wB;
        float mF = (sum - sumB) / wF;
        
        float varBetween = (float)wB * (float)wF * (mB - mF) * (mB - mF);
        
        if (varBetween > varMax) {
            varMax = varBetween;
            threshold = i;
        }
    }
    
    float thresh_norm = (float)threshold / 255.0f;
    
    if (dst) {
        float* d = (float*)dst->data;
        for(int i = 0; i < total_pixels; i++) {
            d[i] = (s[i] >= thresh_norm) ? 1.0f : 0.0f;
        }
    }
    
    return thresh_norm;
}

/* ==========================================================================
 * PHASE 68: ADVANCED COMPUTER VISION ENGINE (FREQUENCY DOMAIN & CANNY)
 * ========================================================================== */

/* Radix-2 1D Cooley-Tukey FFT */
static void _bdna_fft1d(float* real, float* imag, int n, int inverse) {
    int j = 0;
    for (int i = 0; i < n - 1; i++) {
        if (i < j) {
            float tr = real[i], ti = imag[i];
            real[i] = real[j]; imag[i] = imag[j];
            real[j] = tr; imag[j] = ti;
        }
        int k = n / 2;
        while (k <= j) {
            j -= k;
            k /= 2;
        }
        j += k;
    }
    
    for (int len = 2; len <= n; len <<= 1) {
        float angle = -2.0f * 3.14159265358979323846f / len;
        if (inverse) angle = -angle;
        float wlen_r = cosf(angle);
        float wlen_i = sinf(angle);
        for (int i = 0; i < n; i += len) {
            float w_r = 1.0f, w_i = 0.0f;
            for (int j = 0; j < len / 2; j++) {
                int u = i + j;
                int v = i + j + len / 2;
                float tr = real[v] * w_r - imag[v] * w_i;
                float ti = real[v] * w_i + imag[v] * w_r;
                real[v] = real[u] - tr;
                imag[v] = imag[u] - ti;
                real[u] += tr;
                imag[u] += ti;
                
                float next_w_r = w_r * wlen_r - w_i * wlen_i;
                float next_w_i = w_r * wlen_i + w_i * wlen_r;
                w_r = next_w_r;
                w_i = next_w_i;
            }
        }
    }
    if (inverse) {
        for (int i = 0; i < n; i++) {
            real[i] /= n;
            imag[i] /= n;
        }
    }
}

void bdna_cv_fft2d_f32(const bdna_tensor_t* src_real, const bdna_tensor_t* src_imag, bdna_tensor_t* dst_real, bdna_tensor_t* dst_imag, int inverse) {
    if (!src_real || !dst_real || src_real->ndim != 2) return;
    int h = (int)src_real->shape[0], w = (int)src_real->shape[1];
    
    if ((h & (h - 1)) != 0 || (w & (w - 1)) != 0) return; // Must be power of 2
    
    const float* s_r = (const float*)src_real->data;
    const float* s_i = src_imag ? (const float*)src_imag->data : NULL;
    float* d_r = (float*)dst_real->data;
    float* d_i = dst_imag ? (float*)dst_imag->data : NULL;
    
    for (int i = 0; i < h * w; i++) {
        d_r[i] = s_r[i];
        if (d_i) d_i[i] = s_i ? s_i[i] : 0.0f;
    }
    
    if (!d_i) return; 
    
    float* row_r = (float*)malloc(w * sizeof(float));
    float* row_i = (float*)malloc(w * sizeof(float));
    
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            row_r[x] = d_r[y * w + x];
            row_i[x] = d_i[y * w + x];
        }
        _bdna_fft1d(row_r, row_i, w, inverse);
        for (int x = 0; x < w; x++) {
            d_r[y * w + x] = row_r[x];
            d_i[y * w + x] = row_i[x];
        }
    }
    free(row_r);
    free(row_i);
    
    float* col_r = (float*)malloc(h * sizeof(float));
    float* col_i = (float*)malloc(h * sizeof(float));
    
    for (int x = 0; x < w; x++) {
        for (int y = 0; y < h; y++) {
            col_r[y] = d_r[y * w + x];
            col_i[y] = d_i[y * w + x];
        }
        _bdna_fft1d(col_r, col_i, h, inverse);
        for (int y = 0; y < h; y++) {
            d_r[y * w + x] = col_r[y];
            d_i[y * w + x] = col_i[y];
        }
    }
    free(col_r);
    free(col_i);
}

void bdna_cv_canny_edge_f32(const bdna_tensor_t* src, bdna_tensor_t* dst, float low_thresh, float high_thresh) {
    if (!src || !dst || src->ndim != 2) return;
    int h = (int)src->shape[0], w = (int)src->shape[1];
    
    float* scratch = (float*)malloc(6 * h * w * sizeof(float));
    if (!scratch) return;
    float* blur = scratch;
    float* gx = scratch + h*w;
    float* gy = scratch + 2*h*w;
    float* mag = scratch + 3*h*w;
    float* angle = scratch + 4*h*w;
    float* nms = scratch + 5*h*w;
    
    memset(scratch, 0, 6 * h * w * sizeof(float));
    
    const float* s = (const float*)src->data;
    for (int y = 1; y < h - 1; y++) {
        for (int x = 1; x < w - 1; x++) {
            float sum = s[(y-1)*w + (x-1)] + 2*s[(y-1)*w + x] + s[(y-1)*w + (x+1)] +
                        2*s[y*w + (x-1)] + 4*s[y*w + x] + 2*s[y*w + (x+1)] +
                        s[(y+1)*w + (x-1)] + 2*s[(y+1)*w + x] + s[(y+1)*w + (x+1)];
            blur[y*w + x] = sum / 16.0f;
        }
    }
    
    for (int y = 1; y < h - 1; y++) {
        for (int x = 1; x < w - 1; x++) {
            float dx = -blur[(y-1)*w + (x-1)] + blur[(y-1)*w + (x+1)]
                       -2*blur[y*w + (x-1)] + 2*blur[y*w + (x+1)]
                       -blur[(y+1)*w + (x-1)] + blur[(y+1)*w + (x+1)];
            float dy = -blur[(y-1)*w + (x-1)] - 2*blur[(y-1)*w + x] - blur[(y-1)*w + (x+1)]
                       +blur[(y+1)*w + (x-1)] + 2*blur[(y+1)*w + x] + blur[(y+1)*w + (x+1)];
            gx[y*w + x] = dx;
            gy[y*w + x] = dy;
            mag[y*w + x] = sqrtf(dx*dx + dy*dy);
            angle[y*w + x] = atan2f(dy, dx) * 180.0f / 3.1415926535f;
            if (angle[y*w + x] < 0) angle[y*w + x] += 180.0f;
        }
    }
    
    for (int y = 1; y < h - 1; y++) {
        for (int x = 1; x < w - 1; x++) {
            float q = 255.0f, r = 255.0f;
            float a = angle[y*w + x];
            if ((0 <= a && a < 22.5) || (157.5 <= a && a <= 180)) {
                q = mag[y*w + (x+1)]; r = mag[y*w + (x-1)];
            } else if (22.5 <= a && a < 67.5) {
                q = mag[(y+1)*w + (x-1)]; r = mag[(y-1)*w + (x+1)];
            } else if (67.5 <= a && a < 112.5) {
                q = mag[(y+1)*w + x]; r = mag[(y-1)*w + x];
            } else if (112.5 <= a && a < 157.5) {
                q = mag[(y-1)*w + (x-1)]; r = mag[(y+1)*w + (x+1)];
            }
            if (mag[y*w + x] >= q && mag[y*w + x] >= r) {
                nms[y*w + x] = mag[y*w + x];
            } else {
                nms[y*w + x] = 0.0f;
            }
        }
    }
    
    float* d = (float*)dst->data;
    memset(d, 0, h * w * sizeof(float));
    for (int y = 1; y < h - 1; y++) {
        for (int x = 1; x < w - 1; x++) {
            if (nms[y*w + x] >= high_thresh) {
                d[y*w + x] = 1.0f;
            } else if (nms[y*w + x] >= low_thresh) {
                if (nms[(y-1)*w + (x-1)] >= high_thresh || nms[(y-1)*w + x] >= high_thresh || nms[(y-1)*w + (x+1)] >= high_thresh ||
                    nms[y*w + (x-1)] >= high_thresh || nms[y*w + (x+1)] >= high_thresh ||
                    nms[(y+1)*w + (x-1)] >= high_thresh || nms[(y+1)*w + x] >= high_thresh || nms[(y+1)*w + (x+1)] >= high_thresh) {
                    d[y*w + x] = 1.0f;
                }
            }
        }
    }
    
    free(scratch);
}

/* ==========================================================================
 * PHASE 69: EXTREME ALGORITHMIC SUPREMACY (GUIDED FILTER & WINOGRAD)
 * ========================================================================== */

static void _boxfilter_O1(const float* src, float* dst, int h, int w, int r, float* integral) {
    integral[0] = src[0];
    for (int x = 1; x < w; x++) integral[x] = integral[x - 1] + src[x];
    for (int y = 1; y < h; y++) {
        float row_sum = 0.0f;
        for (int x = 0; x < w; x++) {
            row_sum += src[y * w + x];
            integral[y * w + x] = integral[(y - 1) * w + x] + row_sum;
        }
    }
    
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int y1 = (y - r < 0) ? 0 : y - r;
            int y2 = (y + r >= h) ? h - 1 : y + r;
            int x1 = (x - r < 0) ? 0 : x - r;
            int x2 = (x + r >= w) ? w - 1 : x + r;
            
            float sum = integral[y2 * w + x2];
            if (y1 > 0 && x1 > 0) sum += integral[(y1 - 1) * w + (x1 - 1)];
            if (y1 > 0) sum -= integral[(y1 - 1) * w + x2];
            if (x1 > 0) sum -= integral[y2 * w + (x1 - 1)];
            
            int count = (y2 - y1 + 1) * (x2 - x1 + 1);
            dst[y * w + x] = sum / (float)count;
        }
    }
}

void bdna_cv_guided_filter_f32(const bdna_tensor_t* guide, const bdna_tensor_t* src, bdna_tensor_t* dst, int r, float eps) {
    if (!guide || !src || !dst || guide->ndim != 2 || src->ndim != 2) return;
    int h = (int)guide->shape[0], w = (int)guide->shape[1];
    
    int size = h * w;
    float* scratch = (float*)malloc(7 * size * sizeof(float));
    if (!scratch) return;
    
    float* mean_I = scratch;
    float* mean_p = scratch + size;
    float* mean_II = scratch + 2*size;
    float* mean_Ip = scratch + 3*size;
    float* a = scratch + 4*size;
    float* b = scratch + 5*size;
    float* integral = scratch + 6*size;
    
    const float* I = (const float*)guide->data;
    const float* p = (const float*)src->data;
    
    _boxfilter_O1(I, mean_I, h, w, r, integral);
    _boxfilter_O1(p, mean_p, h, w, r, integral);
    
    for (int i = 0; i < size; i++) a[i] = I[i] * I[i];
    _boxfilter_O1(a, mean_II, h, w, r, integral);
    
    for (int i = 0; i < size; i++) a[i] = I[i] * p[i];
    _boxfilter_O1(a, mean_Ip, h, w, r, integral);
    
    for (int i = 0; i < size; i++) {
        float var_I = mean_II[i] - mean_I[i] * mean_I[i];
        float cov_Ip = mean_Ip[i] - mean_I[i] * mean_p[i];
        a[i] = cov_Ip / (var_I + eps);
        b[i] = mean_p[i] - a[i] * mean_I[i];
    }
    
    float* mean_a = mean_II; // reuse memory
    float* mean_b = mean_Ip; // reuse memory
    
    _boxfilter_O1(a, mean_a, h, w, r, integral);
    _boxfilter_O1(b, mean_b, h, w, r, integral);
    
    float* d = (float*)dst->data;
    for (int i = 0; i < size; i++) {
        d[i] = mean_a[i] * I[i] + mean_b[i];
    }
    
    free(scratch);
}

void bdna_cv_winograd_conv3x3_f32(const bdna_tensor_t* src, const float kernel[9], bdna_tensor_t* dst) {
    if (!src || !dst || src->ndim != 2) return;
    int h = (int)src->shape[0], w = (int)src->shape[1];
    const float* s = (const float*)src->data;
    float* d = (float*)dst->data;
    
    float g[3][3];
    for(int i=0; i<3; i++) for(int j=0; j<3; j++) g[i][j] = kernel[i*3+j];

    float U[4][4];
    for(int i=0; i<4; i++) {
        float tmp[3];
        if (i==0)      { tmp[0] = g[0][0]; tmp[1] = g[0][1]; tmp[2] = g[0][2]; }
        else if (i==1) { tmp[0] = (g[0][0]+g[1][0]+g[2][0])/2; tmp[1] = (g[0][1]+g[1][1]+g[2][1])/2; tmp[2] = (g[0][2]+g[1][2]+g[2][2])/2; }
        else if (i==2) { tmp[0] = (g[0][0]-g[1][0]+g[2][0])/2; tmp[1] = (g[0][1]-g[1][1]+g[2][1])/2; tmp[2] = (g[0][2]-g[1][2]+g[2][2])/2; }
        else           { tmp[0] = g[2][0]; tmp[1] = g[2][1]; tmp[2] = g[2][2]; }
        
        U[i][0] = tmp[0];
        U[i][1] = (tmp[0]+tmp[1]+tmp[2])/2;
        U[i][2] = (tmp[0]-tmp[1]+tmp[2])/2;
        U[i][3] = tmp[2];
    }
    
    for (int y = 0; y < h - 2; y += 2) {
        for (int x = 0; x < w - 2; x += 2) {
            float d_tile[4][4];
            for (int i=0; i<4; i++) {
                for (int j=0; j<4; j++) {
                    int ty = y+i < h ? y+i : h-1;
                    int tx = x+j < w ? x+j : w-1;
                    d_tile[i][j] = s[ty*w + tx];
                }
            }
            
            float V[4][4];
            for(int i=0; i<4; i++) {
                V[0][i] = d_tile[0][i] - d_tile[2][i];
                V[1][i] = d_tile[1][i] + d_tile[2][i];
                V[2][i] = d_tile[2][i] - d_tile[1][i];
                V[3][i] = d_tile[1][i] - d_tile[3][i];
            }
            float V2[4][4];
            for(int i=0; i<4; i++) {
                V2[i][0] = V[i][0] - V[i][2];
                V2[i][1] = V[i][1] + V[i][2];
                V2[i][2] = V[i][2] - V[i][1];
                V2[i][3] = V[i][1] - V[i][3];
            }
            
            float M[4][4];
            for(int i=0; i<4; i++) {
                for(int j=0; j<4; j++) {
                    M[i][j] = U[i][j] * V2[i][j];
                }
            }
            
            float tmp[2][4];
            for(int j=0; j<4; j++) {
                tmp[0][j] = M[0][j] + M[1][j] + M[2][j];
                tmp[1][j] = M[1][j] - M[2][j] - M[3][j];
            }
            float Y[2][2];
            for(int i=0; i<2; i++) {
                Y[i][0] = tmp[i][0] + tmp[i][1] + tmp[i][2];
                Y[i][1] = tmp[i][1] - tmp[i][2] - tmp[i][3];
            }
            
            d[y*w + x] = Y[0][0];
            d[y*w + x+1] = Y[0][1];
            d[(y+1)*w + x] = Y[1][0];
            d[(y+1)*w + x+1] = Y[1][1];
        }
    }
}
