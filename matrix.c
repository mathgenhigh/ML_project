#include "matrix.h"

matrix *matrix_create (memory_arena *arena, u32 rows, u32 cols) {
    matrix *mat = PUSH_STRUCT(arena, matrix);

    mat->rows = rows;
    mat->cols = cols;
    mat->data = PUSH_ARRAY(arena, f32, (u64)rows * cols);

    return mat;
}

matrix *matrix_load (memory_arena *arena, u32 rows, u32 cols, const char *filename) {
    matrix *mat = matrix_create(arena, rows, cols);
    
    FILE *f = fopen(filename, "rb");

    fseek(f, 0, SEEK_END);
    u64 size = ftell(f);
    fseek(f, 0, SEEK_SET);

    size = MIN(size, sizeof(f32) * rows * cols);

    fread(mat->data, 1, size, f);
    fclose(f);

    return mat;
}

b32 matrix_copy (matrix *dst, matrix *src) {
    if (dst->rows != src->rows || dst->cols != src->cols)
        return false;

    memcpy(dst->data, src->data, sizeof(f32) * (u64)dst->rows * dst->cols);
    return true;
}

void matrix_clear (matrix *mat) {
    memset(mat->data, 0, sizeof(f32) * (u64)mat->rows * mat->cols);
}

void matrix_fill (matrix *mat, f32 x) {
    u64 size = (u64)mat->rows * mat->cols;

    for (u64 i = 0; i < size; ++i)
        mat->data[i] = x;
}

void matrix_fill_rand (matrix *mat, f32 lower, f32 upper) {
    u64 size = (u64)mat->rows * mat->cols;

    for (u64 i = 0; i < size; ++i)
        mat->data[i] = prng_randf() * (upper - lower) + lower;
}

void matrix_scale (matrix *mat, f32 scale) {
    u64 size = (u64)mat->rows * mat->cols;

    for (u64 i = 0; i < size; ++i)
        mat->data[i] *= scale;
}

f32 matrix_sum (matrix *mat) {
    u64 size = (u64)mat->rows * mat->cols;

    f32 sum = 0.0f;
    for (u64 i = 0; i < size; ++i)
        sum += mat->data[i];

    return sum;
}

u64 matrix_argmax (matrix *mat) {
    u64 size = (u64)mat->rows * mat->cols;

    u64 max_i = 0;
    for (u64 i = 0; i < size; ++i)
        if (mat->data[i] > mat->data[max_i])
            max_i = i;

    return max_i;
}

b32 matrix_add (matrix *out, const matrix *a, const matrix *b) {
    if (a->rows != b->rows || a->cols != b->cols)
        return false;

    if (out->rows != a->rows || out->cols != a->cols)
        return false;

    u64 size = (u64)out->rows * out->cols;
    for (u64 i = 0; i < size; ++i)
        out->data[i] = a->data[i] + b->data[i];

    return true;
}

b32 matrix_sub (matrix *out, const matrix *a, const matrix *b) {
    if (a->rows != b->rows || a->cols != b->cols)
        return false;

    if (out->rows != a->rows || out->cols != a->cols)
        return false;

    u64 size = (u64)out->rows * out->cols;
    for (u64 i = 0; i < size; ++i)
        out->data[i] = a->data[i] - b->data[i];

    return true;
}

void _matrix_mul_nn (matrix *out, const matrix *a, const matrix *b) {
    for (u64 i = 0; i < out->rows; ++i) {
        for (u64 k = 0; k < a->cols; ++k) {
            for (u64 j = 0; j < out->cols; ++j) {
                out->data[j + i * out->cols] +=
                    a->data[k + i * a->cols] *
                    b->data[j + k * b->cols];
            }
        }
    }
}

void _matrix_mul_nt (matrix *out, const matrix *a, const matrix *b) {
    for (u64 i = 0; i < out->rows; ++i) {
        for (u64 j = 0; j < out->cols; ++j) {
            for (u64 k = 0; k < a->cols; ++k) {
                out->data[j + i * out->cols] +=
                    a->data[k + i * a->cols] *
                    b->data[k + j * b->cols];
            }
        }
    }
}

void _matrix_mul_tn (matrix *out, const matrix *a, const matrix *b) {
    for (u64 k = 0; k < a->rows; ++k) {
        for (u64 i = 0; i < out->rows; ++i) {
            for (u64 j = 0; j < out->cols; ++j) {
                out->data[j + i * out->cols] +=
                    a->data[i + k * a->cols] *
                    b->data[j + k * b->cols];
            }
        }
    }
}

void _matrix_mul_tt (matrix *out, const matrix *a, const matrix *b) {
    for (u64 i = 0; i < out->rows; ++i) {
        for (u64 j = 0; j < out->cols; ++j) {
            for (u64 k = 0; k < a->cols; ++k) {
                out->data[j + i * out->cols] +=
                    a->data[i + k * a->cols] *
                    b->data[k + j * b->cols];
            }
        }
    }
}

b32 matrix_mul (
    matrix *out, const matrix *a, const matrix *b,
    b8 zero_out, b8 transpose_a, b8 transpose_b
) {
    u32 a_rows = transpose_a ? a->cols : a->rows;
    u32 a_cols = transpose_a ? a->rows : a->cols;
    u32 b_rows = transpose_b ? b->cols : b->rows;
    u32 b_cols = transpose_b ? b->rows : b->cols;

    if (a_cols != b_rows)
        return false;

    if (out->rows != a_rows || out->cols != b_cols) 
        return false;
    
    if (zero_out) 
        matrix_clear(out);

    u32 transpose = (transpose_a << 1) | transpose_b;
    switch (transpose) {
        case 0b00: _matrix_mul_nn(out, a, b); break;
        case 0b01: _matrix_mul_nt(out, a, b); break;
        case 0b10: _matrix_mul_tn(out, a, b); break;
        case 0b11: _matrix_mul_tt(out, a, b); break;
    }

    return true;
}

b32 matrix_relu (matrix *out, const matrix *in) {
    if (out->rows != in->rows || out->cols != in->cols)
        return false;

    u64 size = (u64)out->rows * out->cols;
    for (u64 i = 0; i < size; ++i)
        out->data[i] = MAX(0, in->data[i]);

    return true;
}

b32 matrix_softmax (matrix *out, const matrix *in) {
    if (out->rows != in->rows || out->cols != in->cols) 
        return false;

    u64 size = (u64)out->rows * out->cols;
    
    f32 sum = 0.0f;
    for (u64 i = 0; i < size; ++i) {
        out->data[i] = expf(in->data[i]);
        sum += out->data[i];
    }

    matrix_scale(out, 1.0f / sum);

    return true;
}

b32 matrix_cross_entropy (matrix *out, const matrix *p, const matrix *q) {
    if (p->rows != q->rows || p->cols != q->cols) 
        return false; 
    
    if (out->rows != p->rows || out->cols != p->cols) 
        return false;

    u64 size = (u64)out->rows * out->cols;
    for (u64 i = 0; i < size; i++)
        out->data[i] = p->data[i] == 0.0f ? 0.0f 
            : p->data[i] * -logf(q->data[i]);

    return true;
}

b32 matrix_relu_add_grad (matrix *out, const matrix *in, const matrix *grad) {
    if (out->rows != in->rows || out->cols != in->cols)
        return false;

    if (out->rows != grad->rows || out->cols != grad->cols)
        return false;

    u64 size = (u64)out->rows * out->cols;
    for (u64 i = 0; i < size; i++)
        out->data[i] += in->data[i] > 0.0f ? grad->data[i] : 0.0f;

    return true;
}

b32 matrix_softmax_add_grad (matrix *out, const matrix *softmax_out, const matrix *grad) {
    if (softmax_out->rows != 1 && softmax_out->cols != 1)
        return false;

    memory_arena_temp scratch = arena_scratch_get(NULL, 0);

    u32 size = MAX(softmax_out->rows, softmax_out->cols);
    matrix *jacobian = matrix_create(scratch.arena, size, size);

    for (u32 i = 0; i < size; i++) 
        for (u32 j = 0; j < size; j++) 
            jacobian->data[j + i * size] =
                softmax_out->data[i] * ((i == j) - softmax_out->data[j]);
    
    matrix_mul(out, jacobian, grad, 0, 0, 0);

    arena_scratch_release(scratch);

    return true;
}

b32 matrix_cross_entropy_add_grad (
    matrix *p_grad, matrix *q_grad,
    const matrix *p, const matrix *q, const matrix *grad
) {
    if (p->rows != q->rows || p->cols != q->cols) 
        return false;

    u64 size = (u64)p->rows * p->cols;

    if (p_grad != NULL) {
        if (p_grad->rows != p->rows || p_grad->cols != p->cols)
            return false; 

        for (u64 i = 0; i < size; i++) 
            p_grad->data[i] += -logf(q->data[i]) * grad->data[i];
    }

    if (q_grad != NULL) {
        if (q_grad->rows != q->rows || q_grad->cols != q->cols)
            return false; 

        for (u64 i = 0; i < size; i++)
            q_grad->data[i] += -p->data[i] / q->data[i] * grad->data[i];
    }

    return true;
}