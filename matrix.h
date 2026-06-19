#pragma once

#include "arena.h"
#include "prng.h"

typedef struct matrix {
    u32 rows, cols;
    f32 *data;
} matrix;

matrix *matrix_create (memory_arena *arena, u32 rows, u32 cols);
matrix *matrix_load (memory_arena *arena, u32 rows, u32 cols, const char *filename);

b32 matrix_copy (matrix *dst, matrix *src);

void matrix_clear (matrix *mat);
void matrix_fill (matrix *mat, f32 x);
void matrix_fill_rand (matrix *mat, f32 lower, f32 upper);
void matrix_scale (matrix *mat, f32 scale);

f32 matrix_sum (matrix *mat);
u64 matrix_argmax (matrix *mat);

b32 matrix_add (matrix *out, const matrix *a, const matrix *b);
b32 matrix_sub (matrix *out, const matrix *a, const matrix *b);
b32 matrix_mul (
    matrix *out, const matrix *a, const matrix *b,
    b8 zero_out, b8 transpose_a, b8 transpose_b
);

b32 matrix_relu (matrix *out, const matrix *in);
b32 matrix_softmax (matrix *out, const matrix *in);
b32 matrix_cross_entropy (matrix *out, const matrix *p, const matrix *q);

b32 matrix_relu_add_grad (matrix *out, const matrix *in, const matrix *grad);
b32 matrix_softmax_add_grad (matrix *out, const matrix *softmax_out, const matrix *grad);
b32 matrix_cross_entropy_add_grad (
    matrix *p_grad, matrix *q_grad,
    const matrix *p, const matrix *q, const matrix *grad
);