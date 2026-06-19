#pragma once

#include <stdio.h>
#include <string.h>
#include <math.h>

// Avoid including stddef.h and define NULL right away
#define NULL ((void *)0)

// Integer aliases to avoid including stdint.h 
// Unsigned integer types 
typedef unsigned char    u8;
typedef unsigned short   u16;
typedef unsigned int     u32;
typedef unsigned long    u64;

// Signed integer types 
typedef signed char      i8;
typedef signed short     i16;
typedef signed int       i32;
typedef signed long      i64;

// Float type alias for pseudo random generator
typedef float f32;

// Boolean type aliases to avoid including unsafe stdbool.h
typedef i8   b8;
typedef i32  b32;

// Define true/false 
#define true   1 
#define false  0

// Replace of size_t
typedef u64 size_type;

// Macros to immitate well-known memory sizes: kilobyte, megabyte, gigabyte 
#define KiB(n) ((u64)(n) << 10)
#define MiB(n) ((u64)(n) << 20)
#define GiB(n) ((u64)(n) << 30)

// Miscellaneous macros that are needed for math
#define MIN(a, b) (((a) < (b)) ? (a) : (b))
#define MAX(a, b) (((a) > (b)) ? (a) : (b))
#define ALIGN_UP_POW2(n, p) (((u64)(n) + ((u64)(p) - 1)) & (~((u64)(p) - 1)))
