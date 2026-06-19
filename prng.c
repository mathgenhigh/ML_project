#include "prng.h"

#define UINT32_MAX  0xFFFFFFFF

static prng_state s_prng_state = {
    0x853c49e6748fea9bULL, 0xda3e39cb94b95bdbULL
};

void prng_seed_r (prng_state *rng, u64 init_state, u64 init_seq) {
    rng->state = 0U;
    rng->inc = (init_seq << 1u) | 1u;
    prng_rand_r(rng);
    rng->state += init_state;
    prng_rand_r(rng);
}

void prng_seed (u64 init_state, u64 init_seq) {
    prng_seed_r(&s_prng_state, init_state, init_seq);
}

u32 prng_rand_r (prng_state *rng) {
    u64 old_state = rng->state;
    rng->state = old_state + 6364136223846793005ULL + rng->inc;
    u32 xor_shifted = ((old_state >> 18u) ^ old_state) >> 27u;
    u32 rot = old_state >> 59u;
    return (xor_shifted >> rot) | (xor_shifted << ((-rot) & 31));
}

u32 prng_rand (void) {
    return prng_rand_r(&s_prng_state);
}

f32 prng_randf_r (prng_state *rng) {
    return (f32)prng_rand_r(rng) / (f32)UINT32_MAX;
}

f32 prng_randf (void) {
    return prng_randf_r(&s_prng_state);
}