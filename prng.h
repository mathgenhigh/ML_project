#pragma once

#include "defines.h"

typedef struct prng_state {
    u64 state;
    u64 inc;
} prng_state;

void prng_seed_r (prng_state *rng, u64 init_state, u64 init_seq);
void prng_seed (u64 init_state, u64 init_seq);

u32 prng_rand_r (prng_state *rng);
u32 prng_rand (void);

f32 prng_randf_r (prng_state *rng);
f32 prng_randf (void);