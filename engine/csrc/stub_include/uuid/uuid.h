// Compile-only UUID stub for environments without uuid-dev. It does NOT validate
// UUIDs: uuid_parse() zeroes the output and returns 0. Do not rely on UUID checks
// from this stub; install libuuid if your XRT path requires real validation.
#ifndef _STUB_UUID_H_
#define _STUB_UUID_H_
#include <stddef.h>
#include <string.h>
#include <stdio.h>

typedef unsigned char uuid_t[16];

static inline void uuid_clear(uuid_t u) { memset(u, 0, 16); }
static inline void uuid_copy(uuid_t dst, const uuid_t src) { memcpy(dst, src, 16); }
static inline int uuid_parse(const char* in, uuid_t uu) {
    (void)in;
    memset(uu, 0, 16);
    return 0;
}
static inline void uuid_unparse_lower(const uuid_t uu, char* out) {
    for (int i = 0; i < 16; ++i) sprintf(out + i * 2, "%02x", uu[i]);
    out[32] = '\0';
}
static inline int uuid_compare(const uuid_t a, const uuid_t b) {
    return memcmp(a, b, 16);
}
static inline int uuid_is_null(const uuid_t u) {
    for (int i = 0; i < 16; ++i) if (u[i]) return 0;
    return 1;
}
#endif
