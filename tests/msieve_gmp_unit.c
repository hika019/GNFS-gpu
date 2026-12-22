#include <stdint.h>
#include <gmp_xface.h>
#include <stdio.h>
#include <stdlib.h>

static void check(mpz_t actual, const char *decimal) {
    mpz_t expected;
    mpz_init_set_str(expected, decimal, 10);
    if (mpz_cmp(actual, expected)) {
        gmp_fprintf(stderr, "expected %s, got %Zd\n", decimal, actual);
        abort();
    }
    mpz_clear(expected);
}

int main(void) {
    static const struct { uint64 value; const char *decimal; } unsigned_cases[] = {
        {0, "0"}, {1, "1"}, {UINT64_C(4294967295), "4294967295"},
        {UINT64_C(4294967296), "4294967296"},
        {UINT64_C(4355436619), "4355436619"},
        {UINT64_C(9223372036854775808), "9223372036854775808"},
        {UINT64_MAX, "18446744073709551615"}
    };
    static const struct { int64 value; const char *decimal; } signed_cases[] = {
        {0, "0"}, {-1, "-1"}, {INT64_C(4294967296), "4294967296"},
        {-INT64_C(4294967296), "-4294967296"},
        {-INT64_C(4355436619), "-4355436619"},
        {INT64_MAX, "9223372036854775807"},
        {INT64_MIN, "-9223372036854775808"}
    };
    mpz_t actual;
    mpz_init(actual);
    for (size_t i = 0; i < sizeof(unsigned_cases)/sizeof(unsigned_cases[0]); ++i) {
        uint64_2gmp(unsigned_cases[i].value, actual);
        check(actual, unsigned_cases[i].decimal);
        if (gmp2uint64(actual) != unsigned_cases[i].value) abort();
    }
    for (size_t i = 0; i < sizeof(signed_cases)/sizeof(signed_cases[0]); ++i) {
        int64_2gmp(signed_cases[i].value, actual);
        check(actual, signed_cases[i].decimal);
    }
    mpz_clear(actual);
    return 0;
}
