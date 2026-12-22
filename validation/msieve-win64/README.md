# Msieve Windows 64-bit integer conversion fix

The RSA129 run at source 1082165 stopped after 2789.391 seconds because
Msieve reported `error -11 reading relation`. That means the supplied rational
prime factors did not divide the norm evaluated by Msieve. The input relation
was independently checked in Python and was valid.

On Windows, GMP uses 64-bit limbs but `mpz_set_ui` takes a 32-bit unsigned long.
Msieve's `uint64_2gmp` selected `mpz_set_ui` from the limb width alone, truncating
coordinates above 2^32. For the first rejected relation, a=-4355436619 became
-60469323. The calling controller correctly stopped on the relation errors,
even though Msieve returned exit code zero.

The patch keeps the fast path only when unsigned long is wide enough and uses
the existing two-32-bit-word conversion otherwise. Negative conversion now
uses unsigned subtraction so INT64_MIN does not overflow before conversion.

Validation on Windows:

- `bazel test //:msieve_gmp_unit` failed before the fix with
  `expected 4294967296, got 0`.
- `bazel test //:msieve_gmp_unit //:msieve_coordinate_filter` passed after the fix.
  The unit covers both signs around 2^32, UINT64_MAX, INT64_MAX and INT64_MIN.
  The filter test checks the real failed RSA129 relation against the polynomial
  independently, then confirms Msieve accepts it without read errors.

RSA129 re-execution uses the same freshly selected polynomial and existing
relation inventory/exact SQLite store. The failed run remains preserved under
`out/rsa129-latest-20261207/`; new logs/status are separate. No saved rsa129.poly
or known factors are supplied to the algorithm. Later completion results will
record restart time separately from the failed run's elapsed time.
