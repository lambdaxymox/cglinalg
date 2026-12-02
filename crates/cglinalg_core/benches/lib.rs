mod bench_matrix;
mod bench_quaternion;
mod bench_vector;

use criterion::criterion_main;

criterion_main!(
    bench_matrix::matrix_benchmarks,
    bench_matrix::matrix_mul_benchmarks,
    bench_quaternion::quaternion_benches,
    bench_vector::vector_benchmarks,
);
