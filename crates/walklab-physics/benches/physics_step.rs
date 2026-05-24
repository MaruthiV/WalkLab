use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use walklab_core::Vec2;
use walklab_physics::{Body, Shape, World};

fn build_world(n: usize) -> World {
    let mut world = World::new(Vec2::new(0.0, -9.81));
    let shape = Shape::Box {
        half_extents: Vec2::splat(0.5),
    };
    for i in 0..n {
        let x = (i as f32) * 0.1;
        world.add_body(Body::new_dynamic(1.0, 1.0, Vec2::new(x, 10.0), shape));
    }
    world
}

fn bench_step(c: &mut Criterion) {
    let mut group = c.benchmark_group("physics_step");
    for &n in &[1usize, 64, 1024, 4096] {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            let mut world = build_world(n);
            b.iter(|| {
                world.step(black_box(1.0 / 120.0));
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_step);
criterion_main!(benches);
