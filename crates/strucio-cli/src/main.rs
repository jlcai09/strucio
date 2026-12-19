#[cfg(target_env = "musl")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    println!("strucio {} (Step 1 skeleton)", env!("CARGO_PKG_VERSION"));
}
