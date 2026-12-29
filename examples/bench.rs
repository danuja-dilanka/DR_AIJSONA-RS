//! Scale check: loader time on generated data, and brute-force search time at 768 dims.
use std::fs;
use std::time::Instant;

use dr_aijsona::loader::Loader;
use dr_aijsona::vector::VectorStore;
use serde_json::json;

fn main() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for n in [2_000usize, 8_000, 16_000, 200_000] {
        let root = std::env::temp_dir().join(format!("bench_{n}"));
        let data = root.join("data");
        let schemas = root.join("schemas");
        fs::create_dir_all(&data).unwrap();
        fs::create_dir_all(&schemas).unwrap();
        for f in ["customers.json", "products.json", "invoices.json"] {
            fs::copy(fixtures.join("schemas").join(f), schemas.join(f)).unwrap();
        }
        let (nc, np) = ((n / 4).max(1), (n / 40).max(1));
        let cities = ["Colombo", "Kandy", "Galle", "Jaffna", "Matara"];
        let customers: Vec<_> = (0..nc).map(|i| json!({"customer_id": format!("C{i:06}"), "name": format!("Name{i}"), "city": cities[i % 5]})).collect();
        let products: Vec<_> = (0..np).map(|i| json!({"product_id": format!("P{i:05}"), "name": format!("Item{i}"), "price": i * 7})).collect();
        let invoices: Vec<_> = (0..n).map(|i| json!({
            "invoice_id": format!("INV{i}"), "invoice_number": format!("INV{i:07}"),
            "product_id": format!("P{:05}", i % np), "customer_id": format!("C{:06}", (i * 13) % nc),
            "quantity": i % 20, "total": i * 3 })).collect();
        fs::write(data.join("customers.json"), serde_json::to_string(&customers).unwrap()).unwrap();
        fs::write(data.join("products.json"), serde_json::to_string(&products).unwrap()).unwrap();
        fs::write(data.join("invoices.json"), serde_json::to_string(&invoices).unwrap()).unwrap();
        let policy = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/policy.json");

        let mut loader = Loader::new(&data, &schemas, &policy);
        let t = Instant::now();
        let docs = loader.load_documents("admin");
        println!("invoices={n:>7} docs={:>7} load_documents={:>7.2}s", docs.len(), t.elapsed().as_secs_f64());
        let _ = fs::remove_dir_all(&root);
    }

    // Brute-force search at nomic-embed-text width.
    let mut store = VectorStore::new();
    let mut seed = 1u64;
    let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 33) as f32) / (u32::MAX as f32) - 0.5 };
    for i in 0..200_000usize {
        let v: Vec<f32> = (0..768).map(|_| rnd()).collect();
        store.push(&v, i);
    }
    let q: Vec<f32> = (0..768).map(|_| rnd()).collect();
    let t = Instant::now();
    let hits = store.search(&q, 10);
    println!("search over 200000 x 768 (k=10): {:.3}s, top hit id {}", t.elapsed().as_secs_f64(), hits[0].1);
}
