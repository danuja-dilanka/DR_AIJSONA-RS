//! Rust port of tests/test_dr_aijsona.py. Same scenarios, same expectations.

mod common;

use common::*;
use serde_json::json;

#[tokio::test]
async fn loader_policy_split_per_role() {
    let env = setup(0.98);
    let mut loader = dr_aijsona::loader::Loader::new(env.dir.join("data"), env.dir.join("schemas"), env.dir.join("policy.json"));

    let staff: Vec<String> = loader.load_documents("staff").into_iter().map(|d| d.page_content).collect();
    assert!(!staff.iter().any(|t| t.contains("Kasun") || t.contains("Colombo")), "staff must not see customer details");
    assert!(staff.iter().any(|t| t.contains("invoice_number: INV001")));

    let sales: Vec<String> = loader.load_documents("sales_rep").into_iter().map(|d| d.page_content).collect();
    assert!(sales.iter().any(|t| t.contains("name: Kasun")));
    assert!(!sales.iter().any(|t| t.contains("invoice_number")), "sales_rep has no sales_access");

    assert!(loader.load_documents("public").is_empty());
}

#[tokio::test]
async fn retrain_invalidates_exact_cache() {
    let env = setup(0.98);
    retrain(&env).await;
    let q = "What is Kasun's city?";
    let first = ask(&env, "admin", q).await;
    assert!(first["answer"].as_str().unwrap().contains("city: Colombo"));
    settle().await;

    let path = env.dir.join("data/customers.json");
    let mut customers = read_json(&path);
    customers[0]["city"] = json!("Galle");
    write_json(&path, &customers);

    retrain(&env).await;
    let after = ask(&env, "admin", q).await;
    assert!(after["answer"].as_str().unwrap().contains("Galle"), "stale answer served after retrain: {after}");
}

#[tokio::test]
async fn retrain_rereads_changed_data() {
    let env = setup(0.98);
    retrain(&env).await; // warm: reads the original data

    let path = env.dir.join("data/customers.json");
    let mut customers = read_json(&path);
    customers[0]["city"] = json!("Galle");
    write_json(&path, &customers);

    retrain(&env).await;
    let ans = ask(&env, "admin", "Which town does Kasun live in?").await;
    assert!(ans["answer"].as_str().unwrap().contains("Galle"), "index built from stale data: {ans}");
}

#[tokio::test]
async fn semantic_cache_does_not_leak_across_roles() {
    // Threshold 0: every stored question counts as similar, so only role/entity gating can stop a hit.
    let env = setup(0.0);
    let admin = ask(&env, "admin", "Which city is the customer for the largest order?").await;
    assert!(admin["answer"].as_str().unwrap().contains("Kandy"), "precondition: admin sees a city");
    settle().await;

    let staff = ask(&env, "staff", "Which city is the customer for the biggest order?").await;
    assert!(!staff["answer"].as_str().unwrap().contains("Kandy"), "staff received admin-only data: {staff}");
}

#[tokio::test]
async fn revoked_role_loses_access_after_retrain() {
    let env = setup(0.98);
    env.state.brain.train_all_roles().await.unwrap();
    let before = ask(&env, "staff", "What is the Laptop invoice total?").await;
    assert!(before["answer"].as_str().unwrap().contains("total: 15000"), "precondition");
    settle().await;

    let path = env.dir.join("policy.json");
    let mut policy = read_json(&path);
    for roles in policy["policies"].as_object_mut().unwrap().values_mut() {
        roles.as_array_mut().unwrap().retain(|r| r != "staff");
    }
    write_json(&path, &policy);

    env.state.brain.train_all_roles().await.unwrap();
    let after = ask(&env, "staff", "What is the Mouse invoice total?").await;
    let text = after["answer"].as_str().unwrap();
    assert!(!text.contains("total: 50000") && !text.contains("total: 15000"), "revoked role still reads data: {after}");
}

#[tokio::test]
async fn exact_cache_key_is_role_scoped() {
    let env = setup(0.98);
    ask(&env, "admin", "What is Kasun's city?").await;
    settle().await;
    let staff = ask(&env, "staff", "What is Kasun's city?").await;
    assert!(!staff["answer"].as_str().unwrap().contains("Colombo"));
}

#[tokio::test]
async fn semantic_cache_does_not_mix_different_entities() {
    let env = setup(0.0);
    let kasun = ask(&env, "admin", "What did Kasun buy?").await;
    assert!(kasun["answer"].as_str().unwrap().contains("Laptop"), "precondition");
    settle().await;

    let amara = ask(&env, "admin", "What did Amara buy?").await;
    assert!(amara["answer"].as_str().unwrap().contains("Mouse"), "Kasun's answer reused for Amara: {amara}");
}

#[tokio::test]
async fn auth_and_validation() {
    let env = setup(0.98);
    let (s, _) = request(&env.app, "POST", "/ask", "admin", Some(json!({ "question": "   " }))).await;
    assert_eq!(s, 422);
    let (s, _) = request(&env.app, "POST", "/retrain", "staff", None).await;
    assert_eq!(s, 403);
    let (s, body) = request(&env.app, "GET", "/health", "admin", None).await;
    assert_eq!(s, 200);
    assert_eq!(body["status"], "online");
}
