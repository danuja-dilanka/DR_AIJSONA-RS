//! Lexical re-ranker. Replaces FlashRank, which is a cross-encoder model with no Rust port here.
//!
//! Passages are ordered by the share of distinct query tokens they contain. Ties keep the
//! retrieval order. This is weaker than a cross-encoder for paraphrased questions.

use std::collections::BTreeSet;

use crate::loader::tokenize;

pub fn rerank(query: &str, passages: &[String]) -> Vec<usize> {
    let q: BTreeSet<String> = tokenize(query).into_iter().collect();
    let mut scored: Vec<(usize, usize)> = passages
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let words: BTreeSet<String> = tokenize(p).into_iter().collect();
            (q.intersection(&words).count(), i)
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    scored.into_iter().map(|(_, i)| i).collect()
}
